"""Canonical Hybrid Invoice Extraction Pipeline."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Optional

from src.extraction.field_aliases import write_alias_audit_csv
from src.extraction.normalizer import (
    deduplicate_repeated_text,
    detect_currency_in_text,
    normalize_country_of_origin,
    validate_candidate_for_field,
)
from src.extraction.party_extractor import extract_parties_from_cells
from src.extraction.regex_extractor import extract_regex_fields
from src.extraction.spatial_extractor import (
    extract_line_items_from_cells,
    group_tokens_into_cells,
    spatial_extract_header_fields,
)
from src.ml.layoutlmv3 import LayoutLMv3InvoiceExtractor
from src.ml.model_manager import MissingModelWeightsError, PROJECT_ROOT, get_model_inventory
from src.ml.page_splitter import (
    classify_page_role,
    should_merge_with_previous,
    split_invoices_on_page,
)
from src.ml.traditional import LightGBMTokenExtractor
from src.ocr.reader import extract_document_tokens
from src.utils.text_utils import parse_locale_number
from src.validation.schema import (
    format_custom_pipeline_output,
    is_valid_hs_code,
    parse_date_string,
    validate_invoice,
)


def _merge_field(
    merged: dict[str, Any],
    sources: dict[str, str],
    confs: dict[str, float],
    field: str,
    value: Any,
    source_name: str,
    confidence: float,
) -> None:
    """Assign a field only if missing or if the incoming prediction is higher-confidence."""
    if value in (None, "", []):
        return
    if isinstance(value, str) and not validate_candidate_for_field(field, value) and field not in {
        "consignor_name", "consignor_address", "consignee_name", "consignee_address",
        "buyer_name", "seller_name",
    }:
        return

    cur_val = merged.get(field)
    cur_conf = confs.get(field, 0.0)
    if cur_val in (None, "", []) or confidence > cur_conf + 0.08:
        merged[field] = value
        sources[field] = source_name
        confs[field] = round(float(confidence), 4)


class HybridInvoicePipeline:
    """Single canonical hybrid extraction pipeline combining LayoutLMv3, LightGBM, aliases, regex, and spatial tables."""

    def __init__(
        self,
        use_layoutlmv3: bool = True,
        use_lightgbm: bool = True,
        prefer_onnx: bool = True,
        require_ml_weights: bool = False,
    ):
        self.layoutlmv3: Optional[LayoutLMv3InvoiceExtractor] = None
        self.lightgbm: Optional[LightGBMTokenExtractor] = None

        if use_layoutlmv3:
            lm = LayoutLMv3InvoiceExtractor(prefer_onnx=prefer_onnx, require_weights=False)
            if lm.available:
                self.layoutlmv3 = lm
        if use_lightgbm:
            lgb_ext = LightGBMTokenExtractor(require_weights=False)
            if lgb_ext.available:
                self.lightgbm = lgb_ext

        if require_ml_weights and self.layoutlmv3 is None and self.lightgbm is None:
            raise MissingModelWeightsError(
                f"No trained ML weights loaded. Inventory: {get_model_inventory()}"
            )

    def _extract_chunk(
        self,
        chunk_tokens: list[dict[str, Any]],
        page_image: Any,
        file_name: str,
        page_number: int,
        collect_alias_audit: bool = False,
    ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        cells = group_tokens_into_cells(chunk_tokens)
        chunk_text = "\n".join(c["text"] for c in cells)

        merged: dict[str, Any] = {}
        field_sources: dict[str, str] = {}
        field_confs: dict[str, float] = {}
        raw_values: dict[str, Any] = {}
        ml_line_tokens: list[dict[str, Any]] = []

        # 1. Document Understanding Model (LayoutLMv3, if weights exist & image available)
        lm_fields: dict[str, Any] = {}
        if self.layoutlmv3 is not None and page_image is not None:
            lm_fields, lm_line_toks, lm_confs = self.layoutlmv3.extract_entities(chunk_tokens, page_image)
            ml_line_tokens.extend(lm_line_toks)
            for k, v in lm_fields.items():
                raw_values[f"layoutlmv3.{k}"] = v
                _merge_field(merged, field_sources, field_confs, k, v, "layoutlmv3", lm_confs.get(k, 0.72))

        # 2. Traditional ML Model (LightGBM token classifier)
        lgb_fields: dict[str, Any] = {}
        if self.lightgbm is not None:
            lgb_fields, lgb_line_toks, lgb_confs = self.lightgbm.extract_entities(chunk_tokens)
            if not ml_line_tokens:
                ml_line_tokens.extend(lgb_line_toks)
            for k, v in lgb_fields.items():
                raw_values[f"lightgbm.{k}"] = v
                # Boost LightGBM when validated; keep lower than spatial exact-label match for noisy party blobs
                base_conf = min(0.84, max(0.45, lgb_confs.get(k, 0.6)))
                if k in {"consignor_name", "consignee_name"}:
                    base_conf = min(base_conf, 0.65)
                _merge_field(merged, field_sources, field_confs, k, v, "lightgbm", base_conf)

        # 3. Centralized Field Aliases + 2D Spatial Proximity
        spatial_fields, alias_rows = spatial_extract_header_fields(
            cells, source_pdf=file_name, page_number=page_number
        )
        for k, v in spatial_fields.items():
            raw_values[f"spatial.{k}"] = v
            _merge_field(merged, field_sources, field_confs, k, v, "spatial_alias", 0.90)

        # 4. Party Extraction (column-aware, independent consignor/consignee)
        party_fields = extract_parties_from_cells(
            cells,
            ner_consignor=lm_fields.get("consignor_name") or lgb_fields.get("consignor_name"),
            ner_consignee=lm_fields.get("consignee_name") or lgb_fields.get("consignee_name"),
        )
        for k, v in party_fields.items():
            if v:
                raw_values[f"party.{k}"] = v
                _merge_field(merged, field_sources, field_confs, k, v, "party_column", 0.88)

        # 5. Regex & Multilingual/Vendor Fallback (ONLY fills missing or invalid fields)
        regex_fields = extract_regex_fields(chunk_text)
        for k, v in regex_fields.items():
            raw_values[f"regex.{k}"] = v
            _merge_field(merged, field_sources, field_confs, k, v, "regex_fallback", 0.78)

        # 6. Line-Item Table Extraction (Spatial columns + ML token assembly)
        table_footer: dict[str, Any] = {}
        items, charges = extract_line_items_from_cells(
            cells, ml_line_tokens=ml_line_tokens, page_number=page_number, footer_out=table_footer
        )
        if table_footer.get("invoice_value") is not None:
            raw_values["table.footer_total"] = table_footer["invoice_value"]
            _merge_field(merged, field_sources, field_confs, "invoice_value", table_footer["invoice_value"], "spatial_table_total", 0.94)
        if items:
            merged["line_items"] = items
            hs_from_items = [it["hs_code"] for it in items if it.get("hs_code")]
            if hs_from_items and not merged.get("hs_code"):
                merged["hs_code"] = hs_from_items[0]
                merged["hs_codes"] = list(dict.fromkeys(hs_from_items))
                field_sources["hs_code"] = "line_items"
                field_confs["hs_code"] = 0.8
            coo_from_items = [it["country_of_origin"] for it in items if it.get("country_of_origin")]
            if coo_from_items and not merged.get("country_of_origin"):
                merged["country_of_origin"] = coo_from_items[0]
                field_sources["country_of_origin"] = "line_items"
                field_confs["country_of_origin"] = 0.75
        if charges:
            merged["additional_charges"] = charges

        # 7. Contextual Disambiguation & Cleanup
        # Currency: prioritize snippets near total / amount labels
        priority_snippets = [
            c["text"] for c in cells
            if re.search(r"\b(?:total|amount|payable|currency|curr|subtotal)\b", c["text"], re.I)
        ]
        detected_curr = detect_currency_in_text(chunk_text, priority_snippets=priority_snippets)
        if detected_curr and (not merged.get("currency") or field_confs.get("currency", 0) < 0.85):
            merged["currency"] = detected_curr
            field_sources["currency"] = "currency_disambiguator"
            field_confs["currency"] = 0.88

        # Prevent invoice_number == po_number collision when a separate invoice number exists
        if merged.get("invoice_number") and merged.get("invoice_number") == merged.get("po_number"):
            m_alt = re.search(r"\bInvoice\s*(?:No\.?|number|#)\s*[:#]?\s*([A-Z0-9-]{5,20})\b", chunk_text, re.I)
            if m_alt and m_alt.group(1) != merged["po_number"] and validate_candidate_for_field("invoice_number", m_alt.group(1)):
                merged["invoice_number"] = m_alt.group(1)
                field_sources["invoice_number"] = "disambiguated"

        # Normalize date, country, hs_code, and deduplicate party names
        if merged.get("invoice_date"):
            iso_dt = parse_date_string(merged["invoice_date"])
            if iso_dt:
                merged["invoice_date"] = iso_dt
        if merged.get("due_date"):
            iso_due = parse_date_string(merged["due_date"])
            if iso_due:
                merged["due_date"] = iso_due
        if merged.get("country_of_origin"):
            norm_coo = normalize_country_of_origin(str(merged["country_of_origin"]), strict_iso=True)
            if norm_coo:
                merged["country_of_origin"] = norm_coo
        if merged.get("hs_code"):
            valid_hs = is_valid_hs_code(merged["hs_code"], allow_11=True)
            if valid_hs:
                merged["hs_code"] = valid_hs
            else:
                merged.pop("hs_code", None)

        for party_key in ("consignor_name", "consignee_name", "seller_name", "buyer_name"):
            if merged.get(party_key):
                merged[party_key] = deduplicate_repeated_text(str(merged[party_key]))

        merged["field_sources"] = field_sources
        merged["field_confidences"] = field_confs
        merged["raw_extracted_values"] = raw_values
        return merged, (alias_rows if collect_alias_audit else [])

    def process_file(
        self,
        file_path: str | Path,
        use_cache: bool = True,
        collect_alias_audit: bool = False,
        per_page: bool = False,
    ) -> dict[str, Any]:
        """Extract all commercial invoices inside a single-page or multi-page/multi-invoice file."""
        start_time = time.perf_counter()
        path = Path(file_path)
        need_images = self.layoutlmv3 is not None
        pages = extract_document_tokens(str(path), use_cache=use_cache, render_images=need_images)

        consolidated: list[dict[str, Any]] = []
        alias_audit_records: list[dict[str, Any]] = []

        for page_data in pages:
            page_num = page_data["page"]
            tokens = page_data.get("tokens", [])
            if not tokens:
                continue

            for chunk_tokens in split_invoices_on_page(tokens):
                chunk_text = " ".join(t.get("text", "") for t in chunk_tokens)
                role = classify_page_role(chunk_text, page_num)
                if role in {"packing_list", "supporting"} and consolidated:
                    # Enrich weights/packages from packing list only if missing on last invoice, without merging items
                    pl_regex = extract_regex_fields(chunk_text)
                    last_f = consolidated[-1]["fields"]
                    for wk in ("gross_weight", "net_weight", "packages_count", "cbm"):
                        if not last_f.get(wk) and pl_regex.get(wk):
                            last_f[wk] = pl_regex[wk]
                    continue

                extracted, chunk_alias_rows = self._extract_chunk(
                    chunk_tokens=chunk_tokens,
                    page_image=page_data.get("image"),
                    file_name=path.name,
                    page_number=page_num,
                    collect_alias_audit=collect_alias_audit,
                )
                alias_audit_records.extend(chunk_alias_rows)

                if not consolidated or per_page:
                    consolidated.append({
                        "pages": [page_num],
                        "sources": [page_data.get("source", "unknown")],
                        "fields": extracted,
                    })
                    continue

                decision = should_merge_with_previous(
                    prev_invoice=consolidated[-1],
                    curr_fields=extracted,
                    curr_text=chunk_text,
                    curr_role=role,
                    curr_page=page_num,
                )
                if decision == "skip_supporting":
                    continue
                if decision == "new":
                    consolidated.append({
                        "pages": [page_num],
                        "sources": [page_data.get("source", "unknown")],
                        "fields": extracted,
                    })
                    continue

                # Merge continuation page into previous invoice
                prev = consolidated[-1]["fields"]
                for k, v in extracted.items():
                    if k == "line_items":
                        prev.setdefault("line_items", []).extend(v)
                    elif k == "additional_charges":
                        prev.setdefault("additional_charges", []).extend(v)
                    elif k in {"field_sources", "field_confidences", "raw_extracted_values"}:
                        prev.setdefault(k, {}).update(v)
                    elif k == "hs_codes":
                        prev["hs_codes"] = list(dict.fromkeys(prev.get("hs_codes", []) + v))
                    elif prev.get(k) in (None, "", []):
                        prev[k] = v
                    elif k == "invoice_value":
                        # Continuation page footer often carries the real grand total
                        prev_val = parse_locale_number(prev.get("invoice_value")) or 0.0
                        curr_val = parse_locale_number(v) or 0.0
                        if curr_val > prev_val and extracted.get("field_sources", {}).get("invoice_value") == "spatial_alias":
                            prev[k] = v
                            prev.setdefault("field_sources", {})["invoice_value"] = "spatial_alias"
                            prev.setdefault("field_confidences", {})["invoice_value"] = 0.90
                if page_num not in consolidated[-1]["pages"]:
                    consolidated[-1]["pages"].append(page_num)
                if page_data.get("source") not in consolidated[-1]["sources"]:
                    consolidated[-1]["sources"].append(page_data.get("source"))

        invoices_out: list[dict[str, Any]] = []
        for item in consolidated:
            flds = item["fields"]
            raw_map = flds.get("raw_extracted_values") or {}
            footer_tot = parse_locale_number(raw_map.get("table.footer_total"))
            items_list = flds.get("line_items") or []
            charges_list = flds.get("additional_charges") or []
            if items_list:
                item_sum = round(sum(float(it["amount"]) for it in items_list if it.get("amount") is not None), 2)
                charge_sum = round(sum(float(ch["amount"]) for ch in charges_list if ch.get("amount") is not None), 2)
                expected_sum = round(
                    item_sum + charge_sum + (parse_locale_number(flds.get("tax_amount")) or 0.0)
                    + (parse_locale_number(flds.get("freight_charges")) or 0.0)
                    - (parse_locale_number(flds.get("discount")) or 0.0),
                    2,
                )
                cur_tot = parse_locale_number(flds.get("invoice_value"))
                # If table footer Total exists and matches items+charges better than a column-header false positive, prefer footer Total
                if footer_tot is not None and footer_tot > 0 and expected_sum > 0:
                    tol_f = max(1.0, footer_tot * 0.02)
                    tol_c = max(1.0, (cur_tot or 0.0) * 0.02)
                    footer_ok = abs(expected_sum - footer_tot) <= tol_f
                    cur_ok = cur_tot is not None and abs(expected_sum - cur_tot) <= tol_c
                    if cur_tot is None or (footer_ok and not cur_ok):
                        flds["invoice_value"] = footer_tot
                        flds.setdefault("field_sources", {})["invoice_value"] = "spatial_table_total"
                        flds.setdefault("field_confidences", {})["invoice_value"] = 0.95
                elif flds.get("invoice_value") is None and item_sum > 0:
                    flds["invoice_value"] = round(item_sum + charge_sum, 2)
                    flds.setdefault("field_sources", {})["invoice_value"] = "line_item_reconciliation"
                    flds.setdefault("field_confidences", {})["invoice_value"] = 0.72
            validation, normalized = validate_invoice(flds)
            invoices_out.append({
                "pages": item["pages"],
                "source": ", ".join(s for s in item["sources"] if s),
                "status": validation["status"],
                "confidence": validation["confidence"],
                "validation": {
                    "issues": validation["issues"],
                    "missing_required": validation["missing_required"],
                    "reconciliation": validation["reconciliation"],
                },
                "data": normalized,
            })

        result = {
            "file_name": path.name,
            "processing_time_ms": round((time.perf_counter() - start_time) * 1000, 2),
            "models_active": {
                "layoutlmv3": self.layoutlmv3.backend if self.layoutlmv3 else "unavailable (missing weights)",
                "lightgbm": "booster" if self.lightgbm else "unavailable",
            },
            "total_invoices_found": len(invoices_out),
            "invoices": invoices_out,
        }
        if collect_alias_audit:
            result["_alias_audit_rows"] = alias_audit_records
        return result


def run_cli_batch(
    target: Path,
    output_dir: Path = PROJECT_ROOT / "outputs",
    audit_csv: Optional[Path] = PROJECT_ROOT / "reports" / "field_alias_audit.csv",
    per_page: bool = False,
    canonical: bool = False,
) -> list[Any]:
    """Run canonical pipeline on a file or directory and optionally write alias audit CSV."""
    output_dir.mkdir(parents=True, exist_ok=True)
    pdfs = sorted(target.rglob("*.pdf")) if target.is_dir() else [target]
    pipeline = HybridInvoicePipeline()
    all_results: list[Any] = []
    all_alias_rows: list[dict[str, Any]] = []

    for pdf in pdfs:
        res = pipeline.process_file(pdf, collect_alias_audit=(audit_csv is not None), per_page=per_page)
        all_alias_rows.extend(res.pop("_alias_audit_rows", []))
        out_payload = res if canonical else format_custom_pipeline_output(res)
        (output_dir / f"{pdf.stem}_result.json").write_text(
            json.dumps(out_payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        all_results.append(out_payload)

    if audit_csv is not None and all_alias_rows:
        write_alias_audit_csv(all_alias_rows, audit_csv)
    return all_results
