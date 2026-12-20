"""Generate an audited review CSV from raw_invoices/ and convert human-approved rows to verified ground truth."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path
from typing import Any

from src.ocr.reader import extract_document_tokens
from src.pipeline.hybrid_pipeline import HybridInvoicePipeline
from src.utils.dataset_audit import build_verified_bio_dataset, normalize_doc_stem
from src.utils.text_utils import parse_locale_number

REVIEW_CSV_COLUMNS = [
    "record_id",
    "pdf_file",
    "pdf_sha256",
    "doc_group",
    "pages",
    "extraction_status",
    "confidence",
    "reconciliation_within_tolerance",
    "issues",
    "missing_required",
    "invoice_number",
    "invoice_date",
    "po_number",
    "currency",
    "invoice_value",
    "consignor_name",
    "consignor_address",
    "consignee_name",
    "consignee_address",
    "country_of_origin",
    "hs_code",
    "gross_weight",
    "net_weight",
    "packages_count",
    "incoterms",
    "tracking_id",
    "line_items_count",
    "evidence_notes",
    "approval_status",
    "reviewer_notes",
]


def _check_text_evidence(data: dict[str, Any], full_text: str) -> str:
    low_compact = re.sub(r"[^a-z0-9]", "", full_text.lower())
    notes: list[str] = []
    for fld in ("invoice_number", "po_number", "currency"):
        val = str(data.get(fld) or "").strip()
        if not val:
            continue
        c = re.sub(r"[^a-z0-9]", "", val.lower())
        if len(c) >= 3 and c in low_compact:
            notes.append(f"{fld}:OK")
        else:
            notes.append(f"{fld}:CHECK")
    if data.get("invoice_value") is not None:
        val_str = f"{float(data['invoice_value']):.2f}"
        digits = re.sub(r"\D", "", val_str)
        if digits in re.sub(r"\D", "", full_text):
            notes.append("invoice_value:OK")
        else:
            notes.append("invoice_value:CHECK")
    return "; ".join(notes)


def generate_review_sheet(
    raw_dir: Path,
    out_csv: Path,
    out_jsonl: Path,
    cache_root: Path,
    max_files: int = 0,
    include_uncached_scanned: bool = True,
    resume: bool = True,
) -> dict[str, Any]:
    """Run repaired pipeline on deduplicated raw_invoices/ and save a review CSV + line-item JSONL."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    pdfs = sorted({p.resolve() for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf"})
    unique_by_sha: dict[str, Path] = {}
    for p in pdfs:
        try:
            sha = hashlib.sha256(p.read_bytes()).hexdigest()
        except OSError:
            continue
        if sha not in unique_by_sha:
            unique_by_sha[sha] = p

    # Prioritize cached + digital PDFs first for fast turnaround
    ordered: list[tuple[int, str, Path]] = []
    for sha, p in unique_by_sha.items():
        cdir = cache_root / sha
        is_cached = cdir.exists() and any(cdir.glob("page_*.json"))
        ordered.append((0 if is_cached else 1, sha, p))
    ordered.sort(key=lambda item: (item[0], str(item[2]).lower()))

    if max_files > 0:
        ordered = ordered[:max_files]

    existing_rows: list[dict[str, Any]] = []
    done_shas: set[str] = set()
    existing_jsonl: dict[str, dict[str, Any]] = {}
    if resume and out_csv.is_file():
        with out_csv.open("r", encoding="utf-8-sig", newline="") as f:
            existing_rows = list(csv.DictReader(f))
            done_shas = {r.get("pdf_sha256", "") for r in existing_rows if r.get("pdf_sha256")}
    if resume and out_jsonl.is_file():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                existing_jsonl[rec["record_id"]] = rec

    pipeline = HybridInvoicePipeline(use_layoutlmv3=False, use_lightgbm=True)
    rows = list(existing_rows)
    jsonl_map = dict(existing_jsonl)
    processed_now = 0
    errors = 0

    def _flush() -> None:
        tmp_csv = out_csv.with_suffix(".tmp.csv")
        with tmp_csv.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=REVIEW_CSV_COLUMNS)
            writer.writeheader()
            for r in rows:
                writer.writerow({k: r.get(k, "") for k in REVIEW_CSV_COLUMNS})
        tmp_csv.replace(out_csv)

        tmp_jl = out_jsonl.with_suffix(".tmp.jsonl")
        tmp_jl.write_text(
            "\n".join(json.dumps(v, ensure_ascii=False) for v in jsonl_map.values()) + ("\n" if jsonl_map else ""),
            encoding="utf-8",
        )
        tmp_jl.replace(out_jsonl)

    for _, sha, pdf_path in ordered:
        if sha in done_shas:
            continue
        rel = str(pdf_path.relative_to(raw_dir))
        doc_group = normalize_doc_stem(pdf_path)

        if not include_uncached_scanned:
            cdir = cache_root / sha
            if not (cdir.exists() and any(cdir.glob("page_*.json"))):
                # Quick check if digital text exists
                try:
                    import pymupdf
                    doc = pymupdf.open(str(pdf_path))
                    txt_len = sum(len(pg.get_text("text").strip()) for pg in doc)
                    doc.close()
                    if txt_len < 100:
                        continue
                except Exception:
                    continue

        try:
            pages = extract_document_tokens(pdf_path, use_cache=True, render_images=False)
            full_text = " ".join(t.get("text", "") for pg in pages for t in pg.get("tokens", []))
            res = pipeline.process_file(pdf_path, use_cache=True)
        except Exception as exc:
            errors += 1
            rec_id = f"{sha[:12]}_err"
            rows.append({
                "record_id": rec_id,
                "pdf_file": rel,
                "pdf_sha256": sha,
                "doc_group": doc_group,
                "pages": "",
                "extraction_status": "ERROR",
                "confidence": 0.0,
                "reconciliation_within_tolerance": False,
                "issues": f"{type(exc).__name__}: {exc}",
                "missing_required": "",
                "approval_status": "NEEDS_REVIEW",
                "reviewer_notes": "Corrupted or unreadable PDF",
            })
            done_shas.add(sha)
            processed_now += 1
            if processed_now % 15 == 0:
                _flush()
            continue

        invoices = res.get("invoices") or []
        if not invoices:
            rec_id = f"{sha[:12]}_empty"
            rows.append({
                "record_id": rec_id,
                "pdf_file": rel,
                "pdf_sha256": sha,
                "doc_group": doc_group,
                "pages": "",
                "extraction_status": "EMPTY",
                "confidence": 0.0,
                "reconciliation_within_tolerance": False,
                "issues": "No invoices detected",
                "missing_required": "invoice_number; invoice_date; invoice_value; currency",
                "approval_status": "NEEDS_REVIEW",
            })
        for inv_idx, inv in enumerate(invoices, start=1):
            data = inv.get("data", {})
            val_rep = inv.get("validation", {})
            rec_obj = val_rep.get("reconciliation") or {}
            rec_ok = bool(rec_obj.get("within_tolerance", False))
            rec_id = f"{sha[:12]}_inv{inv_idx}"
            status = inv.get("status", "REVIEW_REQUIRED")
            candidate_tag = "CANDIDATE_READY" if (status == "VALID" and (rec_ok or not data.get("line_items"))) else "NEEDS_REVIEW"

            rows.append({
                "record_id": rec_id,
                "pdf_file": rel,
                "pdf_sha256": sha,
                "doc_group": doc_group,
                "pages": ",".join(str(p) for p in inv.get("pages", [])),
                "extraction_status": status,
                "confidence": inv.get("confidence", 0.0),
                "reconciliation_within_tolerance": rec_ok,
                "issues": "; ".join(val_rep.get("issues", [])),
                "missing_required": "; ".join(val_rep.get("missing_required", [])),
                "invoice_number": data.get("invoice_number") or "",
                "invoice_date": data.get("invoice_date") or "",
                "po_number": data.get("po_number") or "",
                "currency": data.get("currency") or "",
                "invoice_value": data.get("invoice_value") if data.get("invoice_value") is not None else "",
                "consignor_name": data.get("consignor_name") or "",
                "consignor_address": data.get("consignor_address") or "",
                "consignee_name": data.get("consignee_name") or "",
                "consignee_address": data.get("consignee_address") or "",
                "country_of_origin": data.get("country_of_origin") or "",
                "hs_code": data.get("hs_code") or "",
                "gross_weight": data.get("gross_weight") if data.get("gross_weight") is not None else "",
                "net_weight": data.get("net_weight") if data.get("net_weight") is not None else "",
                "packages_count": data.get("packages_count") if data.get("packages_count") is not None else "",
                "incoterms": data.get("incoterms") or "",
                "tracking_id": data.get("tracking_id") or "",
                "line_items_count": len(data.get("line_items") or []),
                "evidence_notes": _check_text_evidence(data, full_text),
                "approval_status": candidate_tag,
                "reviewer_notes": "",
            })
            jsonl_map[rec_id] = {
                "record_id": rec_id,
                "pdf_file": rel,
                "pdf_sha256": sha,
                "pages": inv.get("pages", [1]),
                "ground_truth": data,
            }

        done_shas.add(sha)
        processed_now += 1
        if processed_now % 15 == 0:
            _flush()
            print(f"[REVIEW SHEET] Processed {processed_now} new PDFs (total rows={len(rows)})", flush=True)

    _flush()
    valid_candidates = sum(1 for r in rows if r.get("approval_status") == "CANDIDATE_READY")
    return {
        "unique_pdfs_available": len(unique_by_sha),
        "processed_new_pdfs": processed_now,
        "total_review_rows": len(rows),
        "candidate_ready_rows": valid_candidates,
        "errors": errors,
        "review_csv": str(out_csv),
        "candidates_jsonl": str(out_jsonl),
    }


def import_approved_review_csv(
    review_csv: Path,
    candidates_jsonl: Path,
    verified_gt_jsonl: Path,
    raw_dir: Path,
    train_dir: Path,
    val_size: float = 0.2,
) -> dict[str, Any]:
    """Convert human-approved rows (approval_status in APPROVED/VERIFIED/TRUE) to verified_ground_truth.jsonl and BIO splits."""
    if not review_csv.is_file():
        raise FileNotFoundError(f"Review CSV not found: {review_csv}")

    cand_map: dict[str, dict[str, Any]] = {}
    if candidates_jsonl.is_file():
        for line in candidates_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                obj = json.loads(line)
                cand_map[obj["record_id"]] = obj

    approved_tokens = {"APPROVED", "VERIFIED", "TRUE", "YES"}
    verified_records: list[dict[str, Any]] = []

    with review_csv.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            st = str(row.get("approval_status") or "").strip().upper()
            if st not in approved_tokens:
                continue

            rec_id = row.get("record_id", "")
            base_gt = dict(cand_map.get(rec_id, {}).get("ground_truth", {}))
            # Apply any manual edits made by the reviewer directly in CSV
            str_fields = (
                "invoice_number", "invoice_date", "po_number", "currency",
                "consignor_name", "consignor_address", "consignee_name", "consignee_address",
                "country_of_origin", "hs_code", "incoterms", "tracking_id",
            )
            for fld in str_fields:
                if fld in row and str(row[fld]).strip():
                    base_gt[fld] = str(row[fld]).strip()
                elif fld in row and str(row[fld]).strip() == "":
                    base_gt[fld] = None

            for num_fld in ("invoice_value", "gross_weight", "net_weight", "packages_count"):
                if num_fld in row and str(row[num_fld]).strip():
                    parsed = parse_locale_number(row[num_fld])
                    base_gt[num_fld] = int(parsed) if (num_fld == "packages_count" and parsed is not None) else parsed

            pages_list = [int(p) for p in str(row.get("pages") or "1").split(",") if p.strip().isdigit()] or [1]
            for pg in pages_list:
                verified_records.append({
                    "verified": True,
                    "record_id": rec_id,
                    "pdf_file": row["pdf_file"],
                    "page": pg,
                    "ground_truth": base_gt,
                })

    if not verified_records:
        raise ValueError(
            f"No rows with approval_status in {sorted(approved_tokens)} found in {review_csv}."
        )

    verified_gt_jsonl.parent.mkdir(parents=True, exist_ok=True)
    verified_gt_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in verified_records) + "\n",
        encoding="utf-8",
    )
    split_summary = build_verified_bio_dataset(
        verified_gt_jsonl=verified_gt_jsonl,
        raw_dir=raw_dir,
        out_dir=train_dir,
        val_size=val_size,
    )
    return {
        "approved_records": len(verified_records),
        "verified_gt_jsonl": str(verified_gt_jsonl),
        **split_summary,
    }
