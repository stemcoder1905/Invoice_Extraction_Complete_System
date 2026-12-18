"""Dataset quality audit, SHA-256 + base-stem deduplication, and verified-only dataset builder."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Optional
from sklearn.model_selection import GroupShuffleSplit

from src.ocr.reader import extract_document_tokens
from src.utils.text_utils import strip_cjk

CANONICAL_BIO_FIELDS = [
    "invoice_number", "invoice_date", "due_date", "po_number", "reference_number",
    "currency", "invoice_value", "subtotal", "tax_amount", "discount", "freight_charges",
    "incoterms", "consignor_name", "consignor_address", "consignee_name", "consignee_address",
    "buyer_name", "seller_name", "country_of_origin", "gross_weight", "net_weight",
    "packages_count", "tracking_id", "container_number", "hs_code", "cbm", "eccn",
    "item_no", "product_code", "part_number", "item_description", "quantity",
    "unit", "unit_price", "tax", "amount",
]


def build_bio_label_list() -> list[str]:
    labels = ["O"]
    for field in CANONICAL_BIO_FIELDS:
        u = field.upper()
        labels.append(f"B-{u}")
        labels.append(f"I-{u}")
    return labels


def normalize_doc_stem(pdf_path: Path | str) -> str:
    """Normalize filenames so '_signed', '_gray', '(1)', '_compressed' map to one document group."""
    stem = Path(pdf_path).stem.lower()
    stem = re.sub(r"_(?:[ef]053af[0-9a-f]{2}|gray|signed|compressed|merged)+", "", stem)
    stem = re.sub(r"\s*\(\d+\)\s*|\s+\d+$", "", stem)
    stem = re.sub(r"[-_]+", "_", stem).strip(" _-")
    return stem or Path(pdf_path).stem.lower()


def audit_existing_datasets(project_root: Path) -> dict[str, Any]:
    """Audit train.jsonl, val.jsonl, label_audit.csv, and raw PDFs for duplicates, leakage, and unverified labels."""
    train_dir = project_root / "training_data"
    raw_dir = project_root / "raw_invoices"
    out_dir = project_root / "outputs"

    # 1. Deduplication scan on raw_invoices
    pdfs = sorted({p.resolve() for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".pdf"})
    sha_groups: dict[str, list[str]] = defaultdict(list)
    stem_groups: dict[str, list[str]] = defaultdict(list)
    for pdf in pdfs:
        digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
        sha_groups[digest].append(str(pdf.relative_to(raw_dir)))
        stem_groups[normalize_doc_stem(pdf)].append(str(pdf.relative_to(raw_dir)))

    exact_dups = {k: v for k, v in sha_groups.items() if len(v) > 1}
    stem_dups = {k: v for k, v in stem_groups.items() if len(v) > 1}

    # 2. Check existing train.jsonl & val.jsonl leakage & class balance
    split_stats: dict[str, Any] = {}
    pdf_sets: dict[str, set[str]] = {}
    stem_sets: dict[str, set[str]] = {}
    tag_counts: Counter = Counter()

    for split in ("train.jsonl", "val.jsonl"):
        p = train_dir / split
        if not p.is_file():
            continue
        rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        pdfs_in_split = [r.get("pdf_file", "") for r in rows]
        pdf_sets[split] = set(pdfs_in_split)
        stem_sets[split] = {normalize_doc_stem(x) for x in pdfs_in_split if x}
        aug_cnt = sum(1 for r in rows if str(r.get("id", "")).endswith("_aug"))
        tok_total = sum(len(r.get("ner_tags", [])) for r in rows)
        o_total = sum(sum(1 for t in r.get("ner_tags", []) if t == 0) for r in rows)
        if split == "train.jsonl":
            for r in rows:
                tag_counts.update(r.get("ner_tags", []))
        split_stats[split] = {
            "rows": len(rows),
            "unique_pdfs": len(pdf_sets[split]),
            "unique_doc_stems": len(stem_sets[split]),
            "augmented_rows": aug_cnt,
            "total_tokens": tok_total,
            "o_token_ratio": round(o_total / max(1, tok_total), 4),
        }

    path_overlap = sorted(pdf_sets.get("train.jsonl", set()) & pdf_sets.get("val.jsonl", set()))
    stem_overlap = sorted(stem_sets.get("train.jsonl", set()) & stem_sets.get("val.jsonl", set()))

    labels_meta = {}
    if (train_dir / "labels.json").is_file():
        labels_meta = json.loads((train_dir / "labels.json").read_text(encoding="utf-8"))
    id2label = {int(k): v for k, v in labels_meta.get("id2label", {}).items()}
    missing_bio_labels = [
        id2label[idx] for idx in sorted(id2label)
        if idx != 0 and tag_counts.get(idx, 0) == 0
    ]

    # 3. Audit label_audit.csv & verified_ground_truth.jsonl
    audit_csv = train_dir / "label_audit.csv"
    audit_summary: dict[str, Any] = {"exists": audit_csv.is_file(), "total_rows": 0, "approved_rows": 0}
    if audit_csv.is_file():
        with audit_csv.open("r", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        audit_summary["total_rows"] = len(rows)
        audit_summary["review_status_counts"] = dict(Counter(r.get("review_status", "") for r in rows))
        audit_summary["approved_rows"] = sum(
            1 for r in rows if str(r.get("review_status", "")).strip().upper() in {"APPROVED", "VERIFIED"}
        )

    verified_gt_path = train_dir / "verified_ground_truth.jsonl"
    verified_count = 0
    if verified_gt_path.is_file():
        verified_count = sum(1 for line in verified_gt_path.read_text(encoding="utf-8").splitlines() if line.strip())

    # 4. Audit outputs/*_result.json validity vs actual required fields
    out_files = list(out_dir.glob("*_result.json"))
    status_counts: Counter = Counter()
    valid_missing_req: Counter = Counter()
    for jf in out_files:
        try:
            d = json.loads(jf.read_text(encoding="utf-8"))
            for inv in d.get("invoices", []):
                st = inv.get("status", "UNKNOWN")
                status_counts[st] += 1
                if st == "VALID":
                    data = inv.get("data", {})
                    for req in ("invoice_number", "invoice_date", "invoice_value", "currency"):
                        if not data.get(req):
                            valid_missing_req[req] += 1
        except Exception:
            continue

    report = {
        "raw_pdfs_total": len(pdfs),
        "unique_sha256_pdfs": len(sha_groups),
        "exact_sha256_duplicate_groups": len(exact_dups),
        "normalized_stem_duplicate_groups": len(stem_dups),
        "existing_splits": split_stats,
        "leakage": {
            "train_val_pdf_path_overlap_count": len(path_overlap),
            "train_val_pdf_path_overlap_sample": path_overlap[:10],
            "train_val_doc_stem_overlap_count": len(stem_overlap),
            "train_val_doc_stem_overlap_sample": stem_overlap[:10],
        },
        "missing_bio_labels_in_train": missing_bio_labels,
        "label_audit_csv": audit_summary,
        "verified_ground_truth_jsonl_records": verified_count,
        "outputs_status_counts": dict(status_counts),
        "outputs_valid_but_missing_required": dict(valid_missing_req),
        "ready_for_supervised_training": verified_count > 0 or audit_summary["approved_rows"] > 0,
    }

    reports_dir = project_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "dataset_quality_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return report


def split_verified_records_by_document(
    records: list[dict[str, Any]],
    val_size: float = 0.2,
    random_state: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split verified records into train/val strictly grouped by document SHA/stem (zero leakage)."""
    if len(records) < 2:
        return records, []
    groups = [
        r.get("doc_group") or r.get("pdf_sha256") or normalize_doc_stem(r.get("pdf_file", str(idx)))
        for idx, r in enumerate(records)
    ]
    unique_groups = set(groups)
    if len(unique_groups) < 2:
        return records, []

    splitter = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=random_state)
    train_idx, val_idx = next(splitter.split(records, groups=groups))
    return [records[i] for i in train_idx], [records[i] for i in val_idx]


def build_verified_bio_dataset(
    verified_gt_jsonl: Path,
    raw_dir: Path,
    out_dir: Path,
    val_size: float = 0.2,
) -> dict[str, Any]:
    """Build train.jsonl / val.jsonl / labels.json strictly from human-verified ground truth."""
    if not verified_gt_jsonl.is_file():
        raise FileNotFoundError(
            f"Verified ground-truth file not found: {verified_gt_jsonl}. "
            "Training is blocked until verified/approved ground-truth annotations are provided."
        )

    raw_records = [
        json.loads(line) for line in verified_gt_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    verified_records = [r for r in raw_records if r.get("verified", False) is True]
    if not verified_records:
        raise ValueError(
            f"No records with verified=true found in {verified_gt_jsonl}. Refusing to train on unverified data."
        )

    labels = build_bio_label_list()
    label2id = {lbl: i for i, lbl in enumerate(labels)}
    id2label = {i: lbl for i, lbl in enumerate(labels)}

    # Deduplicate by SHA-256 + page before splitting
    deduped: list[dict[str, Any]] = []
    seen_doc_pages: set[tuple[str, int]] = set()
    for rec in verified_records:
        pdf_rel = rec["pdf_file"]
        pdf_path = Path(pdf_rel) if Path(pdf_rel).is_absolute() else (raw_dir / pdf_rel)
        if not pdf_path.is_file():
            continue
        sha = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
        page_num = int(rec.get("page", 1))
        if (sha, page_num) in seen_doc_pages:
            continue
        seen_doc_pages.add((sha, page_num))

        if "words" in rec and "bboxes" in rec and "ner_tags" in rec:
            words, bboxes, ner_tags = rec["words"], rec["bboxes"], rec["ner_tags"]
        else:
            pages = extract_document_tokens(pdf_path, use_cache=True, render_images=False)
            page_toks = next((p["tokens"] for p in pages if p["page"] == page_num), [])
            words = [strip_cjk(t["text"]) for t in page_toks if strip_cjk(t["text"])]
            bboxes = [t["bbox"] for t in page_toks if strip_cjk(t["text"])]
            ner_tags = _align_verified_fields_to_tokens(words, rec.get("ground_truth", {}), label2id)

        if not words:
            continue
        deduped.append({
            "id": f"{pdf_path.stem}_p{page_num}",
            "pdf_file": str(pdf_rel),
            "pdf_sha256": sha,
            "doc_group": normalize_doc_stem(pdf_path),
            "page": page_num,
            "words": words,
            "bboxes": bboxes,
            "ner_tags": [label2id[t] if isinstance(t, str) else int(t) for t in ner_tags],
        })

    train_recs, val_recs = split_verified_records_by_document(deduped, val_size=val_size)

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "labels.json").write_text(
        json.dumps({"labels": labels, "label2id": label2id, "id2label": id2label}, indent=2),
        encoding="utf-8",
    )
    (out_dir / "train.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_recs) + ("\n" if train_recs else ""),
        encoding="utf-8",
    )
    (out_dir / "val.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in val_recs) + ("\n" if val_recs else ""),
        encoding="utf-8",
    )
    return {
        "total_verified_pages": len(deduped),
        "train_pages": len(train_recs),
        "val_pages": len(val_recs),
        "unique_doc_groups": len({r["doc_group"] for r in deduped}),
    }


def _align_verified_fields_to_tokens(
    words: list[str],
    gt: dict[str, Any],
    label2id: dict[str, int],
) -> list[int]:
    norm_words = [re.sub(r"[^A-Za-z0-9./-]", "", w).lower() for w in words]
    tags = ["O"] * len(words)

    def _tag_val(field_name: str, value: Any) -> None:
        if value in (None, "", []):
            return
        if isinstance(value, list):
            for elem in value:
                _tag_val(field_name, elem)
            return
        parts = [re.sub(r"[^A-Za-z0-9./-]", "", p).lower() for p in str(value).split()]
        parts = [p for p in parts if p]
        if not parts:
            return
        span = len(parts)
        for i in range(len(norm_words) - span + 1):
            if norm_words[i:i + span] == parts and all(tags[j] == "O" for j in range(i, i + span)):
                b_lbl = f"B-{field_name.upper()}"
                i_lbl = f"I-{field_name.upper()}"
                if b_lbl in label2id:
                    tags[i] = b_lbl
                    for j in range(i + 1, i + span):
                        tags[j] = i_lbl if i_lbl in label2id else b_lbl

    for k, v in gt.items():
        if k != "line_items":
            _tag_val(k, v)
    for item in gt.get("line_items", []) or []:
        if isinstance(item, dict):
            for k, v in item.items():
                _tag_val(k, v)

    return [label2id.get(t, 0) for t in tags]
