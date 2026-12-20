"""Tests for OCR, rotated pages, PDF segmentation, missing weights, and dataset leakage."""

from __future__ import annotations

from pathlib import Path
import pymupdf
import pytest

from src.ml.layoutlmv3 import LayoutLMv3InvoiceExtractor
from src.ml.model_manager import MissingModelWeightsError
from src.ocr.reader import extract_document_tokens
from src.pipeline.hybrid_pipeline import HybridInvoicePipeline
from src.utils.dataset_audit import normalize_doc_stem, split_verified_records_by_document
from src.utils.text_utils import normalize_bbox


def _make_pdf(path: Path, pages_lines: list[list[tuple[int, int, str]]], rotate: int = 0) -> Path:
    doc = pymupdf.open()
    for lines in pages_lines:
        page = doc.new_page(width=595, height=842)
        for x, y, txt in lines:
            page.insert_text((x, y), txt, fontsize=11)
        if rotate:
            page.set_rotation(rotate)
    doc.save(str(path))
    doc.close()
    return path


def test_digital_single_page_pdf_pipeline(tmp_path: Path) -> None:
    pdf_path = _make_pdf(tmp_path / "single_inv.pdf", [[
        (40, 60, "COMMERCIAL INVOICE"),
        (40, 90, "Shipper: Alpha Tech GmbH"),
        (340, 90, "Consignee: Beta India Pvt. Ltd."),
        (40, 140, "Invoice No: INV-2026-101"),
        (40, 160, "Invoice Date: 2026-11-20"),
        (40, 180, "PO No: 4501598991"),
        (40, 200, "Country of Origin: Germany"),
        (40, 260, "Item Description"), (300, 260, "Qty"), (400, 260, "Unit Price"), (500, 260, "Amount"),
        (40, 290, "Control Valve"), (305, 290, "2"), (405, 290, "150.00"), (505, 290, "300.00"),
        (380, 360, "Grand Total: EUR 300.00"),
    ]])
    pipe = HybridInvoicePipeline(use_layoutlmv3=False, use_lightgbm=False)
    res = pipe.process_file(pdf_path, use_cache=False)
    assert res["total_invoices_found"] == 1
    inv = res["invoices"][0]
    assert inv["status"] == "VALID"
    data = inv["data"]
    assert data["invoice_number"] == "INV-2026-101"
    assert data["invoice_date"] == "2026-11-20"
    assert data["po_number"] == "4501598991"
    assert data["currency"] == "EUR"
    assert data["invoice_value"] == 300.0
    assert data["country_of_origin"] == "DE"
    assert len(data["line_items"]) == 1


def test_multipage_and_multi_invoice_and_packing_list(tmp_path: Path) -> None:
    pdf_path = _make_pdf(tmp_path / "multi_and_pl.pdf", [
        # Page 1: Invoice 1
        [
            (40, 60, "COMMERCIAL INVOICE"),
            (40, 90, "Invoice No: INV-1001"),
            (40, 110, "Invoice Date: 2026-10-01"),
            (40, 150, "Description"), (350, 150, "Qty"), (450, 150, "Amount"),
            (40, 180, "Sensor Board"), (355, 180, "1"), (455, 180, "200.00"),
        ],
        # Page 2: Continuation of Invoice 1
        [
            (40, 60, "Page 2 of 2"),
            (40, 120, "Description"), (350, 120, "Qty"), (450, 120, "Amount"),
            (40, 150, "Cable Kit"), (355, 150, "1"), (455, 150, "50.00"),
            (320, 240, "Grand Total: USD 250.00"),
        ],
        # Page 3: Separate Packing List (must NOT become a 2nd invoice or corrupt line items)
        [
            (40, 60, "PACKING LIST"),
            (40, 100, "Total Gross Weight: 18.5 KG"),
            (40, 120, "Total Packages: 3 Cartons"),
        ],
        # Page 4: Second distinct invoice
        [
            (40, 60, "COMMERCIAL INVOICE"),
            (40, 90, "Invoice No: INV-2002"),
            (40, 110, "Invoice Date: 2026-10-02"),
            (320, 240, "Grand Total: USD 500.00"),
        ],
    ])
    pipe = HybridInvoicePipeline(use_layoutlmv3=False, use_lightgbm=False)
    res = pipe.process_file(pdf_path, use_cache=False)
    assert res["total_invoices_found"] == 2
    inv1, inv2 = res["invoices"]
    assert inv1["data"]["invoice_number"] == "INV-1001"
    assert inv1["pages"] == [1, 2]
    assert len(inv1["data"]["line_items"]) == 2
    assert inv1["data"]["invoice_value"] == 250.0
    assert inv1["data"]["gross_weight"] == 18.5
    assert inv2["data"]["invoice_number"] == "INV-2002"
    assert inv2["pages"] == [4]
    assert inv2["data"]["invoice_value"] == 500.0


def test_scanned_image_pdf_and_rotated_page(tmp_path: Path) -> None:
    # Rotated digital PDF (90 degrees)
    rot_pdf = _make_pdf(tmp_path / "rotated.pdf", [[
        (40, 80, "Invoice No: ROT-9090"),
        (40, 110, "Invoice Date: 2026-11-15"),
        (40, 140, "Grand Total: USD 100.00"),
    ]], rotate=90)
    pages = extract_document_tokens(rot_pdf, use_cache=False, render_images=True)
    assert len(pages) == 1
    assert pages[0]["rotation"] == 90
    assert pages[0]["image"] is not None
    assert len(pages[0]["tokens"]) >= 4

    # Scanned-like image-only PDF (render page as raster image inside a PDF)
    src = _make_pdf(tmp_path / "src_img.pdf", [[
        (40, 80, "COMMERCIAL INVOICE"),
        (40, 120, "Invoice No: SCAN-777"),
        (40, 160, "Invoice Date: 2026-11-18"),
        (40, 200, "Grand Total: USD 450.00"),
    ]])
    src_doc = pymupdf.open(str(src))
    pix = src_doc[0].get_pixmap(dpi=150)
    src_doc.close()

    scan_pdf = tmp_path / "scanned_only.pdf"
    out_doc = pymupdf.open()
    pg = out_doc.new_page(width=pix.width, height=pix.height)
    pg.insert_image(pg.rect, stream=pix.tobytes("png"))
    out_doc.save(str(scan_pdf))
    out_doc.close()

    cache_dir = tmp_path / "ocr_cache"
    scan_pages_1 = extract_document_tokens(scan_pdf, use_cache=True, cache_root=cache_dir)
    assert scan_pages_1[0]["source"] == "rapidocr"
    assert any("SCAN-777" in t["text"] for t in scan_pages_1[0]["tokens"])
    # Second call reuses cache
    scan_pages_2 = extract_document_tokens(scan_pdf, use_cache=True, cache_root=cache_dir)
    assert scan_pages_2[0]["tokens"] == scan_pages_1[0]["tokens"]


def test_polygon_bbox_normalization() -> None:
    poly = [[100, 200], [300, 200], [300, 250], [100, 250]]
    assert normalize_bbox(poly, width=1000, height=1000) == [100, 200, 300, 250]
    two_pt = [[50, 100], [250, 300]]
    assert normalize_bbox(two_pt, width=1000, height=1000) == [50, 100, 250, 300]


def test_missing_model_weights_raises_clearly(tmp_path: Path) -> None:
    empty_model_dir = tmp_path / "config_only"
    empty_model_dir.mkdir()
    (empty_model_dir / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(MissingModelWeightsError):
        LayoutLMv3InvoiceExtractor(model_dir=empty_model_dir, require_weights=True)


def test_duplicate_filename_grouping_and_zero_leakage() -> None:
    assert normalize_doc_stem("2060983400_INV__e053afd2_signed (1).pdf") == normalize_doc_stem("2060983400_INV_.pdf")
    records = [
        {"pdf_file": "inv_a.pdf", "doc_group": normalize_doc_stem("inv_a.pdf")},
        {"pdf_file": "inv_a_signed (1).pdf", "doc_group": normalize_doc_stem("inv_a_signed (1).pdf")},
        {"pdf_file": "inv_b.pdf", "doc_group": normalize_doc_stem("inv_b.pdf")},
        {"pdf_file": "inv_c.pdf", "doc_group": normalize_doc_stem("inv_c.pdf")},
        {"pdf_file": "inv_d.pdf", "doc_group": normalize_doc_stem("inv_d.pdf")},
    ]
    tr, va = split_verified_records_by_document(records, val_size=0.4, random_state=42)
    tr_groups = {r["doc_group"] for r in tr}
    va_groups = {r["doc_group"] for r in va}
    assert tr_groups.isdisjoint(va_groups)


def test_lightgbm_loads_with_crlf_line_endings(tmp_path: Path) -> None:
    from src.ml.traditional import LightGBMTokenExtractor

    orig_model = Path("models/lgbm_booster.txt")
    orig_meta = Path("models/lgbm_meta.json")
    if not orig_model.is_file() or not orig_meta.is_file():
        pytest.skip("lgbm_booster.txt not present")

    crlf_model = tmp_path / "lgbm_crlf.txt"
    crlf_model.write_bytes(orig_model.read_bytes().replace(b"\n", b"\r\n"))
    ext = LightGBMTokenExtractor(model_path=crlf_model, meta_path=orig_meta, require_weights=True)
    assert ext.available is True
    assert ext.booster.num_trees() > 0


def test_review_sheet_generation_and_approval_import(tmp_path: Path) -> None:
    from src.utils.review_workflow import generate_review_sheet, import_approved_review_csv

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    _make_pdf(raw_dir / "inv1.pdf", [[
        (40, 60, "COMMERCIAL INVOICE"),
        (40, 90, "Invoice No: REV-101"),
        (40, 110, "Invoice Date: 2026-11-20"),
        (40, 140, "Grand Total: USD 200.00"),
    ]])
    _make_pdf(raw_dir / "inv2.pdf", [[
        (40, 60, "COMMERCIAL INVOICE"),
        (40, 90, "Invoice No: REV-202"),
        (40, 110, "Invoice Date: 2026-11-21"),
        (40, 140, "Grand Total: EUR 350.00"),
    ]])

    out_csv = tmp_path / "review.csv"
    out_jsonl = tmp_path / "candidates.jsonl"
    summary = generate_review_sheet(
        raw_dir=raw_dir,
        out_csv=out_csv,
        out_jsonl=out_jsonl,
        cache_root=tmp_path / "cache",
        resume=False,
    )
    assert summary["total_review_rows"] == 2
    assert out_csv.is_file()

    # Mark both rows APPROVED in CSV
    import csv as _csv
    with out_csv.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(_csv.DictReader(f))
        cols = list(rows[0].keys())
    for r in rows:
        r["approval_status"] = "APPROVED"
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = _csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    train_dir = tmp_path / "train_out"
    res = import_approved_review_csv(
        review_csv=out_csv,
        candidates_jsonl=out_jsonl,
        verified_gt_jsonl=tmp_path / "verified_ground_truth.jsonl",
        raw_dir=raw_dir,
        train_dir=train_dir,
        val_size=0.5,
    )
    assert res["approved_records"] == 2
    assert (train_dir / "train.jsonl").is_file()
    assert (train_dir / "val.jsonl").is_file()
