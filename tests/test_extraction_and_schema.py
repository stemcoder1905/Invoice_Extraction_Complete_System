"""Tests for party extraction, line items, schema validation, and reconciliation."""

from __future__ import annotations

from src.extraction.party_extractor import extract_parties_from_cells
from src.extraction.spatial_extractor import extract_line_items_from_cells, group_tokens_into_cells
from src.validation.schema import CommercialInvoiceSchema, validate_invoice


def _cell(text: str, x0: int, y0: int, x1: int, y1: int, page: int = 1) -> dict:
    return {"text": text, "x0": x0, "y0": y0, "x1": x1, "y1": y1, "box": [x0, y0, x1, y1], "bbox": [x0, y0, x1, y1], "page": page}


def test_party_extraction_left_right_independent_and_no_copy() -> None:
    cells = [
        _cell("Shipper:", 40, 80, 120, 95),
        _cell("Acme Electronics GmbH", 40, 105, 260, 122),
        _cell("Hauptstrasse 12", 40, 128, 200, 142),
        _cell("80331 Munich, Germany", 40, 148, 230, 162),
        _cell("Consignee:", 540, 80, 630, 95),
        _cell("Zenith India Pvt. Ltd.", 540, 105, 760, 122),
        _cell("Plot 42, MIDC Pune", 540, 128, 740, 142),
        _cell("410501 India", 540, 148, 690, 162),
    ]
    res = extract_parties_from_cells(cells)
    assert res["consignor_name"] == "Acme Electronics GmbH"
    assert "Munich" in (res["consignor_address"] or "")
    assert res["consignee_name"] == "Zenith India Pvt. Ltd."
    assert "Pune" in (res["consignee_address"] or "")

    # Never copy consignor into consignee when consignee is absent
    only_shipper = [_cell("Shipper:", 40, 80, 120, 95), _cell("Acme Electronics GmbH", 40, 105, 260, 122)]
    res_single = extract_parties_from_cells(only_shipper)
    assert res_single["consignor_name"] == "Acme Electronics GmbH"
    assert res_single["consignee_name"] is None


def test_line_item_extraction_wrapped_header_and_ml_fallback() -> None:
    # Wrapped 2-line header + wrapped description + lowercase "in" inside description
    tokens = [
        _cell("Item", 40, 300, 80, 314),
        _cell("Description", 120, 300, 220, 314),
        _cell("Qty", 480, 300, 520, 314),
        _cell("Unit", 600, 295, 640, 308),
        _cell("Price", 600, 310, 645, 322),
        _cell("Amount", 760, 300, 830, 314),
        # Data row
        _cell("1", 40, 340, 55, 354),
        _cell("Sensor module in housing", 120, 340, 340, 354),
        _cell("10", 485, 340, 510, 354),
        _cell("25.00", 605, 340, 650, 354),
        _cell("250.00", 770, 340, 830, 354),
        # Continuation description line
        _cell("HS Code: 90272000", 120, 360, 270, 374),
        _cell("Grand Total", 600, 420, 700, 436),
        _cell("250.00", 770, 420, 830, 436),
    ]
    cells = group_tokens_into_cells(tokens)
    items, _ = extract_line_items_from_cells(cells, page_number=1)
    assert len(items) == 1
    assert items[0]["quantity"] == 10.0
    assert items[0]["unit_price"] == 25.0
    assert items[0]["amount"] == 250.0
    assert items[0]["hs_code"] == "90272000"
    assert items[0]["country_of_origin"] is None  # "in" was NOT treated as India

    # ML token assembly fallback when table headers are absent
    ml_toks = [
        {"text": "Widget-A", "entity": "PRODUCT_CODE", "x0": 40, "y0": 400, "x1": 100, "y1": 415, "score": 0.9},
        {"text": "5", "entity": "QUANTITY", "x0": 300, "y0": 400, "x1": 320, "y1": 415, "score": 0.9},
        {"text": "PCS", "entity": "UOM", "x0": 330, "y0": 400, "x1": 360, "y1": 415, "score": 0.9},
        {"text": "100.00", "entity": "AMOUNT", "x0": 700, "y0": 400, "x1": 760, "y1": 415, "score": 0.92},
    ]
    ml_items, _ = extract_line_items_from_cells([_cell("No header", 40, 200, 120, 215)], ml_line_tokens=ml_toks)
    assert len(ml_items) == 1
    assert ml_items[0]["product_code"] == "Widget-A"
    assert ml_items[0]["unit"] == "PCS"
    assert ml_items[0]["amount"] == 100.0


def test_schema_validation_aliases_and_reconciliation() -> None:
    raw = {
        "invoice no": "INV-2026-99",
        "invoice_date": "17-Sep-2026",
        "purchase_order_number": "PO-7788",
        "number_of_packages": "4 Cartons",
        "currency": "EUR",
        "invoice_value": "1.250,00",
        "gross_weight": 50.0,
        "net_weight": 60.0,  # invalid: net > gross
        "line_items": [
            {"description": "Part A", "quantity": 2, "UOM": "PCS", "unit_price": 500, "item_value": 1000},
            {"description": "Part B", "quantity": 1, "UOM": "EA", "unit_price": 250, "item_value": 250},
        ],
    }
    report, normalized = validate_invoice(raw)
    assert normalized["po_number"] == "PO-7788"
    assert normalized["packages_count"] == 4
    assert normalized["invoice_value"] == 1250.0
    assert report["reconciliation"]["within_tolerance"] is True
    assert "Net weight exceeds gross weight" in report["issues"]
    assert report["status"] == "REVIEW_REQUIRED"

    # Valid case
    raw["net_weight"] = 45.0
    report_ok, _ = validate_invoice(raw)
    assert report_ok["status"] == "VALID"

    # Invalid labels / types rejected cleanly
    inv = CommercialInvoiceSchema(hs_code="20261120", currency="ZZZ", incoterms="INVALID")
    assert inv.hs_code is None
    assert inv.currency is None
    assert inv.incoterms is None
