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


def test_dual_shipper_label_obo_and_address_guard() -> None:
    cells = [
        _cell("SELLER or SHIPPER", 33, 57, 127, 65),
        _cell("Qualcomm Semiconductor Limited o/b/o", 42, 72, 260, 83),
        _cell("Qualcomm Technologies, Inc.", 42, 83, 210, 94),
        _cell("No. 16-1 Zhanye 2nd Rd.", 42, 95, 190, 106),
        _cell("East District Hsinchu City Taiwan 300091", 42, 108, 250, 119),
        _cell("ULTIMATE CONSIGNEE", 33, 170, 140, 178),
        _cell("4 th Floor, Delphi B - Wing, Business Park, 400076, India", 42, 185, 340, 198),
        _cell("QUALCOMM India Private Limited", 42, 200, 260, 212),
    ]
    res = extract_parties_from_cells(cells)
    assert res["consignor_name"] == "Qualcomm Semiconductor Limited o/b/o Qualcomm Technologies, Inc."
    assert "Hsinchu City Taiwan 300091" in (res["consignor_address"] or "")
    assert res["consignee_name"] == "QUALCOMM India Private Limited"


def test_spatial_barriers_grouped_subrows_and_currency_row_skip() -> None:
    from src.extraction.normalizer import validate_candidate_for_field
    from src.extraction.spatial_extractor import spatial_extract_header_fields

    assert not validate_candidate_for_field("container_number", "RITM6647356")
    assert validate_candidate_for_field("container_number", "MSCU1234567")

    hdr_cells = [
        _cell("REFERENCE NO.", 494, 84, 570, 92),
        _cell("MAWB NO. / HAWB NO. / TRACKING NUM. / BILL OF LADING", 494, 113, 773, 121),
        _cell("1534340054", 493, 127, 566, 139),
        _cell("TOTAL LINE ITEM QUANTITY", 700, 379, 835, 388),
        _cell("TOTAL GROSS WEIGHT (Kgs)", 494, 407, 632, 416),
        _cell("4", 494, 418, 505, 428),
        _cell("TOTAL NET WEIGHT (Kgs)", 700, 407, 823, 415),
        _cell("3.2669", 700, 418, 740, 428),
        _cell("FREIGHT", 430, 825, 473, 834),
        _cell("PACKING", 580, 825, 625, 834),
        _cell("INVOICE TOTAL:", 732, 824, 837, 835),
        _cell("17680.72", 784, 834, 839, 846),
    ]
    hdr, _ = spatial_extract_header_fields(hdr_cells)
    assert hdr.get("tracking_id") == "1534340054"
    assert hdr.get("reference_number") is None
    assert hdr.get("gross_weight") == 4.0
    assert hdr.get("net_weight") == 3.2669
    assert hdr.get("invoice_value") == 17680.72
    assert hdr.get("freight_charges") is None

    table_cells = [
        _cell("TOTAL LINE ITEM QUANTITY", 700, 379, 835, 388),
        _cell("LINE No", 45, 469, 82, 478),
        _cell("ORDER NUMBER", 126, 469, 206, 478),
        _cell("NET WEIGHT PER UNIT (Kgs)", 394, 464, 478, 483),
        _cell("QUANTITY", 626, 462, 676, 471),
        _cell("UNIT SELLING PRICE", 720, 462, 820, 471),
        _cell("EXTENDED VALUE", 861, 462, 949, 471),
        # Data row + wrapped detail subrows + currency-only row that must be ignored
        _cell("1.0", 38, 488, 56, 500),
        _cell("RITM6647356", 103, 487, 186, 498),
        _cell("0", 381, 487, 388, 498),
        _cell("2", 611, 488, 618, 500),
        _cell("192.501500", 709, 487, 778, 498),
        _cell("385.00", 846, 487, 886, 498),
        _cell("ITEM DETAIL:", 33, 518, 87, 525),
        _cell("30-75973-101 / CCA, CCA TESTED", 98, 518, 312, 525),
        _cell("CoO TW QUANTITY 2.0", 33, 547, 140, 555),
        _cell("EXPORT HS 90309010005 IMPORT HS", 573, 574, 825, 585),
        _cell("EUR", 794, 710, 820, 722),
        _cell("43687.93", 840, 710, 898, 722),
    ]
    items, _ = extract_line_items_from_cells(table_cells, page_number=1)
    assert len(items) == 1
    assert items[0]["item_no"] == "1.0"
    assert items[0]["item_description"] == "30-75973-101 / CCA, CCA TESTED"
    assert items[0]["part_number"] == "30-75973-101"
    assert items[0]["quantity"] == 2.0
    assert items[0]["unit_price"] == 192.5015
    assert items[0]["amount"] == 385.0
    assert items[0]["country_of_origin"] == "TW"
    assert items[0]["hs_code"] == "90309010005"


def test_custom_json_format_and_terms_of_payment() -> None:
    from src.validation.schema import format_custom_invoice_json, format_custom_pipeline_output

    raw = {
        "invoice_number": "NAA/22552270",
        "consignor_address": "Plot B78+B79, MIDC Chakan, Pune 410501 India",
        "invoice_value": 61830.0,
        "currency": "EUR",
        "consignor_name": "Philips GBS LLP",
        "invoice_date": "2026-12-11",
        "country_of_origin": "IN",
        "incoterms": "EXW",
        "terms_of_payment": "Payment 75 days",
        "line_items": [
            {
                "item_description": "AC CEB M2 SER 3.0T",
                "unit_price": 123.66,
                "quantity": 500,
                "amount": 61830,
                "product_code": "300014138061",
                "unit": "PCS",
                "hs_code": "96200010",
            }
        ],
    }
    report, normalized = validate_invoice(raw)
    out = format_custom_invoice_json({"data": normalized, "confidence": report["confidence"]})
    inv = out["invoice"]
    assert list(inv.keys()) == [
        "invoice_number", "consignor_address", "invoice_value", "invoice_currency",
        "consignor_name", "invoice_date", "Consignee_Name", "Consignee_Address",
        "total_no_of_pkgs", "country_of_origin", "incoterms", "terms_of_payment",
        "confidence_score", "items",
    ]
    assert inv["invoice_number"] == "NAA/22552270"
    assert inv["invoice_value"] == 61830
    assert inv["invoice_currency"] == "EUR"
    assert inv["invoice_date"] == "11.12.2026"
    assert inv["Consignee_Name"] == ""
    assert inv["Consignee_Address"] == ""
    assert inv["total_no_of_pkgs"] == ""
    assert inv["terms_of_payment"] == "Payment 75 days"
    assert isinstance(inv["confidence_score"], str) and "." in inv["confidence_score"]
    assert inv["items"][0] == {
        "cntry_of_orig": "",
        "unit_price": 123.66,
        "item_description": "AC CEB M2 SER 3.0T",
        "quantity": 500,
        "item_value": 61830,
        "item_code": "300014138061",
        "uom": "pcs",
        "hsn": "96200010",
    }

    multi = format_custom_pipeline_output({"invoices": [{"data": normalized, "confidence": 0.99}, {"data": normalized, "confidence": 0.99}]})
    assert isinstance(multi, list) and len(multi) == 2 and "invoice" in multi[0]
