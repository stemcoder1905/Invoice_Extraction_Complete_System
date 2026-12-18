"""Tests for centralized field aliases, context guards, currency, HS codes, and normalization."""

from __future__ import annotations

import pytest

from src.extraction.field_aliases import resolve_field_alias
from src.extraction.normalizer import (
    deduplicate_repeated_text,
    detect_currency_in_text,
    normalize_country_of_origin,
    validate_candidate_for_field,
)
from src.extraction.regex_extractor import extract_regex_fields
from src.validation.schema import is_valid_hs_code


@pytest.mark.parametrize("label", [
    "Invoice Number", "Invoice No", "Inv No", "Inv #", "Invoice #", "Bill No",
])
def test_invoice_number_aliases(label: str) -> None:
    m = resolve_field_alias(label, nearby_value="INV-2026-001")
    assert m is not None
    assert m.canonical_field == "invoice_number"


@pytest.mark.parametrize("label", [
    "Invoice Date", "Date of Issue", "Bill Date", "Billing Date", "Inv. Date",
])
def test_invoice_date_aliases(label: str) -> None:
    m = resolve_field_alias(label, nearby_value="2026-11-20")
    assert m is not None
    assert m.canonical_field == "invoice_date"


@pytest.mark.parametrize("label", [
    "Purchase Order", "PO No", "P.O. Number", "Customer PO", "Order Reference",
])
def test_po_number_aliases(label: str) -> None:
    m = resolve_field_alias(label, nearby_value="4501598991")
    assert m is not None
    assert m.canonical_field == "po_number"


@pytest.mark.parametrize("label", [
    "Total Amount", "Grand Total", "Invoice Total", "Total Payable", "Amount Due",
])
def test_total_amount_aliases(label: str) -> None:
    m = resolve_field_alias(label, nearby_value="1,250.00")
    assert m is not None
    assert m.canonical_field == "invoice_value"


@pytest.mark.parametrize("label", ["Quantity", "Qty", "PCS", "Invoiced Qty"])
def test_quantity_aliases(label: str) -> None:
    m = resolve_field_alias(label)
    assert m is not None
    assert m.canonical_field == "quantity"


@pytest.mark.parametrize("label", ["Product Code", "Item Code", "Part Number", "SKU"])
def test_product_code_aliases(label: str) -> None:
    m = resolve_field_alias(label)
    assert m is not None
    assert m.canonical_field == "product_code"


def test_context_guards_prevent_false_positives() -> None:
    # Ship From must not become consignee; Ship To must not become consignor
    ship_from = resolve_field_alias("Ship From", nearby_value="Acme GmbH")
    assert ship_from is not None and ship_from.canonical_field == "consignor_name"
    ship_to = resolve_field_alias("Ship To", nearby_value="Beta Pvt Ltd")
    assert ship_to is not None and ship_to.canonical_field == "consignee_name"

    # Order Number must not become invoice_number
    order_no = resolve_field_alias("Purchase Order No", nearby_value="4501598991")
    assert order_no is not None and order_no.canonical_field == "po_number"

    # Generic Date must not become invoice_date
    generic_date = resolve_field_alias("Date", nearby_value="2026-11-20")
    assert generic_date is None

    # Item Total must not become invoice_value
    item_tot = resolve_field_alias("Line Total", nearby_value="100.00")
    assert item_tot is not None and item_tot.canonical_field == "amount"


def test_currency_disambiguation() -> None:
    assert detect_currency_in_text("Total Payable: S$ 1,200.00") == "SGD"
    assert detect_currency_in_text("Grand Total: A$ 850.50") == "AUD"
    assert detect_currency_in_text("Invoice Total: HK$ 4,500.00") == "HKD"
    assert detect_currency_in_text("Total Amount: NT$ 32,000.00") == "TWD"
    assert detect_currency_in_text("Grand Total: $ 990.00", priority_snippets=["Grand Total: $ 990.00"]) == "USD"
    # Question mark must NOT trigger EUR
    res = extract_regex_fields("Invoice No: INV-1001? Unknown field?")
    assert res.get("currency") is None


def test_hs_code_and_country_validation() -> None:
    assert is_valid_hs_code("8517.62.90") == "85176290"
    assert is_valid_hs_code("90272000") == "90272000"
    # Reject YYYYMMDD date and SAP PO number
    assert is_valid_hs_code("20261120") is None
    assert is_valid_hs_code("4501598991") is None

    # Case-sensitive ISO2 check prevents lowercase English words ("in", "us") becoming countries
    assert normalize_country_of_origin("in", strict_iso=True) is None
    assert normalize_country_of_origin("us", strict_iso=True) is None
    assert normalize_country_of_origin("IN", strict_iso=True) == "IN"
    assert normalize_country_of_origin("United States", strict_iso=True) == "US"
    assert not validate_candidate_for_field("country_of_origin", "MADEIN")


def test_deduplicate_repeated_party_text() -> None:
    repeated = "DIONEX CHINA LIMITED DIONEX CHINA LIMITED DIONEX CHINA LIMITED"
    assert deduplicate_repeated_text(repeated) == "DIONEX CHINA LIMITED"
