"""End-to-end pytest suite for sample_repo."""

from __future__ import annotations

from checkout import calculate_order_total, complete_checkout
from payment import process_order_payment


def test_process_order_payment_succeeds() -> None:
    result = process_order_payment(25.0)
    assert result


def test_calculate_order_total() -> None:
    assert calculate_order_total(100.0, tax_rate=0.1) == 110.0


def test_complete_checkout_succeeds() -> None:
    message = complete_checkout(50.0)
    assert message == "Order confirmed for $50.00"
