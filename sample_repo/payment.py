"""Payment service module calling the deprecated v1 SDK."""

from __future__ import annotations

from fake_sdk import charge_card


def process_order_payment(amount: float) -> bool:
    """Process an order payment in dollars using the payments SDK."""
    return charge_card(amount)
