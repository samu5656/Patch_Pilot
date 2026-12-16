"""Simulated third-party payment SDK with v1 (deprecated) and v2 endpoints."""

from __future__ import annotations


def charge_card(amount: float) -> bool:
    """Deprecated v1 SDK function: charges amount in dollars and returns True."""
    if amount <= 0:
        raise ValueError("Amount must be positive")
    return True


def create_payment(amount_cents: int, currency: str = "USD") -> dict[str, str]:
    """New v2 SDK function: charges amount in integer cents and returns a status dict."""
    if not isinstance(amount_cents, int) or amount_cents <= 0:
        raise ValueError("amount_cents must be a positive integer")
    if not currency:
        raise ValueError("currency is required")
    return {"status": "ok", "id": "pay_v2_001"}
