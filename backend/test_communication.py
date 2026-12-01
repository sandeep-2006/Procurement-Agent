import unittest
from datetime import datetime, timedelta, timezone
from typing import Any

from backend.app.agents.communication import EmailDraft, validate_email_draft
from backend.app.state import Requisition, VendorCandidate


class EmailDraftQuantityTests(unittest.TestCase):
    def _state(self, quantity: float) -> dict[str, Any]:
        return {
            "requisition": Requisition(
                item_name="Industrial sensors",
                technical_specs="IP67",
                quantity=quantity,
                unit_of_measure="each",
                budget_ceiling=12000,
                delivery_deadline=datetime.now(timezone.utc) + timedelta(days=30),
                delivery_location="North America",
            ),
            "selected_vendor": VendorCandidate(
                vendor_id="test-vendor",
                vendor_name="Test Supplier",
                contact_email="quotes@test-supplier.example",
                estimated_lead_time_days=14,
                moq=1,
                historical_reliability_score=0.95,
            ),
        }

    def test_integer_quantity_does_not_require_decimal_suffix(self) -> None:
        state = self._state(50)
        draft = EmailDraft(
            to_email="quotes@test-supplier.example",
            subject="Request for quotation",
            body="Please quote 50 each industrial sensors.",
        )

        validate_email_draft(draft, state)

    def test_fractional_quantity_keeps_its_fraction(self) -> None:
        state = self._state(2.5)
        draft = EmailDraft(
            to_email="quotes@test-supplier.example",
            subject="Request for quotation",
            body="Please quote 2.5 each industrial sensors.",
        )

        validate_email_draft(draft, state)


if __name__ == "__main__":
    unittest.main()
