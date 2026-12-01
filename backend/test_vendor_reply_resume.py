import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from backend.app import api as api_module
from backend.app import graph as graph_module
from backend.app.graph import build_procurement_graph
from backend.app.state import (
    AgentLog,
    DraftMessage,
    HITLDecision,
    MessageType,
    NegotiationPlan,
    PurchaseOrder,
    Quote,
    Requisition,
    VendorCandidate,
    WorkflowStage,
)


class VendorReplyResumeTests(unittest.TestCase):
    def test_vendor_reply_resumes_the_same_checkpointed_thread(self) -> None:
        requisition = Requisition(
            item_name="industrial sensors",
            technical_specs="IP67 proximity sensors",
            quantity=50,
            unit_of_measure="each",
            budget_ceiling=12000,
            delivery_deadline=datetime.now(timezone.utc) + timedelta(days=30),
            delivery_location="North America",
        )
        vendor = VendorCandidate(
            vendor_id="resume-test-vendor",
            vendor_name="Resume Test Supplier",
            contact_email="quotes@resume-test.example",
            estimated_lead_time_days=14,
            moq=1,
            historical_reliability_score=0.95,
        )
        reply_text = (
            "Unit price: USD 190.00 each. Shipping cost: USD 75.00. "
            "Lead time: 14 days. Payment terms: Net 30."
        )
        received_replies: list[str] = []
        negotiation_call_count = 0

        def fake_parser_node(state: dict) -> dict:
            return {
                "requisition": requisition,
                "missing_fields": [],
                "current_stage": WorkflowStage.DISCOVERING,
            }

        def fake_discovery_node(state: dict) -> dict:
            return {
                "vendor_candidates": [vendor],
                "macro_intel": ["Confirm stock.", "Confirm freight."],
                "current_stage": WorkflowStage.NEGOTIATING,
            }

        def fake_negotiation_node(state: dict) -> dict:
            nonlocal negotiation_call_count
            negotiation_call_count += 1
            accepted_quote = state["quotes"][-1] if state["quotes"] else None
            action = "ACCEPT_QUOTE" if accepted_quote is not None else "SEND_RFQ"
            plan = NegotiationPlan(
                vendor_id=vendor.vendor_id,
                tco_score=90,
                risk_score=0.05,
                target_price=10500,
                walk_away_price=12000,
                counter_offer_terms={"action": action},
                reasoning="Test negotiation decision.",
            )
            result = {
                "risk_assessments": [plan],
                "negotiation_history": [plan],
                "selected_vendor": vendor,
                "selected_quote": accepted_quote,
                "negotiation_action": action,
                "negotiation_target_price": 10500,
                "negotiation_talking_points": [
                    "Confirm the total landed cost.",
                    "Confirm delivery timing.",
                ],
                "negotiation_recommended_tradeoffs": [],
                "current_stage": WorkflowStage.COMMUNICATING,
            }
            if accepted_quote is not None:
                result.update(
                    {
                        "purchase_order": PurchaseOrder(
                            po_number=f"PO-{accepted_quote.quote_id}",
                            vendor_id=vendor.vendor_id,
                            vendor_name=vendor.vendor_name,
                            itemized_lines=[],
                            final_total_amount=accepted_quote.total_cost,
                            agreed_payment_terms=accepted_quote.payment_terms,
                            expected_delivery_date=(
                                datetime.now(timezone.utc)
                                + timedelta(days=accepted_quote.offered_lead_time_days)
                            ),
                        ),
                        "order_hitl_decision": HITLDecision.PENDING,
                        "current_stage": WorkflowStage.PENDING_ORDER_APPROVAL,
                    }
                )
            return result

        def fake_communication_node(state: dict) -> dict:
            raw_reply = state.get("raw_vendor_reply")
            if raw_reply:
                received_replies.append(raw_reply)
                quote = Quote(
                    quote_id="quote-resume-test-1",
                    vendor_id=vendor.vendor_id,
                    round_number=1,
                    unit_price=190,
                    shipping_cost=75,
                    tax_amount=0,
                    total_cost=9575,
                    payment_terms="Net 30",
                    offered_lead_time_days=14,
                    valid_until=datetime.now(timezone.utc) + timedelta(days=7),
                )
                return {
                    "quotes": [quote],
                    "raw_vendor_reply": None,
                    "current_stage": WorkflowStage.NEGOTIATING,
                }

            action = state["negotiation_action"]
            return {
                "draft_email": DraftMessage(
                    message_id=f"resume-{negotiation_call_count}",
                    vendor_id=vendor.vendor_id,
                    recipient_email=vendor.contact_email,
                    message_type=(
                        MessageType.RFQ if action == "SEND_RFQ" else MessageType.AWARD
                    ),
                    subject=f"Test {action}",
                    body="Test email body.",
                ),
                "email_hitl_decision": HITLDecision.PENDING,
                "current_stage": WorkflowStage.PENDING_EMAIL_APPROVAL,
            }

        with tempfile.TemporaryDirectory(prefix="vendor-reply-resume-") as temp_dir:
            with (
                patch.object(graph_module, "parser_node", fake_parser_node),
                patch.object(graph_module, "discovery_node", fake_discovery_node),
                patch.object(graph_module, "negotiation_node", fake_negotiation_node),
                patch.object(graph_module, "communication_node", fake_communication_node),
                patch.object(
                    graph_module,
                    "send_email_message",
                    return_value={"status": "mock_sent"},
                ) as send_email,
            ):
                graph = build_procurement_graph(
                    str(Path(temp_dir) / "checkpoints.sqlite")
                )
                api_module.app.dependency_overrides[api_module.get_graph] = (
                    lambda: graph
                )
                self.addCleanup(api_module.app.dependency_overrides.clear)

                with TestClient(api_module.app) as client:
                    start_response = client.post(
                        "/procurements",
                        json={"raw_request": "Need 50 industrial sensors."},
                    )
                    self.assertEqual(start_response.status_code, 200)
                    started = start_response.json()
                    thread_id = started["thread_id"]
                    self.assertEqual(started["pending_action"], "email_approval")

                    approval_response = client.post(
                        f"/procurements/{thread_id}/email-decision",
                        json={"decision": "APPROVED"},
                    )
                    self.assertEqual(approval_response.status_code, 200)
                    waiting = approval_response.json()
                    self.assertEqual(
                        waiting["next_nodes"],
                        ["wait_for_vendor_reply"],
                        waiting,
                    )
                    self.assertIsNone(waiting["pending_action"])
                    send_email.assert_called_once()

                    reply_response = client.post(
                        f"/procurements/{thread_id}/vendor-reply",
                        json={"raw_vendor_reply": reply_text},
                    )
                    self.assertEqual(reply_response.status_code, 200)
                    resumed = reply_response.json()

        self.assertEqual(received_replies, [reply_text])
        self.assertEqual(negotiation_call_count, 2)
        self.assertEqual(resumed["thread_id"], thread_id)
        self.assertEqual(resumed["pending_action"], "email_approval")
        self.assertEqual(
            resumed["state"]["negotiation_action"],
            "ACCEPT_QUOTE",
        )
        self.assertEqual(
            resumed["state"]["quotes"][0]["total_cost"],
            9575,
        )
        self.assertEqual(
            resumed["state"]["draft_email"]["message_type"],
            "AWARD",
        )


if __name__ == "__main__":
    unittest.main()
