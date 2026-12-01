"""Live Groq smoke test: python -m unittest -v backend.test_agents_smoke"""

import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from backend.app.agents.communication import communication_node
from backend.app.agents.discovery import discovery_node
from backend.app.agents.negotiation import negotiation_node
from backend.app.agents.parser import parser_node
from backend.app.state import HITLDecision, MessageType, Requisition, WorkflowStage
from backend.app.tools.vendor_db import seed_vendors


def _add_matching_smoke_vendor(db_path: Path, requisition: Requisition) -> None:
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            """
            INSERT INTO vendors (
                vendor_id, name, contact_email, region, categories,
                certifications, min_order_quantity, base_unit_price,
                currency, lead_time_days, reliability_score, payment_terms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "smoke-matching-vendor",
                "Smoke Test Supplier",
                "quotes@smoke-supplier.example",
                requisition.delivery_location,
                json.dumps([requisition.item_name.strip()]),
                json.dumps(requisition.compliance_or_quality_reqs),
                1,
                190.0,
                requisition.currency,
                14,
                0.95,
                "Net 30",
            ),
        )


class AgentSmokeTests(unittest.TestCase):
    def test_all_agents_with_groq_and_simulated_supplier_reply(self) -> None:
        print(
            "[INPUT] Set GROQ_API_KEY in .env or the environment. "
            "Set LLM_MODEL to override the default openai/gpt-oss-20b model. "
            "The smoke request must provide item, quantity, budget, "
            "delivery deadline, and location."
        )
        if not os.getenv("GROQ_API_KEY", "").strip():
            print("[STATUS] BLOCKED: GROQ_API_KEY is missing.")
            self.fail(
                "Set GROQ_API_KEY in .env or the environment to run this live test."
            )

        groq_model = os.getenv("LLM_MODEL", "openai/gpt-oss-20b").strip()
        if not groq_model:
            print("[STATUS] BLOCKED: LLM_MODEL is empty.")
            self.fail("Set LLM_MODEL to a Groq model ID.")

        print(
            "[STATUS] Starting all-agent smoke test with Groq "
            f"({groq_model})."
        )
        groq_settings = {
            "LLM_PROVIDER": "groq",
            "LLM_MODEL": groq_model,
            "PARSER_LLM_PROVIDER": "groq",
            "PARSER_LLM_MODEL": groq_model,
            "TAVILY_API_KEY": "",
        }
        with patch.dict(os.environ, groq_settings):
            parsed = parser_node(
                {
                    "raw_request": (
                        "We need 50 sensors  "
                        "compliance. Budget: USD 12,000. Deliver to Hyderabad by "
                        "2030-04-15."
                    ),
                    "human_feedback": [],
                }
            )
            if parsed["missing_fields"]:
                missing_fields = ", ".join(parsed["missing_fields"])
                print(
                    "[INPUT REQUIRED] Parser needs these fields: "
                    f"{missing_fields}."
                )
                self.fail(
                    "Add the missing requisition details to the smoke request."
                )
            self.assertEqual(parsed["current_stage"], WorkflowStage.DISCOVERING)
            requisition = parsed["requisition"]
            self.assertIsNotNone(requisition)
            assert requisition is not None
            self.assertIn("sensor", requisition.item_name.casefold())
            self.assertEqual(requisition.quantity, 50)
            self.assertEqual(requisition.budget_ceiling, 12000)
            print(
                "[PASS] Parser extracted requisition: "
                f"item={requisition.item_name!r}, quantity={requisition.quantity:g}, "
                f"certifications={requisition.compliance_or_quality_reqs}."
            )

            macro_results = [
                {
                    "title": "Lead-time check",
                    "content": "Confirm stock and delivery dates with suppliers.",
                    "source": "smoke-test",
                },
                {
                    "title": "Landed cost check",
                    "content": "Request itemized freight costs in each quote.",
                    "source": "smoke-test",
                },
            ]
            with tempfile.TemporaryDirectory(prefix="agent-smoke-") as temp_dir:
                vendor_db = Path(temp_dir) / "vendors.sqlite"
                seed_vendors(vendor_db)
                _add_matching_smoke_vendor(vendor_db, requisition)
                discovered = discovery_node(
                    {"requisition": requisition},
                    db_path=vendor_db,
                    macro_fetcher=lambda *_: macro_results,
                )

            self.assertEqual(discovered["current_stage"], WorkflowStage.NEGOTIATING)
            if not discovered["vendor_candidates"]:
                print(
                    "[INPUT REQUIRED] No seeded vendor matches the parsed "
                    f"requisition: item={requisition.item_name!r}, "
                    f"quantity={requisition.quantity:g}, "
                    f"certifications={requisition.compliance_or_quality_reqs}. "
                    "Check the test supplier fixture and parsed requirements."
                )
                self.fail("Discovery returned no eligible vendors.")
            print(
                "[INPUT] Discovery used the requisition, seeded vendor DB, "
                "a matching temporary supplier, and test macro data."
            )
            print(
                "[PASS] Discovery shortlisted "
                f"{len(discovered['vendor_candidates'])} vendor(s)."
            )

            negotiation_input = {
                "requisition": requisition,
                "vendor_candidates": discovered["vendor_candidates"],
                "macro_intel": discovered["macro_intel"],
                "quotes": [],
                "negotiation_history": [],
                "negotiation_round": 0,
                "max_negotiation_rounds": 3,
            }
            negotiation = negotiation_node(negotiation_input)
            self.assertEqual(negotiation["negotiation_action"], "SEND_RFQ")
            vendor = negotiation["selected_vendor"]
            self.assertIsNotNone(vendor)
            assert vendor is not None
            print("[PASS] Negotiation selected a vendor and recommended an RFQ.")

            communication_state = {
                "requisition": requisition,
                "selected_vendor": vendor,
                "selected_quote": None,
                "negotiation_action": negotiation["negotiation_action"],
                "negotiation_target_price": negotiation["negotiation_target_price"],
                "negotiation_talking_points": negotiation[
                    "negotiation_talking_points"
                ],
                "negotiation_recommended_tradeoffs": negotiation[
                    "negotiation_recommended_tradeoffs"
                ],
                "draft_email": None,
                "purchase_order": None,
                "raw_vendor_reply": None,
                "current_stage": negotiation["current_stage"],
                "negotiation_round": negotiation.get("negotiation_round", 0),
                "message_thread": [],
                "email_hitl_decision": HITLDecision.PENDING,
                "order_hitl_decision": HITLDecision.PENDING,
                "human_feedback": [],
            }
            email_result = communication_node(communication_state)
            draft = email_result["draft_email"]
            self.assertIsNotNone(draft)
            assert draft is not None
            self.assertEqual(draft.message_type, MessageType.RFQ)
            self.assertEqual(draft.recipient_email, vendor.contact_email)
            print("[PASS] Communication drafted an RFQ; no email was sent.")

            print(
                "[INPUT] Simulated supplier reply needs unit price, shipping cost, "
                "lead time, and payment terms."
            )
            reply_result = communication_node(
                {
                    **communication_state,
                    "raw_vendor_reply": (
                        "Unit price: USD 190.00 each. Shipping cost: USD 75.00. "
                        "Lead time: 14 days. Payment terms: Net 30."
                    ),
                }
            )
            self.assertEqual(
                reply_result["current_stage"],
                WorkflowStage.NEGOTIATING,
            )
            self.assertEqual(len(reply_result["quotes"]), 1)
            quote = reply_result["quotes"][0]
            self.assertEqual(quote.unit_price, 190)
            self.assertEqual(quote.shipping_cost, 75)
            self.assertEqual(quote.offered_lead_time_days, 14)
            self.assertEqual(quote.total_cost, 9575)
            print("[PASS] Communication parsed the simulated supplier reply.")

            accepted_negotiation = negotiation_node(
                {
                    **negotiation_input,
                    "quotes": reply_result["quotes"],
                    "negotiation_history": negotiation["negotiation_history"],
                }
            )
            self.assertEqual(
                accepted_negotiation["negotiation_action"],
                "ACCEPT_QUOTE",
            )
            purchase_order = accepted_negotiation["purchase_order"]
            self.assertIsNotNone(purchase_order)
            print("[PASS] Negotiation accepted the quote within the target.")

            acceptance_result = communication_node(
                {
                    **communication_state,
                    **accepted_negotiation,
                    "draft_email": None,
                    "email_hitl_decision": HITLDecision.PENDING,
                    "raw_vendor_reply": None,
                }
            )
            acceptance_draft = acceptance_result["draft_email"]
            self.assertIsNotNone(acceptance_draft)
            assert acceptance_draft is not None
            self.assertEqual(acceptance_draft.message_type, MessageType.AWARD)
            self.assertEqual(
                acceptance_draft.recipient_email,
                vendor.contact_email,
            )
            print("[PASS] Communication drafted quote acceptance; no email was sent.")


if __name__ == "__main__":
    unittest.main()
