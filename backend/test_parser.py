import os
import tempfile
import unittest
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch

from langgraph.types import Command

from backend.app import graph as graph_module
from backend.app.agents.parser import (
    ExtractedRequisition,
    get_parser_llm,
    get_requisition_parser_llm,
    parser_node,
    validate_extracted_requisition,
)
from backend.app.graph import build_procurement_graph
from backend.app.state import (
    AgentLog,
    HITLDecision,
    ProcurementState,
    Requisition,
    VendorCandidate,
    WorkflowStage,
)


class ValidateExtractedRequisitionTests(unittest.TestCase):
    def test_complete_requisition_is_validated(self) -> None:
        extracted = ExtractedRequisition(
            item_name="Industrial sensors",
            technical_specs="Proximity sensors",
            quantity=50,
            budget_ceiling=12000,
            delivery_deadline="2030-04-15",
            delivery_location="Warehouse 4",
        )

        requisition, missing_fields = validate_extracted_requisition(
            extracted,
            today=date(2030, 1, 1),
        )

        self.assertEqual(missing_fields, [])
        self.assertIsNotNone(requisition)
        assert requisition is not None
        self.assertEqual(requisition.unit_of_measure, "each")
        self.assertEqual(requisition.currency, "USD")
        self.assertEqual(requisition.delivery_deadline.date(), date(2030, 4, 15))

    def test_missing_budget_and_location_are_reported(self) -> None:
        extracted = ExtractedRequisition(
            item_name="Industrial sensors",
            quantity=50,
            delivery_deadline="2030-04-15",
        )

        requisition, missing_fields = validate_extracted_requisition(
            extracted,
            today=date(2030, 1, 1),
        )

        self.assertIsNone(requisition)
        self.assertEqual(
            missing_fields,
            ["budget_ceiling", "delivery_location"],
        )

    def test_negative_quantity_and_past_deadline_are_reported(self) -> None:
        extracted = ExtractedRequisition(
            item_name="Industrial sensors",
            quantity=-2,
            budget_ceiling=12000,
            delivery_deadline="2029-12-31",
            delivery_location="Warehouse 4",
        )

        requisition, missing_fields = validate_extracted_requisition(
            extracted,
            today=date(2030, 1, 1),
        )

        self.assertIsNone(requisition)
        self.assertEqual(
            missing_fields,
            [
                "quantity (must be greater than 0)",
                "delivery_deadline (must be in the future)",
            ],
        )

    def test_parser_node_accepts_an_injected_extractor(self) -> None:
        class FakeExtractor:
            def __init__(self) -> None:
                self.messages: list[Any] = []

            def invoke(self, messages: list[Any]) -> ExtractedRequisition:
                self.messages = messages
                return ExtractedRequisition(
                    item_name="Industrial sensors",
                    quantity=50,
                    budget_ceiling=12000,
                    delivery_deadline="2030-04-15",
                    delivery_location="Warehouse 4",
                )

        fake_extractor = FakeExtractor()
        result = parser_node(
            {
                "raw_request": "Need 50 industrial sensors.",
                "human_feedback": ["Deliver to Warehouse 4."],
            },
            extractor=fake_extractor,
        )

        self.assertEqual(result["current_stage"], WorkflowStage.DISCOVERING)
        self.assertEqual(result["missing_fields"], [])
        self.assertIn("Warehouse 4", fake_extractor.messages[1].content)

    def test_parser_llm_defaults_to_groq(self) -> None:
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("backend.app.agents.parser.init_chat_model") as init_chat_model,
        ):
            get_parser_llm()

        init_chat_model.assert_called_once_with(
            "openai/gpt-oss-20b",
            model_provider="groq",
            temperature=0,
        )

    def test_requisition_parser_llm_defaults_to_groq(self) -> None:
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("backend.app.agents.parser.init_chat_model") as init_chat_model,
        ):
            get_requisition_parser_llm()

        init_chat_model.assert_called_once_with(
            "openai/gpt-oss-20b",
            model_provider="groq",
            temperature=0,
        )

    def test_requisition_parser_llm_uses_parser_specific_settings(self) -> None:
        with (
            patch.dict(
                os.environ,
                {
                    "LLM_PROVIDER": "ollama",
                    "LLM_MODEL": "qwen3.5:2b",
                    "PARSER_LLM_PROVIDER": "groq",
                    "PARSER_LLM_MODEL": "openai/gpt-oss-20b",
                },
                clear=True,
            ),
            patch("backend.app.agents.parser.init_chat_model") as init_chat_model,
        ):
            get_requisition_parser_llm()

        init_chat_model.assert_called_once_with(
            "openai/gpt-oss-20b",
            model_provider="groq",
            temperature=0,
        )

    def test_parser_llm_rejects_google_and_openai(self) -> None:
        for provider in ("google_genai", "openai"):
            with self.subTest(provider=provider), patch.dict(
                os.environ,
                {"LLM_PROVIDER": provider},
                clear=True,
            ):
                with self.assertRaisesRegex(ValueError, "groq or ollama"):
                    get_parser_llm()

    def test_requisition_parser_llm_rejects_unsupported_provider(self) -> None:
        with patch.dict(
            os.environ,
            {"PARSER_LLM_PROVIDER": "openai"},
            clear=True,
        ):
            with self.assertRaisesRegex(
                ValueError,
                "PARSER_LLM_PROVIDER must be one of: groq or ollama",
            ):
                get_requisition_parser_llm()


class ParserClarificationLoopTests(unittest.TestCase):
    def test_missing_fields_pause_for_feedback_and_reparse(self) -> None:
        def fake_parser_node(state: dict[str, Any]) -> dict[str, Any]:
            if not state["human_feedback"]:
                return {
                    "missing_fields": ["budget_ceiling", "delivery_location"],
                    "current_stage": WorkflowStage.PARSING,
                    "agent_logs": [
                        AgentLog(
                            agent_name="Parser",
                            action="parse_request",
                            details="Budget and delivery location are missing.",
                        )
                    ],
                }

            return {
                "requisition": Requisition(
                    item_name="Industrial sensors",
                    technical_specs="Proximity sensors",
                    quantity=50,
                    unit_of_measure="each",
                    budget_ceiling=12000,
                    currency="USD",
                    delivery_deadline=datetime(
                        2030,
                        4,
                        15,
                        tzinfo=timezone.utc,
                    ),
                    delivery_location="Warehouse 4",
                ),
                "missing_fields": [],
                "current_stage": WorkflowStage.DISCOVERING,
                "agent_logs": [
                    AgentLog(
                        agent_name="Parser",
                        action="parse_request",
                        details="Requisition completed from human clarification.",
                    )
                ],
            }

        def fake_discovery_node(state: dict[str, Any]) -> dict[str, Any]:
            return {
                "vendor_candidates": [
                    VendorCandidate(
                        vendor_id="test-vendor",
                        vendor_name="Test Supplier",
                        contact_email="quotes@test-supplier.example",
                        estimated_lead_time_days=10,
                        moq=1,
                        historical_reliability_score=0.9,
                    )
                ],
                "macro_intel": [
                    "Confirm current stock availability.",
                    "Confirm delivery dates with the supplier.",
                ],
                "current_stage": WorkflowStage.NEGOTIATING,
                "agent_logs": [
                    AgentLog(
                        agent_name="Discovery",
                        action="shortlist_vendors",
                        details="Shortlisted a test vendor.",
                    )
                ],
            }

        initial_state: ProcurementState = {
            "raw_request": "We need 50 industrial sensors by 2030-04-15.",
            "requisition": None,
            "missing_fields": [],
            "vendor_candidates": [],
            "macro_intel": [],
            "risk_assessments": [],
            "selected_vendor": None,
            "draft_email": None,
            "purchase_order": None,
            "current_stage": WorkflowStage.PARSING,
            "negotiation_round": 0,
            "max_negotiation_rounds": 3,
            "email_hitl_decision": HITLDecision.PENDING,
            "order_hitl_decision": HITLDecision.PENDING,
            "last_error": None,
            "retry_count": 0,
            "quotes": [],
            "negotiation_history": [],
            "message_thread": [],
            "human_feedback": [],
            "agent_logs": [],
        }

        with tempfile.TemporaryDirectory(prefix="parser-hitl-") as temp_dir:
            config = {"configurable": {"thread_id": "parser-hitl-smoke"}}

            with (
                patch.object(
                    graph_module,
                    "parser_node",
                    side_effect=fake_parser_node,
                ),
                patch.object(
                    graph_module,
                    "discovery_node",
                    side_effect=fake_discovery_node,
                ),
            ):
                graph = build_procurement_graph(
                    str(Path(temp_dir) / "checkpoints.sqlite")
                )
                graph.invoke(initial_state, config)
                paused_state = graph.get_state(config)
                self.assertEqual(paused_state.next, ("request_missing_fields",))
                self.assertEqual(
                    paused_state.values["missing_fields"],
                    ["budget_ceiling", "delivery_location"],
                )

                graph.invoke(
                    Command(
                        resume="The budget is $12,000 USD and delivery location is Warehouse 4."
                    ),
                    config,
                )
                resumed_state = graph.get_state(config)

        self.assertIn("send_email", resumed_state.next)
        self.assertEqual(resumed_state.values["missing_fields"], [])
        self.assertEqual(resumed_state.values["requisition"].budget_ceiling, 12000)
        self.assertEqual(
            resumed_state.values["requisition"].delivery_location,
            "Warehouse 4",
        )
        self.assertEqual(
            resumed_state.values["human_feedback"],
            ["The budget is $12,000 USD and delivery location is Warehouse 4."],
        )


def _has_groq_api_key_for_parser() -> bool:
    provider = os.getenv("PARSER_LLM_PROVIDER", "ollama").strip().lower()
    return provider == "groq" and bool(os.getenv("GROQ_API_KEY"))


@unittest.skipUnless(
    _has_groq_api_key_for_parser(),
    "The parser Groq integration test requires PARSER_LLM_PROVIDER=groq and GROQ_API_KEY.",
)
class LiveParserTests(unittest.TestCase):
    def test_parser_node_extracts_from_messy_request(self) -> None:
        result = parser_node(
            {
                "raw_request": (
                    "Need fifty industrial proximity sensors, budget is $12k USD, "
                    "send them to Warehouse 4 by 2030-04-15."
                ),
                "human_feedback": [],
            }
        )

        self.assertEqual(result["current_stage"], WorkflowStage.DISCOVERING)
        self.assertEqual(result["missing_fields"], [])
        self.assertEqual(result["requisition"].quantity, 50)


if __name__ == "__main__":
    unittest.main()
