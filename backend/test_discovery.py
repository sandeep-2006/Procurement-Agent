import os
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from unittest.mock import patch
from uuid import uuid4

from pydantic import BaseModel

from backend.app.agents.discovery import DiscoveryOutput, discovery_node
from backend.app.state import Requisition, VendorCandidate, WorkflowStage
from backend.app.tools import macro_intel
from backend.app.tools.vendor_db import seed_vendors


class FakeStructuredLLM:
    def __init__(self, output: DiscoveryOutput) -> None:
        self.output = output
        self.schema: type[BaseModel] | None = None

    def with_structured_output(self, schema: type[BaseModel]) -> "FakeStructuredLLM":
        self.schema = schema
        return self

    def invoke(self, messages: list[Any]) -> DiscoveryOutput:
        return self.output


class MacroIntelTests(unittest.TestCase):
    def test_offline_fallback_is_cached_without_calling_tavily(self) -> None:
        query_item = f"cache-test-{uuid4()}"
        with (
            patch.dict(os.environ, {"TAVILY_API_KEY": ""}),
            patch.object(macro_intel, "TavilySearch") as tavily_search,
        ):
            first = macro_intel.fetch_macro_intel(query_item, "North America")
            second = macro_intel.fetch_macro_intel(query_item, "North America")

        self.assertEqual(len(first), 2)
        self.assertTrue(all(result["source"] == "offline_fallback" for result in first))
        self.assertEqual(first, second)
        tavily_search.assert_not_called()

    def test_tavily_options_query_and_score_filter(self) -> None:
        query_item = f"industrial sensors {uuid4()}"
        response = {
            "results": [
                {"title": "relevant", "content": "Relevant result", "score": 0.9},
                {"title": "weak", "content": "Weak result", "score": 0.2},
            ]
        }

        class FakeTavilySearch:
            instances: list["FakeTavilySearch"] = []

            def __init__(self, **options: Any) -> None:
                self.options = options
                self.__class__.instances.append(self)

            def invoke(self, request: dict[str, str]) -> dict[str, Any]:
                self.request = request
                return response

        with (
            patch.dict(os.environ, {"TAVILY_API_KEY": "test-key"}),
            patch.object(macro_intel, "TavilySearch", FakeTavilySearch),
        ):
            results = macro_intel.fetch_macro_intel(query_item, "North America")

        self.assertEqual([result["title"] for result in results], ["relevant"])
        self.assertEqual(results[0]["source"], "tavily")
        search = FakeTavilySearch.instances[-1]
        self.assertLess(len(search.request["query"]), 150)
        self.assertEqual(search.options["topic"], "news")
        self.assertEqual(search.options["time_range"], "month")
        self.assertEqual(search.options["max_results"], 3)
        self.assertEqual(search.options["search_depth"], "basic")
        self.assertFalse(search.options["include_raw_content"])
        self.assertFalse(search.options["include_images"])
        self.assertFalse(search.options["include_answer"])
        self.assertEqual(
            search.options["exclude_domains"],
            [
                "reddit.com",
                "quora.com",
                "pinterest.com",
                "facebook.com",
                "youtube.com",
                "instagram.com",
            ],
        )

    def test_tavily_api_error_uses_offline_fallback(self) -> None:
        query_item = f"api-error-test-{uuid4()}"
        with (
            patch.dict(os.environ, {"TAVILY_API_KEY": "test-key"}),
            patch.object(macro_intel, "TavilySearch", side_effect=RuntimeError("offline")),
        ):
            results = macro_intel.fetch_macro_intel(query_item)

        self.assertEqual(len(results), 2)
        self.assertTrue(all(result["source"] == "offline_fallback" for result in results))


class DiscoveryAgentTests(unittest.TestCase):
    def test_discovery_uses_sqlite_candidates_and_structured_synthesis(self) -> None:
        requisition = Requisition(
            item_name="industrial sensors",
            technical_specs="IP67 proximity sensors",
            quantity=50,
            unit_of_measure="each",
            budget_ceiling=12000,
            currency="USD",
            delivery_deadline=datetime.now(timezone.utc) + timedelta(days=25),
            delivery_location="North America",
            compliance_or_quality_reqs=["ISO-9001"],
        )
        synthesis = DiscoveryOutput(
            ranked_vendor_ids=["sensor-004", "sensor-001"],
            macro_intel=[
                "- Confirm supplier stock before accepting lead-time commitments.",
                "- Request itemized freight and tariff details to validate landed cost.",
            ],
        )
        fake_llm = FakeStructuredLLM(synthesis)
        macro_results = [
            {
                "title": "Offline lead-time note",
                "content": "Confirm stock and delivery dates.",
                "source": "offline_fallback",
            },
            {
                "title": "Offline cost note",
                "content": "Check freight and tariff costs.",
                "source": "offline_fallback",
            },
        ]

        with tempfile.TemporaryDirectory(prefix="discovery-db-") as temp_dir:
            db_path = Path(temp_dir) / "vendors.sqlite"
            seed_vendors(db_path)
            result = discovery_node(
                {"requisition": requisition},
                llm=fake_llm,
                db_path=db_path,
                macro_fetcher=lambda item, location: macro_results,
            )

        vendors = result["vendor_candidates"]
        self.assertTrue(all(isinstance(vendor, VendorCandidate) for vendor in vendors))
        self.assertEqual(
            [vendor.vendor_id for vendor in vendors],
            ["sensor-004", "sensor-001", "sensor-002"],
        )
        self.assertEqual(result["macro_intel"], synthesis.macro_intel)
        self.assertEqual(result["current_stage"], WorkflowStage.NEGOTIATING)
        self.assertIn("3 vendors", result["agent_logs"][0].details)
        self.assertIn("offline fallback", result["agent_logs"][0].details)
        self.assertEqual(fake_llm.schema, DiscoveryOutput)


def _has_tavily_api_key() -> bool:
    return bool(os.getenv("TAVILY_API_KEY", "").strip())


@unittest.skipUnless(_has_tavily_api_key(), "TAVILY_API_KEY is not configured.")
class LiveTavilyTests(unittest.TestCase):
    def test_fetch_macro_intel_returns_results_or_fallback(self) -> None:
        results = macro_intel.fetch_macro_intel(
            f"industrial sensor supply chain {uuid4()}",
            "North America",
        )

        self.assertIsInstance(results, list)


if __name__ == "__main__":
    unittest.main()
