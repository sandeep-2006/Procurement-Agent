from pathlib import Path
from typing import Any, Callable

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from backend.app.agents.parser import get_parser_llm
from backend.app.state import (
    AgentLog,
    DiscoveryInputState,
    Requisition,
    VendorCandidate,
    WorkflowStage,
)
from backend.app.tools.macro_intel import fetch_macro_intel
from backend.app.tools.vendor_db import DEFAULT_DB_PATH, find_vendors_for_requisition


class DiscoveryOutput(BaseModel):
    ranked_vendor_ids: list[str] = Field(
        description="Shortlisted vendor IDs ordered from best to worst fit."
    )
    macro_intel: list[str] = Field(
        min_length=2,
        max_length=3,
        description=(
            "Two or three concise, actionable bullets summarizing pricing, tariff, "
            "or lead-time risks."
        ),
    )


_DISCOVERY_SYSTEM_PROMPT = """You are the synthesis step of a procurement discovery agent.
Rank only the supplied vendor IDs from best to worst fit for the requisition.
Respect the pre-filtered quantity, compliance, and lead-time constraints. Use
reliability, price, region, certifications, and the supplied macro intelligence
to order eligible vendors. Do not invent vendors or facts.

Summarize the supplied macro intelligence as two or three concise, actionable
bullet points for the Negotiation Brain. Focus on pricing, tariff, and lead-time
risks, and do not present offline general guidance as current news."""


def _macro_text(results: list[dict[str, Any]]) -> str:
    snippets: list[str] = []
    for result in results:
        title = str(result.get("title", "")).strip()
        content = str(result.get("content", result.get("snippet", ""))).strip()
        if title or content:
            snippets.append(f"{title}: {content}".strip(": "))
    return "\n".join(f"- {snippet}" for snippet in snippets) or "- No macro intel available."


def _default_synthesis(
    vendor_candidates: list[VendorCandidate],
    macro_results: list[dict[str, Any]],
) -> DiscoveryOutput:
    bullets = [
        f"- {str(result.get('content', result.get('snippet', ''))).strip()}"
        for result in macro_results
        if str(result.get("content", result.get("snippet", ""))).strip()
    ][:3]
    while len(bullets) < 2:
        bullets.append("- No additional supply-chain intelligence was available.")
    return DiscoveryOutput(
        ranked_vendor_ids=[vendor.vendor_id for vendor in vendor_candidates],
        macro_intel=bullets,
    )


def discovery_node(
    state: DiscoveryInputState,
    *,
    llm: Any | None = None,
    skip_llm: bool = False,
    db_path: str | Path = DEFAULT_DB_PATH,
    macro_fetcher: Callable[..., list[dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    requisition: Requisition | None = state["requisition"]
    if requisition is None:
        raise ValueError("Discovery requires a parsed requisition.")

    candidates = find_vendors_for_requisition(requisition, db_path=db_path)
    macro_results = (macro_fetcher or fetch_macro_intel)(
        requisition.item_name,
        requisition.delivery_location,
    )

    if skip_llm:
        synthesis = _default_synthesis(candidates, macro_results)
    else:
        synthesis_llm = llm if llm is not None else get_parser_llm()
        structured_llm = synthesis_llm.with_structured_output(DiscoveryOutput)
        synthesis = structured_llm.invoke(
            [
                SystemMessage(content=_DISCOVERY_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        f"Requisition:\n{requisition.model_dump_json()}\n\n"
                        "Eligible SQLite vendors (rank only these IDs):\n"
                        f"{[vendor.model_dump(mode='json') for vendor in candidates]}\n\n"
                        "Macro intelligence:\n"
                        f"{_macro_text(macro_results)}"
                    )
                ),
            ]
        )
        synthesis = DiscoveryOutput.model_validate(synthesis)

    candidates_by_id = {vendor.vendor_id: vendor for vendor in candidates}
    ranked_candidates: list[VendorCandidate] = []
    ranked_ids: set[str] = set()
    for vendor_id in synthesis.ranked_vendor_ids:
        vendor = candidates_by_id.get(vendor_id)
        if vendor is not None and vendor_id not in ranked_ids:
            ranked_candidates.append(vendor)
            ranked_ids.add(vendor_id)
    ranked_candidates.extend(
        vendor for vendor in candidates if vendor.vendor_id not in ranked_ids
    )

    sources = {result.get("source") for result in macro_results}
    if "offline_fallback" in sources:
        macro_source = "offline fallback"
    elif macro_results:
        macro_source = "live Tavily"
    else:
        macro_source = "no results"

    return {
        "vendor_candidates": ranked_candidates,
        "macro_intel": synthesis.macro_intel,
        "current_stage": (
            WorkflowStage.NEGOTIATING
            if ranked_candidates
            else WorkflowStage.PENDING_VENDOR_ADJUSTMENT
        ),
        "agent_logs": [
            AgentLog(
                agent_name="Discovery",
                action="shortlist_vendors",
                details=(
                    f"Shortlisted {len(ranked_candidates)} vendors; "
                    f"macro intel used {macro_source}."
                ),
            )
        ],
    }