import os
from datetime import date, datetime, timedelta, timezone
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END
from pydantic import BaseModel, Field

from backend.app.agents.parser import get_parser_llm
from backend.app.state import (
    AgentLog,
    HITLDecision,
    NegotiationInputState,
    NegotiationPlan,
    PurchaseOrder,
    Quote,
    Requisition,
    VendorCandidate,
    WorkflowStage,
)


class NegotiationBrief(BaseModel):
    talking_points: list[str] = Field(min_length=2, max_length=4)
    recommended_tradeoffs: list[str] = Field(default_factory=list)
    rationale: str


_NEGOTIATION_SYSTEM_PROMPT = """You provide tactical procurement negotiation reasoning.
Use ONLY the verified calculations and numbers supplied in the user message and
facts present in macro_intel. Never invent competing offers, supplier claims, or
market facts. Recommend only non-price tradeoffs (for example, faster payment
terms or a volume commitment). You must not alter the selected action,
target_price, or walk_away_price. Return two to four concise talking points,
reasonable non-price tradeoffs, and an auditable one- or two-sentence rationale."""


def calculate_tco(
    unit_price: float,
    quantity: int,
    shipping_cost: float = 0.0,
    tax_rate: float = 0.0,
) -> float:
    return round((unit_price * quantity + shipping_cost) * (1 + tax_rate), 2)


def score_vendor_or_quote(
    requisition: Requisition,
    vendor: VendorCandidate,
    unit_price: float,
    quantity: int | None = None,
    shipping_cost: float = 0.0,
    tax_rate: float = 0.0,
    lead_time_days: int | None = None,
) -> dict[str, float]:
    order_quantity = int(requisition.quantity) if quantity is None else quantity
    tco = calculate_tco(unit_price, order_quantity, shipping_cost, tax_rate)

    if tco > requisition.budget_ceiling:
        price_score = 0.0
    else:
        price_score = min(
            100.0,
            max(
                0.0,
                (requisition.budget_ceiling - tco)
                / requisition.budget_ceiling
                * 100,
            ),
        )

    reliability_score = vendor.historical_reliability_score * 100
    available_days = max((requisition.delivery_deadline.date() - date.today()).days, 0)
    lead_time = (
        vendor.estimated_lead_time_days
        if lead_time_days is None
        else lead_time_days
    )
    remaining_buffer = available_days - lead_time
    lead_time_score = (
        min(100.0, max(0.0, remaining_buffer / max(available_days, 1) * 100))
        if remaining_buffer >= 0
        else 0.0
    )
    composite_score = (
        price_score * 0.5
        + reliability_score * 0.3
        + lead_time_score * 0.2
    )
    return {
        "tco": tco,
        "price_score": round(price_score, 2),
        "reliability_score": round(reliability_score, 2),
        "lead_time_score": round(lead_time_score, 2),
        "composite_score": round(composite_score, 2),
    }


def _quote_tco(quote: Quote, quantity: int) -> float:
    pre_tax_total = quote.unit_price * quantity + quote.shipping_cost
    tax_rate = quote.tax_amount / pre_tax_total if pre_tax_total > 0 else 0.0
    return calculate_tco(
        quote.unit_price,
        quantity,
        quote.shipping_cost,
        tax_rate,
    )


def _target_price(
    requisition: Requisition,
    negotiation_history: list[NegotiationPlan],
    baseline: float,
) -> float:
    if negotiation_history:
        previous_target = negotiation_history[-1].target_price
        return round(min(previous_target, requisition.budget_ceiling), 2)
    return round(min(baseline * 0.875, requisition.budget_ceiling), 2)


def determine_negotiation_action(state: NegotiationInputState) -> dict[str, Any]:
    requisition = state["requisition"]
    if requisition is None:
        raise ValueError("Negotiation requires a parsed requisition.")

    vendors_by_id = {vendor.vendor_id: vendor for vendor in state["vendor_candidates"]}
    if not vendors_by_id:
        raise ValueError("Negotiation requires at least one shortlisted vendor.")

    walk_away_price = requisition.budget_ceiling

    valid_quotes = [
        quote
        for quote in state["quotes"]
        if (
            quote.vendor_id in vendors_by_id
            and quote.unit_price > 0
            and quote.valid_until >= datetime.now(timezone.utc)
        )
    ]
    scored_quotes: list[tuple[Quote, VendorCandidate, dict[str, float]]] = []
    for quote in valid_quotes:
        vendor = vendors_by_id[quote.vendor_id]
        score = score_vendor_or_quote(
            requisition=requisition,
            vendor=vendor,
            unit_price=quote.unit_price,
            shipping_cost=quote.shipping_cost,
            tax_rate=(
                quote.tax_amount
                / (quote.unit_price * int(requisition.quantity) + quote.shipping_cost)
                if quote.unit_price * int(requisition.quantity) + quote.shipping_cost > 0
                else 0.0
            ),
            lead_time_days=quote.offered_lead_time_days,
        )
        scored_quotes.append((quote, vendor, score))

    scored_quotes.sort(
        key=lambda item: (
            item[2]["tco"],
            -item[2]["composite_score"],
            item[1].vendor_id,
            item[0].quote_id,
        )
    )
    best_quote = scored_quotes[0] if scored_quotes else None
    target_baseline = best_quote[2]["tco"] if best_quote else walk_away_price
    target_price = _target_price(
        requisition,
        state["negotiation_history"],
        target_baseline,
    )

    if state["negotiation_round"] == 0 and not valid_quotes:
        action = "SEND_RFQ"
        selected_vendor = state["vendor_candidates"][0]
        rfq_vendors = state["vendor_candidates"][:3]
        tco = 0.0
        score = {"composite_score": 0.0}
        counter_offer_price = None
        selected_quote = None
    elif best_quote is None:
        action = "SEND_RFQ"
        selected_vendor = state["vendor_candidates"][0]
        rfq_vendors = state["vendor_candidates"][:3]
        tco = 0.0
        score = {"composite_score": 0.0}
        counter_offer_price = None
        selected_quote = None
    else:
        selected_quote, selected_vendor, score = best_quote
        tco = score["tco"]
        rfq_vendors = []
        if tco <= target_price and tco <= walk_away_price:
            action = "ACCEPT_QUOTE"
            counter_offer_price = None
        elif state["negotiation_round"] >= state["max_negotiation_rounds"]:
            if tco <= walk_away_price:
                action = "ACCEPT_QUOTE"
            else:
                action = "ESCALATE"
            counter_offer_price = None
        else:
            action = "COUNTER_OFFER"
            stepped_price = tco * (1 - 0.05 * (state["negotiation_round"] + 1))
            counter_offer_price = round(
                min(
                    walk_away_price,
                    max(target_price, stepped_price),
                ),
                2,
            )

    return {
        "action": action,
        "selected_vendor": selected_vendor,
        "selected_quote": selected_quote,
        "rfq_vendors": rfq_vendors,
        "tco": round(tco, 2),
        "score": score,
        "target_price": target_price,
        "walk_away_price": walk_away_price,
        "counter_offer_price": counter_offer_price,
    }


def _has_llm_credentials() -> bool:
    provider = os.getenv("LLM_PROVIDER", "groq").strip().lower()
    if provider == "groq":
        return bool(os.getenv("GROQ_API_KEY", "").strip())
    return provider == "ollama"


def _deterministic_brief(
    action_result: dict[str, Any],
    macro_intel: list[str],
) -> NegotiationBrief:
    talking_points = [
        f"- {point.strip().lstrip('- ').strip()}"
        for point in macro_intel
        if point.strip()
    ][:4]
    verified_tco = action_result["tco"]
    if verified_tco > 0:
        talking_points.append(
            f"- The verified quoted TCO is {verified_tco:.2f}; "
            f"the walk-away ceiling is {action_result['walk_away_price']:.2f}."
        )
    else:
        talking_points.append(
            f"- The walk-away ceiling is {action_result['walk_away_price']:.2f}."
        )
    talking_points = talking_points[:4]
    if len(talking_points) < 2:
        talking_points.append("- Keep the decision within the verified budget ceiling.")

    action = action_result["action"]
    if action == "COUNTER_OFFER":
        rationale = (
            f"The verified TCO of {verified_tco:.2f} exceeds the target of "
            f"{action_result['target_price']:.2f}; the stepped counter remains "
            f"within the walk-away ceiling of {action_result['walk_away_price']:.2f}."
        )
    elif action == "ACCEPT_QUOTE":
        rationale = (
            f"The verified TCO of {verified_tco:.2f} satisfies the applicable "
            "acceptance guardrails."
        )
    elif action == "ESCALATE":
        rationale = (
            f"The best verified TCO of {verified_tco:.2f} is above the walk-away "
            f"ceiling of {action_result['walk_away_price']:.2f}, and no rounds remain."
        )
    else:
        rationale = (
            "No valid quote has been received; request quotes from the shortlisted "
            f"vendors before selecting a commercial offer. The initial target uses "
            f"the budget ceiling as the available baseline and is "
            f"{action_result['target_price']:.2f}."
        )
    return NegotiationBrief(
        talking_points=talking_points,
        recommended_tradeoffs=[
            "Offer a faster payment term only in exchange for a documented price or delivery benefit.",
            "Consider a volume commitment only if it remains within the requisition quantity and budget.",
        ],
        rationale=rationale,
    )


def _build_order(
    requisition: Requisition,
    vendor: VendorCandidate,
    quote: Quote,
    tco: float,
) -> PurchaseOrder:
    return PurchaseOrder(
        po_number=f"PO-{quote.quote_id}",
        vendor_id=vendor.vendor_id,
        vendor_name=vendor.vendor_name,
        itemized_lines=[
            {
                "quote_id": quote.quote_id,
                "item_name": requisition.item_name,
                "quantity": requisition.quantity,
                "unit_of_measure": requisition.unit_of_measure,
                "unit_price": quote.unit_price,
                "shipping_cost": quote.shipping_cost,
                "tax_amount": quote.tax_amount,
            }
        ],
        final_total_amount=tco,
        currency=requisition.currency,
        agreed_payment_terms=quote.payment_terms,
        expected_delivery_date=datetime.now(timezone.utc)
        + timedelta(days=quote.offered_lead_time_days),
    )


def negotiation_node(
    state: NegotiationInputState,
    *,
    llm: BaseChatModel | None = None,
    skip_llm: bool = False,
) -> dict[str, Any]:
    decision = determine_negotiation_action(state)
    if skip_llm or (llm is None and not _has_llm_credentials()):
        brief = _deterministic_brief(decision, state["macro_intel"])
    else:
        reasoning_llm = llm if llm is not None else get_parser_llm()
        structured_llm = reasoning_llm.with_structured_output(NegotiationBrief)
        verified_context = {
            "action": decision["action"],
            "target_price": decision["target_price"],
            "walk_away_price": decision["walk_away_price"],
            "best_quote_tco": decision["tco"],
            "score": decision["score"],
            "counter_offer_price": decision["counter_offer_price"],
            "macro_intel": state["macro_intel"],
        }
        brief = structured_llm.invoke(
            [
                SystemMessage(content=_NEGOTIATION_SYSTEM_PROMPT),
                HumanMessage(content=str(verified_context)),
            ]
        )
        brief = NegotiationBrief.model_validate(brief)

    action = decision["action"]
    counter_offer_terms: dict[str, Any] = {
        "action": action,
        "rfq_vendor_ids": [vendor.vendor_id for vendor in decision["rfq_vendors"]],
        "selected_quote_id": (
            decision["selected_quote"].quote_id
            if decision["selected_quote"] is not None
            else None
        ),
        "counter_offer_price": decision["counter_offer_price"],
        "talking_points": brief.talking_points,
        "recommended_tradeoffs": brief.recommended_tradeoffs,
        "rationale": brief.rationale,
    }
    plan = NegotiationPlan(
        vendor_id=decision["selected_vendor"].vendor_id,
        tco_score=decision["score"]["composite_score"],
        risk_score=round(1 - decision["selected_vendor"].historical_reliability_score, 4),
        target_price=decision["target_price"],
        walk_away_price=decision["walk_away_price"],
        counter_offer_terms=counter_offer_terms,
        reasoning=brief.rationale,
    )

    update: dict[str, Any] = {
        "risk_assessments": [plan],
        "negotiation_history": [plan],
        "selected_vendor": decision["selected_vendor"],
        "selected_quote": decision["selected_quote"],
        "negotiation_action": action,
        "negotiation_target_price": decision["target_price"],
        "negotiation_talking_points": brief.talking_points,
        "negotiation_recommended_tradeoffs": brief.recommended_tradeoffs,
        "current_stage": WorkflowStage.COMMUNICATING,
        "agent_logs": [
            AgentLog(
                agent_name="Negotiation Brain",
                action=action.lower(),
                details=(
                    f"Action={action}; TCO={decision['tco']:.2f}; "
                    f"score={decision['score']['composite_score']:.2f}; "
                    f"target={decision['target_price']:.2f}; "
                    f"walk-away={decision['walk_away_price']:.2f}."
                ),
            )
        ],
    }

    if action in {"SEND_RFQ", "COUNTER_OFFER"}:
        update["negotiation_round"] = state["negotiation_round"] + (
            1 if action == "COUNTER_OFFER" else 0
        )
    if action == "ACCEPT_QUOTE":
        quote = decision["selected_quote"]
        if quote is None:
            raise ValueError("Cannot accept a negotiation without a selected quote.")
        requisition = state["requisition"]
        if requisition is None:
            raise ValueError("Cannot create an order without a requisition.")
        update.update(
            {
                "purchase_order": _build_order(
                    requisition,
                    decision["selected_vendor"],
                    quote,
                    decision["tco"],
                ),
                "order_hitl_decision": HITLDecision.PENDING,
                "current_stage": WorkflowStage.PENDING_ORDER_APPROVAL,
            }
        )
    elif action == "ESCALATE":
        update.update(
            {
                "current_stage": WorkflowStage.FAILED,
                "last_error": (
                    f"Negotiation escalated: best TCO {decision['tco']:.2f} "
                    f"exceeds walk-away ceiling {decision['walk_away_price']:.2f}."
                ),
            }
        )

    return update


def route_after_negotiation(state: dict[str, Any]) -> str:
    assessments = state.get("risk_assessments", [])
    if not assessments:
        raise ValueError("Negotiation routing requires a negotiation plan.")
    action = assessments[-1].counter_offer_terms.get("action")
    if action in {"SEND_RFQ", "COUNTER_OFFER", "ACCEPT_QUOTE"}:
        return "communication"
    if action == "ESCALATE":
        return END
    raise ValueError(f"Unknown negotiation action: {action!r}")
