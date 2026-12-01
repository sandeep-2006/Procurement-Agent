import os
import re
from datetime import datetime, timedelta, timezone
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from backend.app.agents.parser import get_parser_llm
from backend.app.state import (
    AgentLog,
    CommunicationInputState,
    DraftMessage,
    HITLDecision,
    MessageType,
    PurchaseOrder,
    Quote,
    Requisition,
    VendorCandidate,
    WorkflowStage,
)
from backend.app.tools.email_client import fetch_vendor_replies


class EmailDraft(BaseModel):
    to_email: str = Field(min_length=3)
    subject: str = Field(min_length=1)
    body: str = Field(min_length=1)


class ExtractedQuote(BaseModel):
    unit_price: float | None = None
    shipping_cost: float = 0.0
    lead_time_days: int | None = None
    payment_terms: str | None = None
    notes: str | None = None


_EMAIL_SYSTEM_PROMPT = """Draft concise, professional supplier emails using only
the supplied requisition, selected vendor, quote, negotiation action, and approved
public negotiation terms. NEVER mention or hint at the budget ceiling, the
walk-away price, or any internal budget limit. For SEND_RFQ include item
specifications, quantity, requested delivery deadline, delivery location, and
compliance requirements. For COUNTER_OFFER use the exact supplied target price,
talking points, and recommended tradeoffs. For ACCEPT_QUOTE confirm the quoted
unit price, total TCO, and delivery/payment terms. Incorporate human feedback
without disclosing internal-only figures."""

_QUOTE_SYSTEM_PROMPT = """Extract only the commercial values explicitly stated in
the supplier's email. Do not infer missing unit prices, shipping charges, lead
times, or payment terms. Leave missing optional values null and use zero for
shipping_cost only when the email does not state a shipping charge."""


def _has_llm_credentials() -> bool:
    provider = os.getenv("LLM_PROVIDER", "groq").strip().lower()
    if provider == "groq":
        return bool(os.getenv("GROQ_API_KEY", "").strip())
    return provider == "ollama"


def _format_quantity(quantity: float) -> str:
    if quantity.is_integer():
        return str(int(quantity))
    return str(quantity)


def _format_money(amount: float) -> str:
    return f"{amount:.2f}"


def _action_for_state(state: CommunicationInputState) -> str:
    action = state.get("negotiation_action")
    if action in {"SEND_RFQ", "COUNTER_OFFER", "ACCEPT_QUOTE"}:
        return action
    return "SEND_RFQ"


def _communication_context(
    state: CommunicationInputState,
    action: str,
) -> dict[str, Any]:
    requisition = state.get("requisition")
    vendor = state.get("selected_vendor")
    if requisition is None:
        raise ValueError("Communication requires a parsed requisition.")
    if vendor is None:
        raise ValueError("Communication requires a selected vendor.")

    quote = state.get("selected_quote")
    purchase_order = state.get("purchase_order")
    if action == "ACCEPT_QUOTE" and quote is None:
        raise ValueError("Quote acceptance requires a selected quote.")

    public_terms = {
        "action": action,
        "item_name": requisition.item_name,
        "technical_specs": requisition.technical_specs,
        "quantity": requisition.quantity,
        "unit_of_measure": requisition.unit_of_measure,
        "delivery_deadline": requisition.delivery_deadline.isoformat(),
        "delivery_location": requisition.delivery_location,
        "compliance_or_quality_reqs": requisition.compliance_or_quality_reqs,
        "vendor_name": vendor.vendor_name,
        "vendor_email": vendor.contact_email,
        "negotiation_target_price": state.get("negotiation_target_price"),
        "talking_points": state.get("negotiation_talking_points", []),
        "recommended_tradeoffs": state.get(
            "negotiation_recommended_tradeoffs", []
        ),
        "human_feedback": state.get("human_feedback", []),
    }
    if quote is not None:
        public_terms.update(
            {
                "quoted_unit_price": quote.unit_price,
                "quoted_total_tco": purchase_order.final_total_amount
                if purchase_order is not None
                else quote.total_cost,
                "offered_lead_time_days": quote.offered_lead_time_days,
                "payment_terms": quote.payment_terms,
            }
        )
    return public_terms


def _fallback_email_draft(
    state: CommunicationInputState,
    action: str,
) -> EmailDraft:
    requisition = state["requisition"]
    vendor = state["selected_vendor"]
    if requisition is None or vendor is None:
        raise ValueError("Email drafting requires a requisition and selected vendor.")

    quantity = _format_quantity(requisition.quantity)
    if action == "SEND_RFQ":
        subject = f"Request for quotation: {requisition.item_name}"
        body = (
            f"We request a quotation for {quantity} {requisition.unit_of_measure} "
            f"of {requisition.item_name}. Specifications: {requisition.technical_specs}. "
            f"Please deliver by {requisition.delivery_deadline.date().isoformat()} "
            f"to {requisition.delivery_location}. Required compliance or quality: "
            f"{', '.join(requisition.compliance_or_quality_reqs) or 'as specified'}."
        )
    elif action == "COUNTER_OFFER":
        target_price = state.get("negotiation_target_price")
        if target_price is None:
            raise ValueError("A counter-offer requires a target price.")
        subject = f"Revised offer: {requisition.item_name}"
        talking_points = state.get("negotiation_talking_points", [])
        tradeoffs = state.get("negotiation_recommended_tradeoffs", [])
        body = (
            f"For {quantity} {requisition.unit_of_measure} of {requisition.item_name}, "
            f"we propose a total price of {_format_money(target_price)} "
            f"{requisition.currency}. "
            f"Points for consideration: {'; '.join(talking_points)}. "
            f"Possible terms: {'; '.join(tradeoffs)}."
        )
    else:
        quote = state.get("selected_quote")
        purchase_order = state.get("purchase_order")
        if quote is None:
            raise ValueError("Quote acceptance requires a selected quote.")
        total_tco = (
            purchase_order.final_total_amount
            if purchase_order is not None
            else quote.total_cost
        )
        po_number = (
            purchase_order.po_number
            if purchase_order is not None
            else f"PO-{quote.quote_id}"
        )
        subject = f"Quote acceptance and purchase order {po_number}"
        body = (
            f"We accept your quotation for {quantity} {requisition.unit_of_measure} "
            f"of {requisition.item_name} at a unit price of "
            f"{_format_money(quote.unit_price)} {requisition.currency}. "
            f"The verified total TCO is "
            f"{_format_money(total_tco)} {requisition.currency}. "
            f"Delivery is expected within {quote.offered_lead_time_days} days, "
            f"with payment terms of {quote.payment_terms}. "
            f"Please confirm purchase order {po_number}."
        )

    feedback = state.get("human_feedback", [])
    if feedback:
        body += f"\n\nRequested revision: {feedback[-1]}"
    return EmailDraft(to_email=vendor.contact_email, subject=subject, body=body)


def _target_number_pattern(amount: float) -> str:
    forms = {
        f"{amount:.2f}",
        f"{amount:,.2f}",
        f"{amount:g}",
        f"{amount:,.0f}" if amount.is_integer() else "",
    }
    alternatives = sorted(
        {re.escape(form.replace(",", "")) for form in forms if form},
        key=len,
        reverse=True,
    )
    return rf"(?<![\d.])(?:\$|usd\s*)?(?:{'|'.join(alternatives)})(?![\d.])"


def _contains_amount(body: str, amount: float) -> bool:
    normalized_body = body.replace(",", "")
    return re.search(
        _target_number_pattern(amount),
        normalized_body,
        flags=re.IGNORECASE,
    ) is not None


def validate_email_draft(
    draft: EmailDraft,
    state: CommunicationInputState,
    action: str | None = None,
) -> None:
    requisition = state.get("requisition")
    vendor = state.get("selected_vendor")
    if requisition is None or vendor is None:
        raise ValueError("Email validation requires a requisition and selected vendor.")
    if draft.to_email.strip().casefold() != vendor.contact_email.strip().casefold():
        raise ValueError("Email recipient does not match the selected vendor.")

    if re.search(r"\bbudget\s+ceiling\b|\bwalk[\s-]*away\s+price\b", draft.body, re.I):
        raise ValueError("Email draft leaks an internal budget or walk-away phrase.")
    if _contains_amount(draft.body, requisition.budget_ceiling):
        raise ValueError("Email draft leaks the requisition budget ceiling.")
    if not _format_quantity(requisition.quantity) in draft.body:
        raise ValueError("Email draft must state the exact requisition quantity.")

    selected_action = action or _action_for_state(state)
    if selected_action == "COUNTER_OFFER":
        target_price = state.get("negotiation_target_price")
        if target_price is None or not _contains_amount(draft.body, target_price):
            raise ValueError("Counter-offer email must include the exact target price.")


def draft_email_with_llm(
    state: CommunicationInputState,
    action: str | None = None,
    *,
    llm: BaseChatModel | None = None,
) -> EmailDraft:
    selected_action = action or _action_for_state(state)
    context = _communication_context(state, selected_action)

    if llm is None and not _has_llm_credentials():
        draft = _fallback_email_draft(state, selected_action)
    else:
        drafting_llm = llm if llm is not None else get_parser_llm()
        structured_llm = drafting_llm.with_structured_output(EmailDraft)
        draft = structured_llm.invoke(
            [
                SystemMessage(content=_EMAIL_SYSTEM_PROMPT),
                HumanMessage(content=str(context)),
            ]
        )
        draft = EmailDraft.model_validate(draft)

    validate_email_draft(draft, state, selected_action)
    return draft


def _fallback_extract_quote(raw_email_text: str) -> ExtractedQuote:
    unit_price_match = re.search(
        r"(?:unit\s+price|price\s+per\s+(?:unit|item)|each)\s*(?:is|:|of)?\s*"
        r"(?:USD\s*)?\$?\s*([\d,]+(?:\.\d{1,2})?)|"
        r"\$\s*([\d,]+(?:\.\d{1,2})?)\s*(?:per\s+(?:unit|item|piece))",
        raw_email_text,
        flags=re.IGNORECASE,
    )
    unit_price = None
    if unit_price_match:
        unit_price = float(
            (unit_price_match.group(1) or unit_price_match.group(2)).replace(",", "")
        )

    shipping_match = re.search(
        r"(?:shipping|freight|delivery)\s*(?:cost|charge|fee)?\s*(?:is|:)?\s*"
        r"(?:USD\s*)?\$?\s*([\d,]+(?:\.\d{1,2})?)",
        raw_email_text,
        flags=re.IGNORECASE,
    )
    lead_time_match = re.search(
        r"(?:lead\s*time|delivery|ship(?:ping)?)\s*(?:is|:)?\s*(\d+)\s*days?",
        raw_email_text,
        flags=re.IGNORECASE,
    )
    payment_match = re.search(
        r"\b(Net\s+\d+|prepaid|payment\s+in\s+\d+\s+days)\b",
        raw_email_text,
        flags=re.IGNORECASE,
    )
    return ExtractedQuote(
        unit_price=unit_price,
        shipping_cost=(
            float(shipping_match.group(1).replace(",", ""))
            if shipping_match
            else 0.0
        ),
        lead_time_days=int(lead_time_match.group(1)) if lead_time_match else None,
        payment_terms=payment_match.group(1) if payment_match else None,
        notes=None,
    )


def parse_vendor_reply_to_quote(
    raw_email_text: str,
    vendor_id: str,
    round_number: int,
    quantity: float,
    *,
    llm: BaseChatModel | None = None,
    extracted_quote: ExtractedQuote | dict[str, Any] | None = None,
) -> Quote:
    if extracted_quote is not None:
        extracted = ExtractedQuote.model_validate(extracted_quote)
    elif llm is None and not _has_llm_credentials():
        extracted = _fallback_extract_quote(raw_email_text)
    else:
        parsing_llm = llm if llm is not None else get_parser_llm()
        structured_llm = parsing_llm.with_structured_output(ExtractedQuote)
        extracted = ExtractedQuote.model_validate(
            structured_llm.invoke(
                [
                    SystemMessage(content=_QUOTE_SYSTEM_PROMPT),
                    HumanMessage(content=raw_email_text),
                ]
            )
        )

    if extracted.unit_price is None or extracted.unit_price <= 0:
        raise ValueError("Vendor reply must include a unit price greater than zero.")
    if extracted.lead_time_days is None or extracted.lead_time_days <= 0:
        raise ValueError("Vendor reply must include a lead time greater than zero.")
    if extracted.shipping_cost < 0:
        raise ValueError("Shipping cost cannot be negative.")

    tco = round(extracted.unit_price * quantity + extracted.shipping_cost, 2)
    quote_id = f"quote-{vendor_id}-{round_number}"
    return Quote(
        quote_id=quote_id,
        vendor_id=vendor_id,
        round_number=max(round_number, 1),
        unit_price=extracted.unit_price,
        shipping_cost=extracted.shipping_cost,
        tax_amount=0.0,
        total_cost=tco,
        payment_terms=extracted.payment_terms or "Not specified",
        offered_lead_time_days=extracted.lead_time_days,
        valid_until=datetime.now(timezone.utc) + timedelta(days=7),
    )


def communication_node(
    state: CommunicationInputState,
    *,
    llm: BaseChatModel | None = None,
) -> dict[str, Any]:
    vendor = state.get("selected_vendor")
    requisition = state.get("requisition")
    if requisition is None or vendor is None:
        raise ValueError("Communication requires a requisition and selected vendor.")

    raw_reply = state.get("raw_vendor_reply")
    if raw_reply:
        quote = parse_vendor_reply_to_quote(
            raw_reply,
            vendor.vendor_id,
            state.get("negotiation_round", 0) + 1,
            requisition.quantity,
            llm=llm,
        )
        return {
            "quotes": [quote],
            "raw_vendor_reply": None,
            "current_stage": WorkflowStage.NEGOTIATING,
            "agent_logs": [
                AgentLog(
                    agent_name="Communication",
                    action="parse_vendor_reply",
                    details=(
                        f"Parsed quote {quote.quote_id}; TCO={quote.total_cost:.2f} "
                        f"{requisition.currency}."
                    ),
                )
            ],
        }

    decision = state["email_hitl_decision"]
    if decision == HITLDecision.APPROVED:
        replies = fetch_vendor_replies(
            vendor.contact_email,
            subject_keyword=requisition.item_name,
            unseen_only=True,
            limit=5,
        )
        reply = next(
            (
                item
                for item in replies
                if item.get("body") and not item.get("error")
            ),
            None,
        )
        if reply is not None:
            quote = parse_vendor_reply_to_quote(
                str(reply["body"]),
                vendor.vendor_id,
                state.get("negotiation_round", 0) + 1,
                requisition.quantity,
                llm=llm,
            )
            return {
                "quotes": [quote],
                "raw_vendor_reply": None,
                "current_stage": WorkflowStage.NEGOTIATING,
                "agent_logs": [
                    AgentLog(
                        agent_name="Communication",
                        action="parse_vendor_reply",
                        details=(
                            f"Parsed inbox quote {quote.quote_id}; "
                            f"TCO={quote.total_cost:.2f} {requisition.currency}."
                        ),
                    )
                ],
            }

        errors = [item["error"] for item in replies if item.get("error")]
        return {
            "current_stage": WorkflowStage.COMMUNICATING,
            "agent_logs": [
                AgentLog(
                    agent_name="Communication",
                    action="check_vendor_replies",
                    details=(
                        f"Could not check the vendor inbox: {errors[0]}"
                        if errors
                        else "No vendor reply is available yet."
                    ),
                )
            ],
        }

    action = _action_for_state(state)
    draft = draft_email_with_llm(state, action, llm=llm)
    message_type = {
        "SEND_RFQ": MessageType.RFQ,
        "COUNTER_OFFER": MessageType.COUNTER_OFFER,
        "ACCEPT_QUOTE": MessageType.AWARD,
    }[action]
    draft_message = DraftMessage(
        message_id=f"message-{len(state.get('message_thread', [])) + 1:03d}",
        vendor_id=vendor.vendor_id,
        recipient_email=draft.to_email,
        message_type=message_type,
        subject=draft.subject,
        body=draft.body,
    )

    update: dict[str, Any] = {
        "draft_email": draft_message,
        "email_hitl_decision": HITLDecision.PENDING,
        "current_stage": (
            WorkflowStage.PENDING_ORDER_APPROVAL
            if action == "ACCEPT_QUOTE"
            else WorkflowStage.PENDING_EMAIL_APPROVAL
        ),
        "agent_logs": [
            AgentLog(
                agent_name="Communication",
                action="draft_vendor_email",
                details=f"Drafted {action} for {vendor.vendor_name}.",
            )
        ],
    }
    if action == "ACCEPT_QUOTE" and state.get("purchase_order") is None:
        quote = state.get("selected_quote")
        if quote is None:
            raise ValueError("Quote acceptance requires a selected quote.")
        update["purchase_order"] = PurchaseOrder(
            po_number=f"PO-{quote.quote_id}",
            vendor_id=vendor.vendor_id,
            vendor_name=vendor.vendor_name,
            itemized_lines=[
                {
                    "item_name": requisition.item_name,
                    "quantity": requisition.quantity,
                    "unit_of_measure": requisition.unit_of_measure,
                    "unit_price": quote.unit_price,
                    "shipping_cost": quote.shipping_cost,
                }
            ],
            final_total_amount=quote.total_cost,
            currency=requisition.currency,
            agreed_payment_terms=quote.payment_terms,
            expected_delivery_date=datetime.now(timezone.utc)
            + timedelta(days=quote.offered_lead_time_days),
        )
    return update
