import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from backend.app.agents.discovery import discovery_node
from backend.app.agents.parser import parser_node
from backend.app.state import (
    AgentLog,
    CommunicationInputState,
    DiscoveryInputState,
    DraftMessage,
    HITLDecision,
    MessageType,
    NegotiationInputState,
    NegotiationPlan,
    ParserInputState,
    ProcurementState,
    PurchaseOrder,
    Quote,
    WorkflowStage,
)


def _agent_log(agent_name: str, action: str, details: str) -> AgentLog:
    return AgentLog(agent_name=agent_name, action=action, details=details)


def request_missing_fields_node(state: ProcurementState) -> dict[str, Any]:
    feedback = interrupt(
        {
            "type": "missing_requisition_fields",
            "missing_fields": state["missing_fields"],
            "prompt": "Please provide the missing or corrected requisition details.",
        }
    )
    if not isinstance(feedback, str) or not feedback.strip():
        raise ValueError("Requisition clarification must be a non-empty text response.")

    return {
        "human_feedback": [feedback.strip()],
        "current_stage": WorkflowStage.PARSING,
        "agent_logs": [
            _agent_log(
                "Supervisor",
                "collect_requisition_clarification",
                "Received human clarification for missing requisition fields.",
            )
        ],
    }

def negotiation_node(state: NegotiationInputState) -> dict[str, Any]:
    if not state["vendor_candidates"]:
        raise ValueError("Negotiation requires at least one vendor candidate.")

    top_vendor = max(
        state["vendor_candidates"],
        key=lambda vendor: vendor.historical_reliability_score,
    )
    plan = NegotiationPlan(
        vendor_id=top_vendor.vendor_id,
        tco_score=0.96,
        risk_score=0.08,
        target_price=11000.0,
        walk_away_price=11800.0,
        counter_offer_terms={
            "target_total": 11000.0,
            "payment_terms": "Net 30",
            "delivery_days_max": 14,
        },
        reasoning="Prefer the most reliable qualified vendor and target a total below budget.",
    )
    return {
        "risk_assessments": [plan],
        "negotiation_history": [plan],
        "selected_vendor": top_vendor,
        "negotiation_round": state["negotiation_round"] + 1,
        "email_hitl_decision": HITLDecision.PENDING,
        "current_stage": WorkflowStage.COMMUNICATING,
        "agent_logs": [
            _agent_log(
                "Negotiation Brain",
                "prepare_negotiation",
                f"Prepared round {state['negotiation_round'] + 1} terms for {top_vendor.vendor_name}.",
            )
        ],
    }


def communication_node(state: CommunicationInputState) -> dict[str, Any]:
    if state["email_hitl_decision"] != HITLDecision.APPROVED:
        vendor = state["selected_vendor"]
        if vendor is None:
            raise ValueError("Drafting a vendor email requires a selected vendor.")

        message_type = (
            MessageType.COUNTER_OFFER
            if state["message_thread"]
            else MessageType.RFQ
        )
        feedback = state["human_feedback"]
        feedback_text = f" Please address this feedback: {feedback[-1]}" if feedback else ""
        message = DraftMessage(
            message_id=f"message-{len(state['message_thread']) + 1:03d}",
            vendor_id=vendor.vendor_id,
            recipient_email=vendor.contact_email,
            message_type=message_type,
            subject=(
                "Counter-offer for industrial sensors"
                if message_type == MessageType.COUNTER_OFFER
                else "Request for quote: industrial sensors"
            ),
            body=(
                "Please consider our target total of $11,000 with Net 30 terms."
                if message_type == MessageType.COUNTER_OFFER
                else "Please provide your best quote for 50 industrial sensors."
            )
            + feedback_text,
        )
        return {
            "draft_email": message,
            "email_hitl_decision": HITLDecision.PENDING,
            "current_stage": WorkflowStage.PENDING_EMAIL_APPROVAL,
            "agent_logs": [
                _agent_log(
                    "Communication",
                    "draft_vendor_email",
                    f"Drafted {message_type.value} for {vendor.vendor_name}.",
                )
            ],
        }

    vendor = state["selected_vendor"]
    if vendor is None:
        raise ValueError("Generating a purchase order requires a selected vendor.")

    requisition = state["requisition"]
    if requisition is None:
        raise ValueError("Generating a purchase order requires a requisition.")

    purchase_order = PurchaseOrder(
        po_number="PO-SMOKE-0001",
        vendor_id=vendor.vendor_id,
        vendor_name=vendor.vendor_name,
        itemized_lines=[
            {
                "item_name": requisition.item_name,
                "quantity": requisition.quantity,
                "unit_of_measure": requisition.unit_of_measure,
                "unit_price": 220.0,
            }
        ],
        final_total_amount=11500.0,
        currency=requisition.currency,
        agreed_payment_terms="Net 30",
        expected_delivery_date=datetime.now(timezone.utc)
        + timedelta(days=vendor.estimated_lead_time_days),
    )
    return {
        "purchase_order": purchase_order,
        "order_hitl_decision": HITLDecision.PENDING,
        "current_stage": WorkflowStage.PENDING_ORDER_APPROVAL,
        "agent_logs": [
            _agent_log(
                "Communication",
                "draft_purchase_order",
                f"Prepared purchase order {purchase_order.po_number}.",
            )
        ],
    }


def send_email_node(state: ProcurementState) -> dict[str, Any]:
    decision = state["email_hitl_decision"]
    if decision == HITLDecision.APPROVED:
        draft = state["draft_email"]
        if draft is None:
            raise ValueError("Cannot send an email without an approved draft.")

        quote = Quote(
            quote_id=f"quote-{len(state['quotes']) + 1:03d}",
            vendor_id=draft.vendor_id,
            round_number=max(state["negotiation_round"], 1),
            unit_price=220.0,
            shipping_cost=300.0,
            tax_amount=200.0,
            total_cost=11500.0,
            payment_terms="Net 30",
            offered_lead_time_days=14,
            valid_until=datetime.now(timezone.utc) + timedelta(days=7),
        )
        print(f"Email sent to {draft.recipient_email}; vendor quote received.")
        return {
            "message_thread": [draft],
            "quotes": [quote],
            "current_stage": WorkflowStage.NEGOTIATING,
            "agent_logs": [
                _agent_log(
                    "Communication",
                    "send_vendor_email",
                    f"Sent approved email and recorded quote {quote.quote_id}.",
                )
            ],
        }

    if decision == HITLDecision.REJECTED:
        return {
            "current_stage": WorkflowStage.COMMUNICATING,
            "agent_logs": [
                _agent_log(
                    "Communication",
                    "email_rejected",
                    "Human rejected the vendor email; no email was sent.",
                )
            ],
        }

    return {
        "current_stage": WorkflowStage.COMMUNICATING,
        "agent_logs": [
            _agent_log(
                "Communication",
                "email_not_sent",
                f"Email was not sent because its decision is {decision.value}.",
            )
        ]
    }


def place_order_node(state: ProcurementState) -> dict[str, Any]:
    decision = state["order_hitl_decision"]
    if decision == HITLDecision.APPROVED:
        purchase_order = state["purchase_order"]
        if purchase_order is None:
            raise ValueError("Cannot place an order without an approved purchase order.")

        print(f"Purchase order {purchase_order.po_number} finalized.")
        return {
            "current_stage": WorkflowStage.COMPLETED,
            "agent_logs": [
                _agent_log(
                    "Supervisor",
                    "place_purchase_order",
                    f"Finalized purchase order {purchase_order.po_number}.",
                )
            ],
        }

    if decision == HITLDecision.REJECTED:
        return {
            "current_stage": WorkflowStage.COMMUNICATING,
            "agent_logs": [
                _agent_log(
                    "Supervisor",
                    "order_rejected",
                    "Human rejected the purchase order; no order was placed.",
                )
            ],
        }

    return {
        "current_stage": WorkflowStage.PENDING_ORDER_APPROVAL,
        "agent_logs": [
            _agent_log(
                "Supervisor",
                "order_not_placed",
                f"Order was not placed because its decision is {decision.value}.",
            )
        ]
    }


def route_after_parser(state: ProcurementState) -> str:
    if state["missing_fields"]:
        return "request_missing_fields"
    return "discovery"


def route_after_communication(state: ProcurementState) -> str:
    if (
        state.get("purchase_order") is not None
        and state["email_hitl_decision"] == HITLDecision.APPROVED
    ):
        return "place_order"
    return "send_email"


def route_after_send_email(state: ProcurementState) -> str:
    if state["email_hitl_decision"] == HITLDecision.REJECTED:
        return "communication"

    quotes = state["quotes"]
    if quotes:
        requisition = state["requisition"]
        if requisition is None:
            raise ValueError("Quote routing requires a parsed requisition.")
        if (
            quotes[-1].total_cost > requisition.budget_ceiling
            and state["negotiation_round"] < state["max_negotiation_rounds"]
        ):
            return "negotiation"
    return "communication"


def route_after_place_order(state: ProcurementState) -> str:
    if state["order_hitl_decision"] == HITLDecision.REJECTED:
        return "communication"
    return END


def build_procurement_graph(
    db_path: str = "procurement_checkpoints.db",
):
    connection = sqlite3.connect(db_path, check_same_thread=False)
    state_types = (
        "AgentLog",
        "DraftMessage",
        "HITLDecision",
        "MessageType",
        "NegotiationPlan",
        "PurchaseOrder",
        "Quote",
        "Requisition",
        "VendorCandidate",
        "WorkflowStage",
    )
    checkpointer = SqliteSaver(
        connection,
        serde=JsonPlusSerializer(
            allowed_msgpack_modules=[
                ("backend.app.state", state_type) for state_type in state_types
            ]
        ),
    )
    checkpointer.setup()

    builder = StateGraph(ProcurementState)
    builder.add_node("parser", parser_node, input_schema=ParserInputState)
    builder.add_node("request_missing_fields", request_missing_fields_node)
    builder.add_node("discovery", discovery_node, input_schema=DiscoveryInputState)
    builder.add_node("negotiation", negotiation_node, input_schema=NegotiationInputState)
    builder.add_node(
        "communication",
        communication_node,
        input_schema=CommunicationInputState,
    )
    builder.add_node("send_email", send_email_node)
    builder.add_node("place_order", place_order_node)

    builder.add_edge(START, "parser")
    builder.add_conditional_edges(
        "parser",
        route_after_parser,
        {
            "request_missing_fields": "request_missing_fields",
            "discovery": "discovery",
        },
    )
    builder.add_edge("request_missing_fields", "parser")
    builder.add_edge("discovery", "negotiation")
    builder.add_edge("negotiation", "communication")
    builder.add_conditional_edges(
        "communication",
        route_after_communication,
        {
            "send_email": "send_email",
            "place_order": "place_order",
        },
    )
    builder.add_conditional_edges(
        "send_email",
        route_after_send_email,
        {
            "communication": "communication",
            "negotiation": "negotiation",
        },
    )
    builder.add_conditional_edges(
        "place_order",
        route_after_place_order,
        {
            "communication": "communication",
            END: END,
        },
    )

    return builder.compile(
        checkpointer=checkpointer,
        interrupt_before=["send_email", "place_order"],
    )
