import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from backend.app.agents.discovery import discovery_node
from backend.app.agents.communication import communication_node
from backend.app.agents.negotiation import negotiation_node, route_after_negotiation
from backend.app.agents.parser import parser_node
from backend.app.state import (
    AgentLog,
    CommunicationInputState,
    DiscoveryInputState,
    HITLDecision,
    NegotiationInputState,
    ParserInputState,
    ProcurementState,
    PurchaseOrder,
    Quote,
    WorkflowStage,
)
from backend.app.tools.email_client import send_email_message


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

def send_email_node(state: ProcurementState) -> dict[str, Any]:
    decision = state["email_hitl_decision"]
    if decision == HITLDecision.APPROVED:
        draft = state["draft_email"]
        if draft is None:
            raise ValueError("Cannot send an email without an approved draft.")

        dispatch = send_email_message(
            to_email=draft.recipient_email,
            subject=draft.subject,
            body=draft.body,
        )
        sent = dispatch.get("status") in {"sent", "mock_sent"}
        return {
            "message_thread": [draft] if sent else [],
            "current_stage": WorkflowStage.COMMUNICATING,
            "agent_logs": [
                _agent_log(
                    "Communication",
                    "send_vendor_email" if sent else "send_vendor_email_failed",
                    (
                        f"Email dispatch status: {dispatch['status']} to "
                        f"{draft.recipient_email}."
                        if sent
                        else f"Email dispatch failed: {dispatch.get('error', 'unknown error')}."
                    ),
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
    if state["current_stage"] == WorkflowStage.NEGOTIATING:
        return "negotiation"
    if (
        state["email_hitl_decision"] == HITLDecision.APPROVED
        and state.get("purchase_order") is not None
    ):
        return "place_order"
    if state["email_hitl_decision"] == HITLDecision.APPROVED:
        return END
    return "send_email"


def route_after_send_email(state: ProcurementState) -> str:
    if (
        state.get("agent_logs")
        and state["agent_logs"][-1].action == "send_vendor_email_failed"
    ):
        return END
    if (
        state["email_hitl_decision"] == HITLDecision.APPROVED
        and state.get("purchase_order") is not None
    ):
        return "place_order"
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
    builder.add_node("communication", communication_node, input_schema=CommunicationInputState)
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
    builder.add_conditional_edges(
        "negotiation",
        route_after_negotiation,
        {
            "communication": "communication",
            "place_order": "place_order",
            END: END,
        },
    )
    builder.add_conditional_edges(
        "communication",
        route_after_communication,
        {
            "send_email": "send_email",
            "place_order": "place_order",
            "negotiation": "negotiation",
            END: END,
        },
    )
    builder.add_conditional_edges(
        "send_email",
        route_after_send_email,
        {
            "communication": "communication",
            "place_order": "place_order",
            END: END,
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
