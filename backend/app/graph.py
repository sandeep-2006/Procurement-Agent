import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Any

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from backend.app.agents.discovery import discovery_node
from backend.app.agents.communication import (
    EmailDraft,
    communication_node,
    validate_email_draft,
)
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


def request_vendor_adjustment_node(state: ProcurementState) -> dict[str, Any]:
    feedback = interrupt(
        {
            "type": "no_eligible_vendors",
            "prompt": (
                "No eligible vendors matched. Provide adjusted item, quantity, "
                "certification, or delivery requirements to retry sourcing."
            ),
        }
    )
    if not isinstance(feedback, str) or not feedback.strip():
        raise ValueError("Vendor search adjustment must be non-empty text.")

    return {
        "human_feedback": [feedback.strip()],
        "current_stage": WorkflowStage.PARSING,
        "agent_logs": [
            _agent_log(
                "Supervisor",
                "collect_vendor_search_adjustment",
                "Received revised sourcing requirements after no vendor matches.",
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
        error = dispatch.get("error", "Email dispatch failed.")
        return {
            "message_thread": [draft] if sent else [],
            "current_stage": (
                WorkflowStage.COMMUNICATING if sent else WorkflowStage.FAILED
            ),
            "last_error": None if sent else str(error),
            "agent_logs": [
                _agent_log(
                    "Communication",
                    "send_vendor_email" if sent else "send_vendor_email_failed",
                    (
                        f"Email dispatch status: {dispatch['status']} to "
                        f"{draft.recipient_email}."
                        if sent
                        else f"Email dispatch failed: {error}"
                    ),
                )
            ],
        }

    if decision == HITLDecision.REJECTED:
        return {
            "current_stage": WorkflowStage.PENDING_EMAIL_REVISION,
            "agent_logs": [
                _agent_log(
                    "Communication",
                    "email_revision_requested",
                    "Human requested changes to the draft; no email was sent.",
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


def request_email_revision_node(state: ProcurementState) -> dict[str, Any]:
    draft = state.get("draft_email")
    if draft is None:
        raise ValueError("Cannot revise an email without a draft.")

    revision = interrupt(
        {
            "type": "email_revision",
            "vendor_name": (
                state["selected_vendor"].vendor_name
                if state.get("selected_vendor") is not None
                else None
            ),
            "draft_email": draft.model_dump(mode="json"),
            "prompt": "Edit the email subject and body, then resubmit it for approval.",
        }
    )
    if not isinstance(revision, dict):
        raise ValueError("Email revision must include a subject and body.")

    subject = revision.get("subject")
    body = revision.get("body")
    if not isinstance(subject, str) or not subject.strip():
        raise ValueError("Revised email subject must be non-empty.")
    if not isinstance(body, str) or not body.strip():
        raise ValueError("Revised email body must be non-empty.")

    revised_email = EmailDraft(
        to_email=draft.recipient_email,
        subject=subject.strip(),
        body=body.strip(),
    )
    validate_email_draft(
        revised_email,
        state,
        state.get("negotiation_action"),
    )
    return {
        "draft_email": draft.model_copy(
            update={
                "subject": revised_email.subject,
                "body": revised_email.body,
            }
        ),
        "email_hitl_decision": HITLDecision.PENDING,
        "current_stage": WorkflowStage.PENDING_EMAIL_APPROVAL,
        "agent_logs": [
            _agent_log(
                "Communication",
                "revise_vendor_email",
                "Updated the supplier email draft for approval.",
            )
        ],
    }


def wait_for_vendor_reply_node(state: ProcurementState) -> dict[str, Any]:
    vendor = state.get("selected_vendor")
    if vendor is None:
        raise ValueError("Cannot wait for a reply without a selected vendor.")

    raw_reply = interrupt(
        {
            "type": "vendor_reply",
            "vendor_name": vendor.vendor_name,
            "prompt": "Paste the supplier's reply to continue negotiation.",
        }
    )
    if not isinstance(raw_reply, str) or not raw_reply.strip():
        raise ValueError("Vendor reply must be non-empty text.")

    return {
        "raw_vendor_reply": raw_reply.strip(),
        "agent_logs": [
            _agent_log(
                "Communication",
                "receive_vendor_reply",
                f"Received a reply from {vendor.vendor_name}.",
            )
        ],
    }


def place_order_node(state: ProcurementState) -> dict[str, Any]:
    decision = state["order_hitl_decision"]
    if decision == HITLDecision.APPROVED:
        draft = state["draft_email"]
        purchase_order = state["purchase_order"]
        if purchase_order is None or draft is None:
            raise ValueError(
                "Cannot send an approved purchase order without its order email."
            )

        dispatch = send_email_message(
            to_email=draft.recipient_email,
            subject=draft.subject,
            body=draft.body,
        )
        sent = dispatch.get("status") in {"sent", "mock_sent"}
        error = dispatch.get("error", "Supplier purchase-order email failed.")
        return {
            "message_thread": [draft] if sent else [],
            "current_stage": (
                WorkflowStage.COMPLETED if sent else WorkflowStage.FAILED
            ),
            "last_error": None if sent else str(error),
            "agent_logs": [
                _agent_log(
                    "Supervisor",
                    "place_purchase_order" if sent else "place_purchase_order_failed",
                    (
                        f"Supplier purchase-order email status: "
                        f"{dispatch.get('status', 'unknown')} for "
                        f"{purchase_order.po_number}."
                        if sent
                        else f"Supplier purchase-order email failed: {error}"
                    ),
                )
            ],
        }

    if decision == HITLDecision.REJECTED:
        return {
            "current_stage": WorkflowStage.CANCELLED,
            "agent_logs": [
                _agent_log(
                    "Supervisor",
                    "order_rejected",
                    "Human rejected the purchase order; the procurement was cancelled.",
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


def route_after_discovery(state: ProcurementState) -> str:
    if state["vendor_candidates"]:
        return "negotiation"
    return "request_vendor_adjustment"


def route_after_communication(state: ProcurementState) -> str:
    if state["current_stage"] == WorkflowStage.NEGOTIATING:
        return "negotiation"
    if state["current_stage"] == WorkflowStage.PENDING_ORDER_APPROVAL:
        return "place_order"
    if state["current_stage"] == WorkflowStage.PENDING_EMAIL_APPROVAL:
        return "send_email"
    return END


def route_after_send_email(state: ProcurementState) -> str:
    if (
        state.get("agent_logs")
        and state["agent_logs"][-1].action == "send_vendor_email_failed"
    ):
        return END
    if state["email_hitl_decision"] == HITLDecision.REJECTED:
        return "request_email_revision"
    if (
        state["email_hitl_decision"] == HITLDecision.APPROVED
        and state.get("purchase_order") is not None
    ):
        return "place_order"
    if state["email_hitl_decision"] == HITLDecision.APPROVED:
        return "wait_for_vendor_reply"
    return END


def route_after_place_order(state: ProcurementState) -> str:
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
    builder.add_node("request_vendor_adjustment", request_vendor_adjustment_node)
    builder.add_node("discovery", discovery_node, input_schema=DiscoveryInputState)
    builder.add_node("negotiation", negotiation_node, input_schema=NegotiationInputState)
    builder.add_node("communication", communication_node, input_schema=CommunicationInputState)
    builder.add_node("send_email", send_email_node)
    builder.add_node("request_email_revision", request_email_revision_node)
    builder.add_node("wait_for_vendor_reply", wait_for_vendor_reply_node)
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
    builder.add_conditional_edges(
        "discovery",
        route_after_discovery,
        {
            "negotiation": "negotiation",
            "request_vendor_adjustment": "request_vendor_adjustment",
        },
    )
    builder.add_edge("request_vendor_adjustment", "parser")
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
            "request_email_revision": "request_email_revision",
            "wait_for_vendor_reply": "wait_for_vendor_reply",
            END: END,
        },
    )
    builder.add_edge("request_email_revision", "send_email")
    builder.add_edge("wait_for_vendor_reply", "communication")
    builder.add_conditional_edges(
        "place_order",
        route_after_place_order,
        {
            END: END,
        },
    )

    return builder.compile(
        checkpointer=checkpointer,
        interrupt_before=["send_email", "place_order"],
    )
