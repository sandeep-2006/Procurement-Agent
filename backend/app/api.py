from functools import lru_cache
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException
from fastapi.encoders import jsonable_encoder
from langgraph.types import Command
from pydantic import BaseModel, Field

from backend.app.agents.communication import EmailDraft, validate_email_draft
from backend.app.graph import build_procurement_graph
from backend.app.state import HITLDecision, ProcurementState, WorkflowStage


_CHECKPOINT_DB_PATH = Path(__file__).resolve().parents[1] / "procurement_checkpoints.db"


class StartProcurementRequest(BaseModel):
    raw_request: str = Field(min_length=1)


class ClarificationRequest(BaseModel):
    feedback: str = Field(min_length=1)


class VendorAdjustmentRequest(BaseModel):
    feedback: str = Field(min_length=1)


class DecisionRequest(BaseModel):
    decision: HITLDecision


class EmailRevisionRequest(BaseModel):
    subject: str = Field(min_length=1)
    body: str = Field(min_length=1)


class VendorReplyRequest(BaseModel):
    raw_vendor_reply: str = Field(min_length=1)


@lru_cache(maxsize=1)
def get_graph() -> Any:
    return build_procurement_graph(str(_CHECKPOINT_DB_PATH))


def _config(thread_id: str) -> dict[str, Any]:
    return {"configurable": {"thread_id": thread_id}}


def _get_snapshot(graph: Any, thread_id: str) -> Any:
    snapshot = graph.get_state(_config(thread_id))
    if not snapshot.values:
        raise HTTPException(status_code=404, detail="Procurement thread not found.")
    return snapshot


def _response(thread_id: str, snapshot: Any) -> dict[str, Any]:
    next_nodes = list(snapshot.next)
    if "request_missing_fields" in next_nodes:
        pending_action = "clarification"
    elif "request_vendor_adjustment" in next_nodes:
        pending_action = "vendor_adjustment"
    elif "send_email" in next_nodes:
        pending_action = "email_approval"
    elif "place_order" in next_nodes:
        pending_action = "order_approval"
    elif "request_email_revision" in next_nodes:
        pending_action = "email_revision"
    elif "wait_for_vendor_reply" in next_nodes:
        pending_action = "vendor_reply"
    else:
        pending_action = None

    return jsonable_encoder(
        {
            "thread_id": thread_id,
            "pending_action": pending_action,
            "next_nodes": next_nodes,
            "state": snapshot.values,
        }
    )


def _require_pending_node(graph: Any, thread_id: str, node: str) -> Any:
    snapshot = _get_snapshot(graph, thread_id)
    if node not in snapshot.next:
        raise HTTPException(
            status_code=409,
            detail=f"Thread is not waiting at {node}.",
        )
    return snapshot


def _apply_decision(
    graph: Any,
    thread_id: str,
    node: str,
    field: str,
    decision: HITLDecision,
) -> dict[str, Any]:
    if decision not in {HITLDecision.APPROVED, HITLDecision.REJECTED}:
        raise HTTPException(
            status_code=422,
            detail="Decision must be APPROVED or REJECTED.",
        )

    _require_pending_node(graph, thread_id, node)
    config = _config(thread_id)
    updated_config = graph.update_state(config, {field: decision})
    graph.invoke(None, updated_config)
    return _response(thread_id, _get_snapshot(graph, thread_id))


app = FastAPI(title="Procurement Agent")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/procurements")
def start_procurement(
    request: StartProcurementRequest,
    graph: Any = Depends(get_graph),
) -> dict[str, Any]:
    raw_request = request.raw_request.strip()
    if not raw_request:
        raise HTTPException(status_code=422, detail="raw_request must not be empty.")

    thread_id = f"proc-{uuid4().hex}"
    config = _config(thread_id)
    initial_state: ProcurementState = {
        "raw_request": raw_request,
        "requisition": None,
        "missing_fields": [],
        "vendor_candidates": [],
        "macro_intel": [],
        "risk_assessments": [],
        "selected_vendor": None,
        "selected_quote": None,
        "negotiation_action": None,
        "negotiation_target_price": None,
        "negotiation_talking_points": [],
        "negotiation_recommended_tradeoffs": [],
        "draft_email": None,
        "purchase_order": None,
        "raw_vendor_reply": None,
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

    graph.invoke(initial_state, config)
    return _response(thread_id, _get_snapshot(graph, thread_id))


@app.get("/procurements/{thread_id}")
def get_procurement(
    thread_id: str,
    graph: Any = Depends(get_graph),
) -> dict[str, Any]:
    return _response(thread_id, _get_snapshot(graph, thread_id))


@app.post("/procurements/{thread_id}/clarification")
def submit_clarification(
    thread_id: str,
    request: ClarificationRequest,
    graph: Any = Depends(get_graph),
) -> dict[str, Any]:
    feedback = request.feedback.strip()
    if not feedback:
        raise HTTPException(status_code=422, detail="feedback must not be empty.")
    _require_pending_node(graph, thread_id, "request_missing_fields")
    config = _config(thread_id)
    graph.invoke(Command(resume=feedback), config)
    return _response(thread_id, _get_snapshot(graph, thread_id))


@app.post("/procurements/{thread_id}/vendor-adjustment")
def submit_vendor_adjustment(
    thread_id: str,
    request: VendorAdjustmentRequest,
    graph: Any = Depends(get_graph),
) -> dict[str, Any]:
    feedback = request.feedback.strip()
    if not feedback:
        raise HTTPException(status_code=422, detail="feedback must not be empty.")
    _require_pending_node(graph, thread_id, "request_vendor_adjustment")
    graph.invoke(Command(resume=feedback), _config(thread_id))
    return _response(thread_id, _get_snapshot(graph, thread_id))


@app.post("/procurements/{thread_id}/email-decision")
def decide_email(
    thread_id: str,
    request: DecisionRequest,
    graph: Any = Depends(get_graph),
) -> dict[str, Any]:
    return _apply_decision(
        graph,
        thread_id,
        "send_email",
        "email_hitl_decision",
        request.decision,
    )


@app.post("/procurements/{thread_id}/email-revision")
def submit_email_revision(
    thread_id: str,
    request: EmailRevisionRequest,
    graph: Any = Depends(get_graph),
) -> dict[str, Any]:
    snapshot = _require_pending_node(
        graph,
        thread_id,
        "request_email_revision",
    )
    subject = request.subject.strip()
    body = request.body.strip()
    if not subject or not body:
        raise HTTPException(
            status_code=422,
            detail="subject and body must not be empty.",
        )

    draft = snapshot.values.get("draft_email")
    if draft is None:
        raise HTTPException(
            status_code=409,
            detail="Thread has no email draft to revise.",
        )
    candidate = EmailDraft(
        to_email=draft.recipient_email,
        subject=subject,
        body=body,
    )
    try:
        validate_email_draft(
            candidate,
            snapshot.values,
            snapshot.values.get("negotiation_action"),
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    graph.invoke(
        Command(resume={"subject": subject, "body": body}),
        _config(thread_id),
    )
    return _response(thread_id, _get_snapshot(graph, thread_id))


@app.post("/procurements/{thread_id}/vendor-reply")
def submit_vendor_reply(
    thread_id: str,
    request: VendorReplyRequest,
    graph: Any = Depends(get_graph),
) -> dict[str, Any]:
    raw_reply = request.raw_vendor_reply.strip()
    if not raw_reply:
        raise HTTPException(
            status_code=422,
            detail="raw_vendor_reply must not be empty.",
        )
    _require_pending_node(graph, thread_id, "wait_for_vendor_reply")
    config = _config(thread_id)
    graph.invoke(Command(resume=raw_reply), config)
    return _response(thread_id, _get_snapshot(graph, thread_id))


@app.post("/procurements/{thread_id}/order-decision")
def decide_order(
    thread_id: str,
    request: DecisionRequest,
    graph: Any = Depends(get_graph),
) -> dict[str, Any]:
    return _apply_decision(
        graph,
        thread_id,
        "place_order",
        "order_hitl_decision",
        request.decision,
    )
