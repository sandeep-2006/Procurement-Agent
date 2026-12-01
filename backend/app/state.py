import operator
from datetime import datetime, timezone
from enum import Enum
from typing import Annotated, Any, Optional, TypedDict

from pydantic import BaseModel, Field


class WorkflowStage(str, Enum):
    PARSING = "PARSING"
    DISCOVERING = "DISCOVERING"
    NEGOTIATING = "NEGOTIATING"
    PENDING_EMAIL_APPROVAL = "PENDING_EMAIL_APPROVAL"
    PENDING_EMAIL_REVISION = "PENDING_EMAIL_REVISION"
    PENDING_VENDOR_ADJUSTMENT = "PENDING_VENDOR_ADJUSTMENT"
    COMMUNICATING = "COMMUNICATING"
    PENDING_ORDER_APPROVAL = "PENDING_ORDER_APPROVAL"
    COMPLETED = "COMPLETED"
    CANCELLED = "CANCELLED"
    FAILED = "FAILED"


class HITLDecision(str, Enum):
    PENDING = "PENDING"
    APPROVED = "APPROVED"
    EDITED = "EDITED"
    REJECTED = "REJECTED"


class MessageType(str, Enum):
    RFQ = "RFQ"
    COUNTER_OFFER = "COUNTER_OFFER"
    CLARIFICATION = "CLARIFICATION"
    AWARD = "AWARD"


class Requisition(BaseModel):
    item_name: str
    technical_specs: str
    quantity: float = Field(gt=0)
    unit_of_measure: str
    budget_ceiling: float = Field(gt=0)
    currency: str = "USD"
    delivery_deadline: datetime
    delivery_location: str
    compliance_or_quality_reqs: list[str] = Field(default_factory=list)


class VendorCandidate(BaseModel):
    vendor_id: str
    vendor_name: str
    contact_email: str
    estimated_lead_time_days: int
    moq: float
    historical_reliability_score: float = Field(ge=0.0, le=1.0)
    macro_risk_notes: list[str] = Field(default_factory=list)


class Quote(BaseModel):
    quote_id: str
    vendor_id: str
    round_number: int
    unit_price: float
    shipping_cost: float
    tax_amount: float
    total_cost: float
    payment_terms: str
    offered_lead_time_days: int
    valid_until: datetime


class NegotiationPlan(BaseModel):
    vendor_id: str
    tco_score: float
    risk_score: float
    target_price: float
    walk_away_price: float
    counter_offer_terms: dict[str, Any]
    reasoning: str


class DraftMessage(BaseModel):
    message_id: str
    vendor_id: str
    recipient_email: str
    message_type: MessageType
    subject: str
    body: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class PurchaseOrder(BaseModel):
    po_number: str
    vendor_id: str
    vendor_name: str
    itemized_lines: list[dict[str, Any]]
    final_total_amount: float
    currency: str = "USD"
    agreed_payment_terms: str
    expected_delivery_date: datetime
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class AgentLog(BaseModel):
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    agent_name: str
    action: str
    details: str


class ProcurementState(TypedDict):
    raw_request: str
    requisition: Optional[Requisition]
    missing_fields: list[str]
    vendor_candidates: list[VendorCandidate]
    macro_intel: list[str]
    risk_assessments: list[NegotiationPlan]
    selected_vendor: Optional[VendorCandidate]
    selected_quote: Optional[Quote]
    negotiation_action: Optional[str]
    negotiation_target_price: Optional[float]
    negotiation_talking_points: list[str]
    negotiation_recommended_tradeoffs: list[str]
    draft_email: Optional[DraftMessage]
    purchase_order: Optional[PurchaseOrder]
    raw_vendor_reply: Optional[str]
    current_stage: WorkflowStage
    negotiation_round: int
    max_negotiation_rounds: int
    email_hitl_decision: HITLDecision
    order_hitl_decision: HITLDecision
    last_error: Optional[str]
    retry_count: int
    quotes: Annotated[list[Quote], operator.add]
    negotiation_history: Annotated[list[NegotiationPlan], operator.add]
    message_thread: Annotated[list[DraftMessage], operator.add]
    human_feedback: Annotated[list[str], operator.add]
    agent_logs: Annotated[list[AgentLog], operator.add]


class ParserInputState(TypedDict):
    raw_request: str
    human_feedback: list[str]


class DiscoveryInputState(TypedDict):
    requisition: Optional[Requisition]


class NegotiationInputState(TypedDict):
    requisition: Optional[Requisition]
    vendor_candidates: list[VendorCandidate]
    macro_intel: list[str]
    quotes: Annotated[list[Quote], operator.add]
    negotiation_history: Annotated[list[NegotiationPlan], operator.add]
    negotiation_round: int
    max_negotiation_rounds: int


class CommunicationInputState(TypedDict):
    requisition: Optional[Requisition]
    selected_vendor: Optional[VendorCandidate]
    selected_quote: Optional[Quote]
    negotiation_action: Optional[str]
    negotiation_target_price: Optional[float]
    negotiation_talking_points: list[str]
    negotiation_recommended_tradeoffs: list[str]
    draft_email: Optional[DraftMessage]
    purchase_order: Optional[PurchaseOrder]
    raw_vendor_reply: Optional[str]
    current_stage: WorkflowStage
    negotiation_round: int
    message_thread: Annotated[list[DraftMessage], operator.add]
    email_hitl_decision: HITLDecision
    order_hitl_decision: HITLDecision
    human_feedback: Annotated[list[str], operator.add]