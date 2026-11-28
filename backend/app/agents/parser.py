import os
from datetime import date, datetime, time, timezone
from pathlib import Path
from typing import Any, Optional

from langchain.chat_models import init_chat_model
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from backend.app.state import AgentLog, ParserInputState, Requisition, WorkflowStage


class ExtractedRequisition(BaseModel):
    item_name: Optional[str] = Field(default=None)
    technical_specs: Optional[str] = Field(default=None)
    quantity: Optional[float] = Field(default=None)
    unit_of_measure: Optional[str] = Field(default=None)
    budget_ceiling: Optional[float] = Field(default=None)
    currency: Optional[str] = Field(default=None)
    delivery_deadline: Optional[str] = Field(default=None)
    delivery_location: Optional[str] = Field(default=None)
    compliance_or_quality_reqs: list[str] = Field(default_factory=list)


PARSER_SYSTEM_PROMPT = """You extract structured procurement requisition fields.
Use ONLY information explicitly stated in the raw request or its human feedback
clarifications. Never guess, infer, or invent a value. Return null for every
unmentioned scalar field and an empty list when no compliance or quality
requirements are explicitly stated.

Normalize values without changing their meaning: express budget amounts as
numbers (for example, "$12k" as 12000.0), currency as a currency code (for
example, "USD"), and quantities with their stated units. Return
delivery_deadline only as an ISO date in YYYY-MM-DD format. Keep technical
specifications faithful to the source text."""


def _load_project_environment() -> None:
    env_path = Path(__file__).resolve().parents[3] / ".env"
    if not env_path.is_file():
        return

    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped_line = line.strip()
        if not stripped_line or stripped_line.startswith("#") or "=" not in stripped_line:
            continue

        key, value = stripped_line.split("=", maxsplit=1)
        key = key.strip()
        value = value.strip()
        if (
            len(value) >= 2
            and value[0] == value[-1]
            and value[0] in {"'", '"'}
        ):
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


_load_project_environment()


def get_parser_llm() -> BaseChatModel:
    provider = os.getenv("LLM_PROVIDER", "groq").strip().lower()
    model = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile").strip()
    if provider not in {"groq", "ollama"}:
        raise ValueError(
            "LLM_PROVIDER must be one of: groq or ollama."
        )
    if not model:
        raise ValueError("LLM_MODEL must not be empty.")
    return init_chat_model(
        model,
        model_provider=provider,
        temperature=0,
    )


def validate_extracted_requisition(
    extracted: ExtractedRequisition,
    today: date | None = None,
) -> tuple[Optional[Requisition], list[str]]:
    missing_fields: list[str] = []
    required_values = (
        ("item_name", extracted.item_name),
        ("quantity", extracted.quantity),
        ("budget_ceiling", extracted.budget_ceiling),
        ("delivery_deadline", extracted.delivery_deadline),
        ("delivery_location", extracted.delivery_location),
    )
    for field_name, value in required_values:
        if value is None or (isinstance(value, str) and not value.strip()):
            missing_fields.append(field_name)

    if extracted.quantity is not None and extracted.quantity <= 0:
        missing_fields.append("quantity (must be greater than 0)")
    if extracted.budget_ceiling is not None and extracted.budget_ceiling <= 0:
        missing_fields.append("budget_ceiling (must be greater than 0)")

    parsed_deadline: date | None = None
    deadline_text = extracted.delivery_deadline
    if deadline_text is not None and deadline_text.strip():
        normalized_deadline = deadline_text.strip()
        try:
            parsed_deadline = date.fromisoformat(normalized_deadline)
            if parsed_deadline.isoformat() != normalized_deadline:
                raise ValueError("Expected YYYY-MM-DD.")
        except ValueError:
            missing_fields.append("delivery_deadline (invalid date format)")
            parsed_deadline = None
        else:
            comparison_date = today if today is not None else date.today()
            if parsed_deadline < comparison_date:
                missing_fields.append("delivery_deadline (must be in the future)")

    if missing_fields:
        return None, missing_fields

    if (
        extracted.item_name is None
        or extracted.quantity is None
        or extracted.budget_ceiling is None
        or extracted.delivery_location is None
        or parsed_deadline is None
    ):
        raise ValueError("A required requisition value was not available after validation.")

    requisition = Requisition(
        item_name=extracted.item_name,
        technical_specs=extracted.technical_specs or "",
        quantity=extracted.quantity,
        unit_of_measure=extracted.unit_of_measure or "each",
        budget_ceiling=extracted.budget_ceiling,
        currency=extracted.currency or "USD",
        delivery_deadline=datetime.combine(
            parsed_deadline,
            time.min,
            tzinfo=timezone.utc,
        ),
        delivery_location=extracted.delivery_location,
        compliance_or_quality_reqs=extracted.compliance_or_quality_reqs,
    )
    return requisition, []


def parser_node(
    state: ParserInputState,
    *,
    llm: BaseChatModel | None = None,
    extractor: Any | None = None,
) -> dict[str, Any]:
    structured_extractor = extractor
    if structured_extractor is None:
        parser_llm = llm if llm is not None else get_parser_llm()
        structured_extractor = parser_llm.with_structured_output(
            ExtractedRequisition
        )

    human_feedback = state.get("human_feedback", [])
    feedback_text = "\n".join(f"- {item}" for item in human_feedback) or "(none)"
    messages: list[BaseMessage] = [
        SystemMessage(content=PARSER_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Raw request:\n{state['raw_request']}\n\n"
                f"Human feedback and clarifications:\n{feedback_text}"
            )
        ),
    ]

    invoke = getattr(structured_extractor, "invoke", None)
    extracted_result = (
        invoke(messages)
        if callable(invoke)
        else structured_extractor(messages)
    )
    extracted = ExtractedRequisition.model_validate(extracted_result)
    requisition, missing_fields = validate_extracted_requisition(extracted)

    if requisition is not None:
        return {
            "requisition": requisition,
            "missing_fields": [],
            "current_stage": WorkflowStage.DISCOVERING,
            "agent_logs": [
                AgentLog(
                    agent_name="Parser",
                    action="parse_request",
                    details="Extracted and validated the procurement requisition.",
                )
            ],
        }

    return {
        "requisition": None,
        "missing_fields": missing_fields,
        "current_stage": WorkflowStage.PARSING,
        "agent_logs": [
            AgentLog(
                agent_name="Parser",
                action="parse_request",
                details=f"Missing or invalid fields: {', '.join(missing_fields)}.",
            )
        ],
    }