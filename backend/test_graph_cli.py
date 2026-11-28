import sys
import tempfile
import uuid
from pathlib import Path

from langchain_core.runnables import RunnableConfig

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.app.graph import build_procurement_graph
from backend.app.state import HITLDecision, ProcurementState, WorkflowStage


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="procurement-graph-") as temp_dir:
        db_path = str(Path(temp_dir) / "checkpoints.sqlite")
        graph = build_procurement_graph(db_path)
        config: RunnableConfig = {
            "configurable": {"thread_id": f"smoke-test-{uuid.uuid4()}"}
        }

        initial_state: ProcurementState = {
            "raw_request": "We need 50 industrial sensors delivered within 30 days.",
            "requisition": None,
            "missing_fields": [],
            "vendor_candidates": [],
            "macro_intel": [],
            "risk_assessments": [],
            "selected_vendor": None,
            "draft_email": None,
            "purchase_order": None,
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
        snapshot = graph.get_state(config)
        assert "send_email" in snapshot.next, snapshot.next
        draft = snapshot.values["draft_email"]
        assert draft is not None
        print("Staged draft email:")
        print(draft.model_dump_json(indent=2))

        graph.update_state(config, {"email_hitl_decision": HITLDecision.APPROVED})
        graph.invoke(None, config)
        snapshot = graph.get_state(config)
        assert "place_order" in snapshot.next, snapshot.next
        purchase_order = snapshot.values["purchase_order"]
        assert purchase_order is not None
        print("Staged purchase order:")
        print(purchase_order.model_dump_json(indent=2))

        graph.update_state(config, {"order_hitl_decision": HITLDecision.APPROVED})
        final_state = graph.invoke(None, config)
        assert final_state["current_stage"] == WorkflowStage.COMPLETED
        print("Agent log timeline:")
        for log in final_state["agent_logs"]:
            print(f"{log.timestamp.isoformat()} {log.agent_name}: {log.action} - {log.details}")


if __name__ == "__main__":
    main()
