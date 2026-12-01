import { FormEvent, useMemo, useState } from "react";

const API_BASE = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/$/, "");

type PendingAction =
  | "clarification"
  | "negotiation_approval"
  | "email_approval"
  | "order_approval"
  | null;

type AgentLog = { timestamp: string; agent_name: string; action: string; details: string };
type DraftEmail = { recipient_email: string; subject: string; body: string; message_type: string };
type PurchaseOrder = {
  po_number: string;
  vendor_name: string;
  vendor_id: string;
  final_total_amount: number;
  currency: string;
  agreed_payment_terms: string;
  expected_delivery_date: string;
};
type Candidate = { vendor_name: string; vendor_id: string; historical_reliability_score: number; estimated_lead_time_days: number };
type WorkflowState = {
  current_stage: string;
  missing_fields: string[];
  requisition?: { item_name: string; quantity: number; unit_of_measure: string; budget_ceiling: number; currency: string; delivery_deadline: string; delivery_location: string } | null;
  vendor_candidates: Candidate[];
  selected_vendor?: Candidate | null;
  negotiation_action?: string | null;
  negotiation_target_price?: number | null;
  negotiation_talking_points: string[];
  draft_email?: DraftEmail | null;
  purchase_order?: PurchaseOrder | null;
  email_hitl_decision: string;
  order_hitl_decision: string;
  agent_logs: AgentLog[];
  last_error?: string | null;
};
type WorkflowResponse = { thread_id: string; pending_action: PendingAction; next_nodes: string[]; state: WorkflowState };

const actionCopy: Record<Exclude<PendingAction, null>, { eyebrow: string; title: string; detail: string }> = {
  clarification: { eyebrow: "Clarification needed", title: "Complete the requisition", detail: "The parser needs a few concrete details before sourcing can begin." },
  negotiation_approval: { eyebrow: "Decision required", title: "Approve negotiation strategy", detail: "Review the selected supplier and next commercial action." },
  email_approval: { eyebrow: "Email ready", title: "Review outbound message", detail: "No supplier email is sent until you explicitly approve it." },
  order_approval: { eyebrow: "Final sign-off", title: "Approve purchase order", detail: "The PO is staged and ready for your authorization." },
};

async function api<T>(path: string, method = "GET", body?: unknown): Promise<T> {
  const response = await fetch(`${API_BASE}${path}`, {
    method,
    headers: body ? { "Content-Type": "application/json" } : undefined,
    body: body ? JSON.stringify(body) : undefined,
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || "The workflow request failed.");
  return data as T;
}

function currency(value: number | null | undefined, code = "USD") {
  if (value == null) return "—";
  return new Intl.NumberFormat("en-US", { style: "currency", currency: code, maximumFractionDigits: 0 }).format(value);
}

function formatDate(value?: string) {
  return value ? new Intl.DateTimeFormat("en", { month: "short", day: "numeric", year: "numeric" }).format(new Date(value)) : "—";
}

export default function App() {
  const [workflow, setWorkflow] = useState<WorkflowResponse | null>(null);
  const [requestText, setRequestText] = useState("Need 50 IP67 industrial proximity sensors, ISO-9001 compliant, delivered to Warehouse 4 by 2030-04-15. Budget ceiling is USD 12,000.");
  const [threadToOpen, setThreadToOpen] = useState("");
  const [feedback, setFeedback] = useState("");
  const [vendorReply, setVendorReply] = useState("Unit price: USD 200.00 each. Shipping cost: USD 100.00. Lead time: 14 days. Payment terms: Net 30.");
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);

  const state = workflow?.state;
  const stage = state?.current_stage?.replaceAll("_", " ") || "READY";
  const logs = useMemo(() => (state?.agent_logs || []).slice().reverse(), [state?.agent_logs]);

  async function run(task: () => Promise<WorkflowResponse>, success?: string) {
    setBusy(true);
    setNotice(null);
    try {
      const result = await task();
      setWorkflow(result);
      setNotice(success || "Workflow updated.");
    } catch (error) {
      setNotice(error instanceof Error ? error.message : "Something went wrong.");
    } finally {
      setBusy(false);
    }
  }

  function startWorkflow(event: FormEvent) {
    event.preventDefault();
    run(() => api<WorkflowResponse>("/procurements", "POST", { raw_request: requestText }), "Procurement workflow started.");
  }

  function openWorkflow(event: FormEvent) {
    event.preventDefault();
    if (!threadToOpen.trim()) return;
    run(() => api<WorkflowResponse>(`/procurements/${encodeURIComponent(threadToOpen.trim())}`), "Workflow loaded.");
  }

  const thread = workflow?.thread_id;
  const decide = (endpoint: string, decision: "APPROVED" | "REJECTED", message: string) =>
    run(() => api<WorkflowResponse>(`/procurements/${thread}/${endpoint}`, "POST", { decision }), message);

  return (
    <main className="shell">
      <aside className="sidebar">
        <div className="brand"><span className="brand-mark">P</span><span>procureflow</span></div>
        <div className="workspace-label">WORKSPACE</div>
        <button className="nav-item active"><span>◈</span> Procurement desk</button>
        <button className="nav-item"><span>◌</span> Supplier network</button>
        <button className="nav-item"><span>◒</span> Market intelligence</button>
        <div className="sidebar-foot"><div className="avatar">KA</div><div><strong>Kushmitha A.</strong><small>Procurement lead</small></div><span className="more">•••</span></div>
      </aside>

      <section className="content">
        <header className="topbar">
          <div><p className="eyebrow">AUTONOMOUS PROCUREMENT SWARM</p><h1>Procurement control room</h1></div>
          <div className="status-pill"><span className="pulse" /> {workflow ? stage : "SYSTEM READY"}</div>
        </header>

        {notice && <div className={`notice ${notice.includes("failed") || notice.includes("Unknown") ? "notice-error" : ""}`}>{notice}<button onClick={() => setNotice(null)}>×</button></div>}

        <section className="hero-grid">
          <form className="request-card" onSubmit={startWorkflow}>
            <div className="card-top"><div><p className="eyebrow">NEW REQUISITION</p><h2>What needs to be sourced?</h2></div><span className="step">01</span></div>
            <textarea value={requestText} onChange={(event) => setRequestText(event.target.value)} aria-label="Procurement request" />
            <div className="request-footer"><span>Natural-language intake · validated before sourcing</span><button className="primary" disabled={busy || !requestText.trim()}>Start workflow <span>→</span></button></div>
          </form>
          <form className="open-card" onSubmit={openWorkflow}>
            <p className="eyebrow">PERSISTED WORKFLOW</p><h3>Resume a thread</h3><p>Open any checkpointed procurement run by its thread ID.</p>
            <div className="input-row"><input value={threadToOpen} onChange={(event) => setThreadToOpen(event.target.value)} placeholder="proc-..." /><button disabled={busy}>Open</button></div>
          </form>
        </section>

        {!workflow ? <EmptyState /> : <>
          <section className="metrics">
            <Metric label="Requisition" value={state?.requisition?.item_name || "Parsing"} detail={state?.requisition ? `${state.requisition.quantity} ${state.requisition.unit_of_measure}` : "Awaiting details"} />
            <Metric label="Budget ceiling" value={currency(state?.requisition?.budget_ceiling, state?.requisition?.currency)} detail="Never shared externally" />
            <Metric label="Shortlisted vendors" value={String(state?.vendor_candidates?.length || 0).padStart(2, "0")} detail={state?.selected_vendor ? `Selected: ${state.selected_vendor.vendor_name}` : "Catalog filtering"} />
            <Metric label="Negotiation" value={state?.negotiation_action?.replaceAll("_", " ") || "Waiting"} detail={state?.negotiation_target_price ? `Target ${currency(state.negotiation_target_price, state.requisition?.currency)}` : "No quote received"} />
          </section>

          <section className="dashboard-grid">
            <div className="main-column">
              <ApprovalPanel workflow={workflow} feedback={feedback} setFeedback={setFeedback} vendorReply={vendorReply} setVendorReply={setVendorReply} busy={busy}
                clarify={() => run(() => api<WorkflowResponse>(`/procurements/${thread}/clarification`, "POST", { feedback }), "Clarification submitted.")}
                negotiate={(decision) => decide("negotiation-decision", decision, `Negotiation ${decision.toLowerCase()}.`)}
                email={(decision) => decide("email-decision", decision, `Email ${decision.toLowerCase()}.`)}
                injectReply={() => run(() => api<WorkflowResponse>(`/procurements/${thread}/vendor-reply`, "POST", { raw_vendor_reply: vendorReply }), "Vendor reply injected.")}
                order={(decision) => decide("order-decision", decision, `Purchase order ${decision.toLowerCase()}.`)} />
              <EmailAndOrder state={state!} />
            </div>
            <aside className="right-column">
              <SupplierPanel state={state!} />
              <Timeline logs={logs} />
            </aside>
          </section>
        </>}
      </section>
    </main>
  );
}

function EmptyState() { return <section className="empty-state"><div className="empty-orb">✦</div><h2>Your procurement desk is ready</h2><p>Start with a natural-language requisition above. The workflow will validate details, shortlist suppliers, and stop at every approval point.</p><div className="empty-steps"><span>01 Parse</span><i /> <span>02 Source</span><i /> <span>03 Negotiate</span><i /> <span>04 Approve</span></div></section>; }
function Metric({ label, value, detail }: { label: string; value: string; detail: string }) { return <article className="metric"><p>{label}</p><h3>{value}</h3><small>{detail}</small></article>; }

function ApprovalPanel({ workflow, feedback, setFeedback, vendorReply, setVendorReply, busy, clarify, negotiate, email, injectReply, order }: {
  workflow: WorkflowResponse; feedback: string; setFeedback: (value: string) => void; vendorReply: string; setVendorReply: (value: string) => void; busy: boolean;
  clarify: () => void; negotiate: (decision: "APPROVED" | "REJECTED") => void; email: (decision: "APPROVED" | "REJECTED") => void; injectReply: () => void; order: (decision: "APPROVED" | "REJECTED") => void;
}) {
  const pending = workflow.pending_action;
  if (!pending) {
    const emailApproved = workflow.state.email_hitl_decision === "APPROVED";
    const hasSelectedVendor = workflow.state.selected_vendor != null;
    const replyReady = emailApproved && hasSelectedVendor;
    return (
      <section className="approval-card resting">
        <div className="approval-icon">{replyReady ? "✓" : "!"}</div>
        <div>
          <p className="eyebrow">WORKFLOW PAUSED SAFELY</p>
          <h2>{replyReady ? "Waiting for a supplier reply" : "Supplier reply unavailable"}</h2>
          <p>
            {replyReady
              ? "Paste the supplier's response below to continue the negotiation loop."
              : "Approve and send the supplier email and select a vendor before injecting a reply."}
          </p>
          {workflow.state.last_error && (
            <p className="approval-error">{workflow.state.last_error}</p>
          )}
        </div>
        {replyReady && (
          <div className="reply-inline">
            <textarea
              value={vendorReply}
              onChange={(event) => setVendorReply(event.target.value)}
              aria-label="Supplier reply"
            />
            <button
              className="primary"
              onClick={injectReply}
              disabled={busy || !vendorReply.trim()}
            >
              Inject reply
            </button>
          </div>
        )}
      </section>
    );
  }
  const copy = actionCopy[pending];
  return <section className="approval-card"><div className="approval-icon">!</div><div className="approval-copy"><p className="eyebrow">{copy.eyebrow}</p><h2>{copy.title}</h2><p>{copy.detail}</p></div>
    {pending === "clarification" && <div className="approval-actions wide"><div className="chips">{workflow.state.missing_fields.map((field) => <span key={field}>{field.replaceAll("_", " ")}</span>)}</div><textarea placeholder="Add the missing requisition details..." value={feedback} onChange={(event) => setFeedback(event.target.value)} /><button className="primary" onClick={clarify} disabled={busy || !feedback.trim()}>Submit clarification</button></div>}
    {pending === "negotiation_approval" && <DecisionActions approve={() => negotiate("APPROVED")} reject={() => negotiate("REJECTED")} busy={busy} />}
    {pending === "email_approval" && (
      <>
        {workflow.state.last_error && (
          <p className="approval-error">{workflow.state.last_error}</p>
        )}
        <DecisionActions
          approve={() => email("APPROVED")}
          reject={() => email("REJECTED")}
          busy={busy}
          approveLabel="Approve & send"
        />
      </>
    )}
    {pending === "order_approval" && <DecisionActions approve={() => order("APPROVED")} reject={() => order("REJECTED")} busy={busy} approveLabel="Approve PO" />}
  </section>;
}
function DecisionActions({ approve, reject, busy, approveLabel = "Approve" }: { approve: () => void; reject: () => void; busy: boolean; approveLabel?: string }) { return <div className="approval-actions"><button className="secondary" onClick={reject} disabled={busy}>Reject</button><button className="primary" onClick={approve} disabled={busy}>{approveLabel} <span>→</span></button></div>; }

function EmailAndOrder({ state }: { state: WorkflowState }) { return <section className="document-grid">
  <article className="document-card"><div className="card-title"><div><p className="eyebrow">OUTBOUND COMMUNICATION</p><h2>Supplier email</h2></div><span className="tag">{state.draft_email?.message_type || "DRAFT"}</span></div>{state.draft_email ? <><div className="email-meta"><span>TO</span><b>{state.draft_email.recipient_email}</b></div><div className="email-subject">{state.draft_email.subject}</div><p className="email-body">{state.draft_email.body}</p></> : <p className="muted">An approved negotiation action will generate a guarded email draft here.</p>}</article>
  <article className="document-card po-card"><div className="card-title"><div><p className="eyebrow">PURCHASE ORDER</p><h2>{state.purchase_order?.po_number || "Not staged"}</h2></div><span className="po-seal">PO</span></div>{state.purchase_order ? <><div className="po-row"><span>Supplier</span><b>{state.purchase_order.vendor_name}</b></div><div className="po-row"><span>Terms</span><b>{state.purchase_order.agreed_payment_terms}</b></div><div className="po-row"><span>Expected delivery</span><b>{formatDate(state.purchase_order.expected_delivery_date)}</b></div><div className="po-total"><span>VERIFIED TOTAL</span><b>{currency(state.purchase_order.final_total_amount, state.purchase_order.currency)}</b></div></> : <p className="muted">A purchase order appears only after a quote meets deterministic acceptance guardrails.</p>}</article>
</section>; }

function SupplierPanel({ state }: { state: WorkflowState }) { return <section className="side-card"><div className="card-title"><div><p className="eyebrow">CATALOG MATCHES</p><h2>Supplier shortlist</h2></div><span className="count">{state.vendor_candidates.length}</span></div><div className="suppliers">{state.vendor_candidates.slice(0, 3).map((vendor, index) => <div className={`supplier ${state.selected_vendor?.vendor_id === vendor.vendor_id ? "selected" : ""}`} key={vendor.vendor_id}><span className="supplier-rank">0{index + 1}</span><div><b>{vendor.vendor_name}</b><small>{Math.round(vendor.historical_reliability_score * 100)}% reliability · {vendor.estimated_lead_time_days}d lead time</small></div></div>)}{!state.vendor_candidates.length && <p className="muted">Suppliers will appear after catalog filtering.</p>}</div></section>; }
function Timeline({ logs }: { logs: AgentLog[] }) { return <section className="side-card timeline"><div className="card-title"><div><p className="eyebrow">AUDIT TRAIL</p><h2>Activity</h2></div></div>{logs.length ? <div>{logs.map((log, index) => <div className="timeline-item" key={`${log.timestamp}-${index}`}><span className="timeline-dot" /><div><b>{log.action.replaceAll("_", " ")}</b><p>{log.details}</p><small>{new Date(log.timestamp).toLocaleString()}</small></div></div>)}</div> : <p className="muted">Workflow events will be logged here.</p>}</section>; }
