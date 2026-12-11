"""LangGraph workflow for customer support email automation.

classify -> retrieve -> draft -> QA -> review gate -> (human review) -> send

The review gate (workflows/review_policy.py) decides whether a person must approve the draft.
If so, the graph pauses with LangGraph's ``interrupt()``; the checkpointer keeps the paused run,
so a reviewer can approve, edit, ask for a rewrite or take the email over later, from another
process, and the run continues from where it stopped. Sending happens inside the graph,
through the send-once ledger, so a resumed run never replies twice.
"""

from typing import Callable, Optional
from typing_extensions import TypedDict
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import StateGraph, END
from langgraph.types import Command, interrupt

from agents.classifier import EmailClassifierAgent
from agents.response_agent import ResponseAgent
from agents.qa_agent import QAAgent
from agents.database_agent import get_database_agent
from utils.email_handler import Email
from utils.parallel_utils import ParallelExecutor
from utils.response_cache import ResponseCache
from utils.unified_llm_loader import load_llm
from workflows.review_policy import review_reasons

REVIEW_ACTIONS = ("approve", "edit", "rewrite", "escalate")


class SendFailed(Exception):
    """Gmail rejected the reply. The run stays paused before the send step and is retried."""


# Define the state schema
class SupportState(TypedDict):
    """State object for the support workflow."""

    # Email data
    email: Email

    # Classification results
    category: str
    priority: str
    confidence: float
    should_process: bool

    # RAG results
    rag_context: str
    rag_sources: list
    enhanced_queries: dict

    # Response generation
    draft_response: str
    final_response: str

    # QA results (includes integrated safety checks)
    qa_approved: bool
    qa_score: float
    qa_issues: list
    qa_suggestions: list
    safety_violations: list
    response_redacted: bool

    # Workflow control
    revision_count: int
    max_revisions: int
    status: str
    error_message: str

    # Feedback / feature requests
    feedback_saved: bool
    feedback_file: str
    feedback_entry: str

    # Human review
    review_reasons: list
    review_round: int
    review_action: str
    reviewer: str
    reviewer_notes: str

    # Delivery
    delivery: str


class SupportWorkflow:
    """Multi-agent workflow for automated customer support."""

    def __init__(self, max_revisions: int = 0, use_parallel: bool = True, use_cache: bool = True,
                 approval_mode: str = "risky", deliver: Optional[Callable] = None,
                 checkpointer=None, review_store=None):
        """
        Initialize the support workflow.

        Args:
            max_revisions: Maximum number of times to revise a response (default: 0 = no retries)
            use_parallel: Enable parallel processing for faster execution (default: True)
            use_cache: Enable response caching for FAQ-style emails (default: True)
            approval_mode: "all", "risky" or "none" (see workflows/review_policy.py)
            deliver: ``deliver(email, body) -> outcome`` sends a reply (utils.sent_ledger
                outcomes). Without it nothing is sent and approved replies end as
                "completed_approved" (dry run).
            checkpointer: LangGraph checkpointer that keeps paused runs. Use a SqliteSaver so
                reviews survive restarts; defaults to in-memory.
            review_store: utils.review_store.ReviewStore that lists drafts waiting for a person.
        """
        self.max_revisions = max_revisions
        self.use_parallel = use_parallel
        self.use_cache = use_cache
        review_reasons({}, approval_mode)  # validates the mode
        self.approval_mode = approval_mode
        self.deliver = deliver
        self.checkpointer = checkpointer or MemorySaver()
        self.review_store = review_store

        # Suppress verbose initialization messages
        # print("Initializing system...")
        self.classifier = EmailClassifierAgent()
        self.response_agent = ResponseAgent(
            use_reranking=True,
            use_query_enhancement=True,
            use_hybrid_search=True,
        )
        self.qa_agent = QAAgent()
        self.database_agent = get_database_agent()

        if use_parallel:
            self.parallel_executor = ParallelExecutor(max_workers=2)

        if use_cache:
            self.response_cache = ResponseCache()
            self.response_cache.clear_expired()
        
        print("System initialized\n")

        # Build the workflow graph
        self.graph = self._build_graph()

    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow."""
        # Create graph
        workflow = StateGraph(SupportState)

        # Add nodes
        workflow.add_node("classify", self.classify_email)
        workflow.add_node("check_process", self.check_should_process)
        workflow.add_node("save_feedback", self.save_feedback)
        workflow.add_node("retrieve_context", self.retrieve_context)
        workflow.add_node("generate_response", self.generate_response)
        workflow.add_node("quality_check", self.quality_check)
        workflow.add_node("review_gate", self.review_gate)
        workflow.add_node("human_review", self.human_review)
        workflow.add_node("send", self.send_reply)
        workflow.add_node("finalize", self.finalize_response)

        # Add edges
        workflow.set_entry_point("classify")
        workflow.add_edge("classify", "check_process")

        # Conditional edge: process, save feedback, or skip
        workflow.add_conditional_edges(
            "check_process",
            self.route_after_classification,
            {"process": "retrieve_context", "feedback": "save_feedback", "skip": "finalize"},
        )

        workflow.add_edge("save_feedback", "finalize")

        workflow.add_edge("retrieve_context", "generate_response")
        workflow.add_edge("generate_response", "quality_check")

        # Conditional edge: revise, or let the review gate decide who approves the draft
        workflow.add_conditional_edges(
            "quality_check",
            self.route_after_qa,
            {"approved": "review_gate", "revise": "generate_response", "reject": "review_gate"},
        )

        workflow.add_conditional_edges(
            "review_gate",
            self.route_after_gate,
            {"review": "human_review", "send": "send"},
        )
        workflow.add_conditional_edges(
            "human_review",
            self.route_after_human,
            {"send": "send", "rewrite": "generate_response", "escalate": "finalize"},
        )
        workflow.add_edge("send", "finalize")
        workflow.add_edge("finalize", END)

        return workflow.compile(checkpointer=self.checkpointer)

    # Node functions

    def classify_email(self, state: SupportState) -> SupportState:
        """Classify the incoming email."""
        email = state["email"]
        email_data = {"sender": email.sender, "subject": email.subject, "body": email.body}

        classification = self.classifier.classify(email_data)

        state["category"] = classification.category
        state["priority"] = classification.priority
        state["confidence"] = classification.confidence
        state["should_process"] = self.classifier.should_process(classification)
        state["revision_count"] = 0
        state["max_revisions"] = self.max_revisions
        
        # Initialize safety fields
        state["safety_violations"] = []
        state["response_redacted"] = False

        return state

    def check_should_process(self, state: SupportState) -> SupportState:
        """Check if email should be processed."""
        if not state["should_process"]:
            state["status"] = "skipped"
        else:
            state["status"] = "processing"

        return state

    def retrieve_context(self, state: SupportState) -> SupportState:
        """Retrieve relevant context using RAG with metadata filtering and database lookup."""
        email = state["email"]
        category = state["category"]
        
        # Track enhanced queries
        enhanced_queries = {}

        # Check database first for billing/membership queries
        if not getattr(email, "sender_verified", False) and self.database_agent.should_check_database(category, email.body):
            # The From header was not authenticated (no DMARC/DKIM/SPF pass for that domain),
            # so it could be forged. Do not look the address up; the reply asks the customer
            # to write from their account address instead.
            print(f"[Workflow] Sender {email.sender} not authenticated; skipping account lookup")
        elif self.database_agent.should_check_database(category, email.body):
            print(f"\n[Workflow] Category '{category}' requires database check")
            account = self.database_agent.get_customer_by_email(email.sender)
            
            if account:
                # Use database information as context
                db_context = self.database_agent.format_account_context(account)
                state["rag_context"] = db_context
                state["rag_sources"] = [{
                    "source": "Customer Database",
                    "type": "database",
                    "customer_id": account.customer_id
                }]
                state["enhanced_queries"] = {"database": "Used customer database"}
                print(f"[Workflow] Using database context for response")
                return state
            else:
                print(f"[Workflow] Customer not found in database, falling back to documentation")

        # Every category that reaches this node is answered from retrieved documentation.
        # (Product inquiries used to skip retrieval: a reply was generated with no context
        # and then passed off as "context" for a second generation.)
        # Use parallel retrieval for subject and body separately (faster)
        if self.use_parallel:
            tasks = [
                {
                    "func": self.response_agent.retrieve_context,
                    "args": (email.subject,),
                    "kwargs": {"k": 1, "category": category, "email_subject": email.subject},
                },
                {
                    "func": self.response_agent.retrieve_context,
                    "args": (email.body,),
                    "kwargs": {"k": 1, "category": category, "email_subject": email.subject},
                },
            ]
            results = self.parallel_executor.run_parallel(tasks)
            
            # Extract query info
            if results[0]:
                enhanced_queries["subject"] = results[0][0].get("query_info", {})
            if results[1]:
                enhanced_queries["body"] = results[1][0].get("query_info", {})
            
            # Combine results
            docs = results[0] + results[1]
            # Remove duplicates by content
            seen = set()
            unique_docs = []
            for doc in docs:
                if doc["content"] not in seen:
                    seen.add(doc["content"])
                    unique_docs.append(doc)
            docs = unique_docs[:2]  # Keep top 2
        else:
            docs = self.response_agent.retrieve_context(
                email.subject + " " + email.body,
                k=2,
                category=category,
                email_subject=email.subject
            )
            
            # Extract query info
            if docs:
                enhanced_queries["combined"] = docs[0].get("query_info", {})

        if docs:
            context = "\n\n".join([doc["content"] for doc in docs])
            state["rag_context"] = context
            state["rag_sources"] = docs
        else:
            state["rag_context"] = ""
            state["rag_sources"] = []
        
        # Store enhanced queries in state
        state["enhanced_queries"] = enhanced_queries

        return state

    def _extract_feedback(self, email_body: str, category: str) -> str:
        """Extract the core feedback or feature request from email body using LLM."""
        llm = load_llm(temperature=0.3, max_tokens=200)

        prompt = f"""Extract ONLY the feedback or feature request from this email. Remove greetings, salutations, personal anecdotes, and closing statements. Return just the core feedback or feature suggestion in 1-3 concise sentences.

Category: {category}
Email Body:
{email_body}

Extracted feedback/feature:"""

        try:
            raw_response = llm.invoke(prompt)

            if hasattr(raw_response, "content"):
                extracted = raw_response.content.strip()
            else:
                extracted = str(raw_response).strip()

            # Clean up any artifacts
            extracted = extracted.replace("Extracted feedback/feature:", "").strip()
            extracted = extracted.replace("Feedback:", "").strip()
            extracted = extracted.replace("Feature:", "").strip()

            # Remove quotes if wrapped
            if extracted.startswith('"') and extracted.endswith('"'):
                extracted = extracted[1:-1]

            return extracted
        except Exception as e:
            print(f"Error extracting feedback: {e}")
            # Fallback to first few sentences
            sentences = email_body.split(".")[:3]
            return ". ".join(s.strip() for s in sentences if s.strip()) + "."

    def _extract_name(self, sender_email: str, email_body: str) -> str:
        """Extract name from email sender address or email body."""
        # Try to extract from email body signature first
        lines = email_body.split("\n")
        for line in reversed(lines[-5:]):  # Check last 5 lines
            line = line.strip()
            if line and not line.startswith(("Best", "Thanks", "Regards", "Sincerely", "-")):
                # Simple check for name-like pattern
                if len(line.split()) <= 3 and not "@" in line:
                    return line

        # Fallback to extracting from email address
        name_part = sender_email.split("@")[0]
        # Convert snake_case or camelCase to readable
        name_part = name_part.replace(".", " ").replace("_", " ").replace("-", " ")
        name_part = " ".join(word.capitalize() for word in name_part.split())

        return name_part if name_part else "Customer"

    def save_feedback(self, state: SupportState) -> SupportState:
        """Save feedback or feature requests to log file with extracted content."""
        from pathlib import Path
        from datetime import datetime

        email = state["email"]
        category = state["category"]

        feedback_dir = Path("feedback_logs")
        feedback_dir.mkdir(exist_ok=True)

        # Use single log file that gets appended to
        log_file = feedback_dir / f"{category}_log.txt"

        # Extract name and feedback
        name = self._extract_name(email.sender, email.body)
        feedback = self._extract_feedback(email.body, category)
        date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Format log entry: Name, Date, Feedback
        log_entry = f"{name} | {date} | {feedback}\n"

        # Append to log file
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(log_entry)

        email_data = {"sender": email.sender, "subject": email.subject, "body": email.body}

        response = self.response_agent.generate_response(
            email_data=email_data, category=category, context=None
        )

        final_response = self.response_agent.add_signature(response)
        state["draft_response"] = final_response
        state["final_response"] = final_response
        state["qa_approved"] = True
        state["qa_score"] = 10.0
        state["status"] = "completed_approved"
        state["feedback_saved"] = True
        state["feedback_file"] = str(log_file)
        state["feedback_entry"] = f"{name} | {feedback[:100]}..."

        return state

    def generate_response(self, state: SupportState) -> SupportState:
        """Generate email response (with caching support).

        A second or later pass through this node is a revision: it is counted here (a
        LangGraph router cannot update state) and the QA feedback is fed back in.
        """
        email = state["email"]
        category = state["category"]
        revision_feedback = None
        if state.get("draft_response"):
            state["revision_count"] = state.get("revision_count", 0) + 1
            revision_feedback = self._format_revision_feedback(state)
        revision_count = state.get("revision_count", 0)

        # Check cache first (only for first attempt, not revisions). Replies built from a
        # customer's own account data are never served from the cache: a fuzzy match could
        # hand one customer's billing details to another.
        if revision_count == 0 and self.use_cache and not self._uses_customer_data(state):
            cached = self.response_cache.get(
                email_subject=email.subject,
                email_body=email.body,
                category=category,
                use_fuzzy=True,
            )

            if cached and cached.get("qa_score", 0) >= 7.0:
                # Use cached response
                final_response = cached["response"]
                state["draft_response"] = final_response
                state["qa_score"] = cached["qa_score"]
                state["qa_approved"] = True
                return state

        email_data = {"sender": email.sender, "subject": email.subject, "body": email.body}

        # Use RAG context if available
        context = state.get("rag_context", None)

        # Generate response
        response = self.response_agent.generate_response(
            email_data=email_data, category=category, context=context,
            revision_feedback=revision_feedback,
        )

        final_response = self.response_agent.add_signature(response)
        state["draft_response"] = final_response

        return state

    @staticmethod
    def _format_revision_feedback(state: SupportState) -> str:
        lines = [f"Previous draft:\n{state.get('draft_response', '')}"]
        if state.get("review_action") == "rewrite" and state.get("reviewer_notes"):
            lines.append(f"A support agent reviewed this draft. Follow their instructions:\n"
                         f"{state['reviewer_notes']}")
        lines.append("Issues:")
        lines += [f"- {issue}" for issue in state.get("qa_issues") or []] or ["- (none listed)"]
        lines.append("Suggestions:")
        lines += [f"- {tip}" for tip in state.get("qa_suggestions") or []] or ["- (none listed)"]
        return "\n".join(lines)

    def quality_check(self, state: SupportState) -> SupportState:
        """Perform comprehensive quality and safety check."""
        email = state["email"]
        email_data = {"sender": email.sender, "subject": email.subject, "body": email.body}
        # A rewritten draft is judged on its own; an earlier block does not carry over.
        state["status"] = "processing"
        state["error_message"] = ""

        quick_result = self.qa_agent.quick_check(state["draft_response"])

        # Full QA review with integrated safety checks
        qa_result, redacted_response = self.qa_agent.review(
            original_email=email_data,
            generated_response=state["draft_response"],
            category=state["category"],
            priority=state["priority"],
            context=state.get("rag_context", ""),
        )

        # Store QA results
        state["qa_approved"] = qa_result.approved
        state["qa_score"] = qa_result.quality_score
        state["qa_issues"] = qa_result.issues
        state["qa_suggestions"] = qa_result.suggestions
        
        # Store safety results (integrated from guardrails)
        state["safety_violations"] = qa_result.safety_violations
        state["response_redacted"] = qa_result.requires_redaction
        
        # If response was redacted, use the redacted version
        if redacted_response:
            state["draft_response"] = redacted_response
        
        # If response should be blocked, flag for manual review
        if qa_result.should_block:
            state["status"] = "requires_manual_review"
            state["error_message"] = "Response blocked by safety checks"
            state["qa_approved"] = False

        return state

    def review_gate(self, state: SupportState) -> SupportState:
        """Decide whether a person must approve the draft before it is sent."""
        state["review_reasons"] = review_reasons(state, self.approval_mode)
        return state

    def human_review(self, state: SupportState) -> SupportState:
        """Pause until a reviewer decides, then apply the decision.

        LangGraph re-runs this node from the top when the run resumes, so everything before
        ``interrupt()`` must be safe to repeat (the queue insert is INSERT OR IGNORE).
        """
        email = state["email"]
        review_round = state.get("review_round", 0)
        if self.review_store is not None:
            self.review_store.enqueue(
                email.id, review_round,
                sender=email.sender, subject=email.subject, body=email.body,
                category=state.get("category", ""), priority=state.get("priority", ""),
                qa_score=state.get("qa_score", 0.0), qa_issues=state.get("qa_issues") or [],
                reasons=state.get("review_reasons") or [], draft=state.get("draft_response", ""),
                context_sources=[self._source_label(s) for s in state.get("rag_sources") or []],
            )

        decision = interrupt({
            "email_id": email.id,
            "round": review_round,
            "draft": state.get("draft_response", ""),
            "reasons": state.get("review_reasons") or [],
        })

        action = validate_decision(decision)
        state["review_round"] = review_round + 1
        state["review_action"] = action
        state["reviewer"] = decision.get("reviewer") or "unknown"
        state["reviewer_notes"] = (decision.get("notes") or "").strip()
        if action == "approve":
            state["final_response"] = state["draft_response"]
        elif action == "edit":
            state["final_response"] = decision["text"].strip()
        return state

    def send_reply(self, state: SupportState) -> SupportState:
        """Send the approved reply exactly once (see utils/sent_ledger.py)."""
        body = state.get("final_response") or state.get("draft_response", "")
        state["final_response"] = body
        if self.deliver is None:
            state["delivery"] = "dry_run"
            state["status"] = "completed_approved"
            return state

        outcome = self.deliver(state["email"], body)
        state["delivery"] = outcome
        if outcome in ("sent", "already_sent"):
            state["status"] = "sent"
        elif outcome == "failed":
            # Raising keeps the checkpoint before this node, so the next run retries the send.
            raise SendFailed(f"Gmail rejected the reply to {state['email'].id}")
        else:  # in_doubt: it may have gone out; a person checks the thread, nothing is resent
            state["status"] = "requires_manual_review"
            state["error_message"] = "Reply may or may not have been sent; check the thread"
        return state

    def finalize_response(self, state: SupportState) -> SupportState:
        """Finalize the workflow."""
        if state["status"] == "skipped":
            state["final_response"] = ""
            state["status"] = "completed_skipped"
        elif state.get("review_action") == "escalate" and state["status"] not in ("sent", "completed_approved"):
            # The reviewer is answering this one themselves.
            state["final_response"] = ""
            state["status"] = "escalated"
        elif state["status"] in ("sent", "completed_approved") and not state.get("feedback_saved"):
            # Cache replies QA approved word for word. Only documentation-grounded replies are
            # cacheable; personalized replies (customer database context) never are.
            if (self.use_cache and state.get("qa_approved") and state.get("revision_count", 0) == 0
                    and state.get("review_action") in (None, "", "approve")
                    and not self._uses_customer_data(state)):
                email = state["email"]
                self.response_cache.set(
                    email_subject=email.subject,
                    email_body=email.body,
                    category=state["category"],
                    response=state["final_response"],
                    qa_score=state.get("qa_score", 0),
                    metadata={
                        "priority": state.get("priority", "medium"),
                        "confidence": state.get("confidence", 0),
                    },
                )

        return state

    @staticmethod
    def _source_label(source) -> str:
        if not isinstance(source, dict):
            return str(source)
        if source.get("type") == "database":
            return f"Customer database ({source.get('customer_id', '?')})"
        meta = source.get("metadata") or {}
        return meta.get("source") or source.get("source") or (source.get("content", "")[:60] + "...")

    @staticmethod
    def _uses_customer_data(state: SupportState) -> bool:
        """True if the reply was (or will be) built from a customer's account record."""
        return any(
            isinstance(src, dict) and src.get("type") == "database"
            for src in state.get("rag_sources") or []
        )

    # Routing functions

    def route_after_classification(self, state: SupportState) -> str:
        """Route after classification based on category."""
        category = state.get("category", "")

        if category in ["feedback", "feature_request"]:
            return "feedback"
        elif state["should_process"]:
            return "process"
        else:
            return "skip"
    

    def route_after_gate(self, state: SupportState) -> str:
        return "review" if state.get("review_reasons") else "send"

    def route_after_human(self, state: SupportState) -> str:
        return {"approve": "send", "edit": "send"}.get(state.get("review_action"), state.get("review_action"))

    def route_after_qa(self, state: SupportState) -> str:
        """Route after QA based on approval and revision count."""
        if state["qa_approved"]:
            return "approved"

        # Responses blocked by safety checks go to a human, never to a rewrite.
        if state.get("status") == "requires_manual_review":
            return "reject"

        # Routers must not mutate state (LangGraph discards it); generate_response
        # increments revision_count when it produces a revision.
        if state.get("revision_count", 0) < state.get("max_revisions", 0):
            return "revise"
        return "reject"

    # Main execution

    @staticmethod
    def _config(email_id: str) -> dict:
        return {"configurable": {"thread_id": f"email-{email_id}"}}

    def _paused_for_review(self, snapshot) -> bool:
        return any(getattr(task, "interrupts", None) for task in snapshot.tasks)

    def _run(self, graph_input, email_id: str) -> SupportState:
        """Run (or continue) the graph for one email and describe where it stopped."""
        config = self._config(email_id)
        # Shows up on the LangSmith trace when tracing is on, so runs can be found by email.
        traced = {**config, "run_name": "support_email",
                  "metadata": {"email_id": email_id, "approval_mode": self.approval_mode}}
        try:
            self.graph.invoke(graph_input, traced)
        except SendFailed as e:
            values = dict(self.graph.get_state(config).values)
            values.update(status="send_failed", error_message=str(e), delivery="failed")
            return values
        snapshot = self.graph.get_state(config)
        values = dict(snapshot.values)
        if self._paused_for_review(snapshot):
            values["status"] = "awaiting_approval"
        return values

    def process_email(self, email: Email) -> SupportState:
        """
        Process a single email through the workflow.

        Calling it again for the same email does not start over: a run waiting for a reviewer
        stays waiting, a finished run returns its result, and a run that stopped on an error
        or a rejected send continues from the step that failed.

        Args:
            email: Email object to process

        Returns:
            State after processing. ``status`` is one of: completed_skipped, awaiting_approval,
            sent, completed_approved (no mailbox configured), escalated, send_failed,
            requires_manual_review, error.
        """
        initial_state = SupportState(
            email=email,
            category="",
            priority="",
            confidence=0.0,
            should_process=False,
            rag_context="",
            rag_sources=[],
            draft_response="",
            final_response="",
            qa_approved=False,
            qa_score=0.0,
            qa_issues=[],
            qa_suggestions=[],
            revision_count=0,
            max_revisions=self.max_revisions,
            status="",
            error_message="",
            review_reasons=[],
            review_round=0,
            review_action="",
        )

        try:
            snapshot = self.graph.get_state(self._config(email.id))
            if snapshot.values and self._paused_for_review(snapshot):
                return {**snapshot.values, "status": "awaiting_approval"}
            if snapshot.next:   # stopped part-way (error or rejected send): continue
                return self._run(None, email.id)
            if snapshot.values:  # already finished
                return dict(snapshot.values)
            return self._run(initial_state, email.id)
        except Exception as e:
            import traceback

            traceback.print_exc()
            initial_state["status"] = "error"
            initial_state["error_message"] = str(e)
            return initial_state

    def resume(self, email_id: str, decision: dict) -> SupportState:
        """Apply a reviewer's decision to a run waiting in human review."""
        validate_decision(decision)
        snapshot = self.graph.get_state(self._config(email_id))
        if not self._paused_for_review(snapshot):
            raise LookupError(f"No reply for {email_id} is waiting for review")
        return self._run(Command(resume=decision), email_id)


def validate_decision(decision) -> str:
    """Check a reviewer decision: {"action": ..., "text"?: ..., "notes"?: ..., "reviewer"?: ...}."""
    if not isinstance(decision, dict) or decision.get("action") not in REVIEW_ACTIONS:
        raise ValueError(f"decision action must be one of {REVIEW_ACTIONS}")
    action = decision["action"]
    if action == "edit" and not (decision.get("text") or "").strip():
        raise ValueError("an edit needs the new reply text")
    if action == "rewrite" and not (decision.get("notes") or "").strip():
        raise ValueError("a rewrite needs instructions for the model")
    return action
