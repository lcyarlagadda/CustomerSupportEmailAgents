"""Review console: approve, edit, rewrite or take over replies waiting for approval.

    streamlit run review_app.py                 Gmail inbox
    streamlit run review_app.py -- --mock       sample-email demo

Runs on localhost only (see .streamlit/config.toml). Anyone who can open it can send email as
the support address, so do not expose it to a network.
"""

import argparse
import getpass
import os

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from utils.review_store import StaleDecision  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--mock", action="store_true")
args, _ = parser.parse_known_args()

st.set_page_config(page_title="Support reply review", layout="wide")


@st.cache_resource(show_spinner="Loading the workflow...")
def runtime(mock: bool):
    from workflows.runtime import build_runtime
    return build_runtime(mock=mock)


rt = runtime(args.mock)
store = rt.store

with st.sidebar:
    st.header("Reviewer")
    reviewer = st.text_input("Your name", value=os.getenv("REVIEWER") or getpass.getuser())
    st.caption("Recorded with every decision.")
    stats = store.stats()
    st.metric("Waiting", stats["pending"])
    st.metric("Decisions", stats["decisions"])
    if stats["approved_unchanged_rate"] is not None:
        st.metric("Approved unchanged", f"{stats['approved_unchanged_rate']:.0%}")
    if stats["median_minutes_to_decision"] is not None:
        st.metric("Median time to decision", f"{stats['median_minutes_to_decision']:.1f} min")
    st.caption("Mode: " + ("sample emails" if args.mock else "Gmail") + f" · approval: {rt.workflow.approval_mode}")

if "flash" in st.session_state:
    st.success(st.session_state.pop("flash"))

queue = store.pending()
st.title("Replies waiting for approval")
if not queue:
    st.info("Nothing is waiting. New drafts appear here when main.py holds a reply for review.")
    if st.button("Refresh"):
        st.rerun()
    st.stop()

labels = {f"{i.subject[:60]} — {i.sender} ({i.category})": i for i in queue}
item = labels[st.selectbox(f"{len(queue)} waiting", list(labels))]

left, right = st.columns([1, 1])
with left:
    st.subheader("Customer email")
    st.caption(f"From {item.sender} · {item.category} · priority {item.priority} · queued {item.created_at}")
    st.markdown(f"**{item.subject}**")
    st.text(item.body)
    st.subheader("Why it is waiting")
    for reason in item.reasons:
        st.warning(reason)
    if item.qa_issues:
        st.markdown("**QA issues**")
        for issue in item.qa_issues:
            st.markdown(f"- {issue}")
    st.caption(f"QA score {item.qa_score:.1f}/10 · review round {item.round + 1}")
    if item.context_sources:
        st.markdown("**Answered from**")
        for src in item.context_sources:
            st.markdown(f"- {src}")

with right:
    st.subheader("Draft reply")
    key = f"{item.email_id}:{item.round}"
    text = st.text_area("Edit before sending if needed", value=item.draft, height=360, key=f"text:{key}")
    notes = st.text_input("Notes (required for a rewrite; optional for escalate)", key=f"notes:{key}")

    def apply(action: str, **kw):
        if not reviewer.strip():
            st.error("Enter your name first.")
            return
        try:
            result = rt.reviews.decide(item.email_id, action, reviewer=reviewer.strip(), **kw)
        except (StaleDecision, ValueError) as e:
            st.error(f"Not applied: {e}")
            return
        st.session_state["flash"] = {
            "sent": f"Reply to {item.sender} sent.",
            "awaiting_approval": "New draft written; it is back in the queue.",
            "escalated": "Marked for a person to answer; nothing was sent.",
            "send_failed": "Gmail rejected the reply; it will be retried on the next run.",
        }.get(result.get("status"), f"Done: {result.get('status')}")
        st.rerun()

    edited = text.strip() != item.draft.strip()
    c1, c2, c3 = st.columns(3)
    if c1.button("Send edited reply" if edited else "Approve and send", type="primary", use_container_width=True):
        apply("edit", text=text) if edited else apply("approve")
    if c2.button("Ask for a rewrite", use_container_width=True):
        apply("rewrite", notes=notes)
    if c3.button("I'll answer myself", use_container_width=True):
        apply("escalate", notes=notes)

history = store.decisions(item.email_id)
if history:
    with st.expander("Earlier decisions on this email"):
        for d in history:
            st.markdown(f"- {d['decided_at']} · **{d['action']}** by {d['reviewer']} → {d['outcome']}"
                        + (f" — {d['notes']}" if d["notes"] else ""))
