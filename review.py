"""Review replies that are waiting for approval.

    python review.py                       walk through the queue interactively
    python review.py list                  list waiting replies
    python review.py show <email_id>       show one reply, why it is waiting, and its sources
    python review.py approve <email_id>
    python review.py edit <email_id> --file reply.txt
    python review.py rewrite <email_id> --notes "Mention the offline mode setting"
    python review.py escalate <email_id> --notes "Outage, I'll call them"
    python review.py history [<email_id>]  past decisions
    python review.py stats                 how often drafts are approved unchanged, edited, ...

Add --mock to work on the sample-email demo instead of the Gmail inbox, and
--reviewer NAME to record who decided (defaults to $REVIEWER or your login name).
"""

import argparse
import getpass
import os
import sys
import textwrap

from dotenv import load_dotenv

load_dotenv()

from utils.review_store import ReviewItem, ReviewStore, StaleDecision  # noqa: E402
from utils.state_paths import state_dir  # noqa: E402

RULE = "-" * 78


def _store(mock: bool) -> ReviewStore:
    return ReviewStore(os.path.join(state_dir(mock), "reviews.sqlite3"))


_runtime = None


def _reviews(mock: bool):
    """Load the full workflow only when a decision has to resume a run."""
    global _runtime
    if _runtime is None:
        print("Loading the workflow...")
        from workflows.runtime import build_runtime
        _runtime = build_runtime(mock=mock)
    return _runtime.reviews


def show(item: ReviewItem) -> None:
    print(RULE)
    print(f"Email {item.email_id}  (review round {item.round + 1}, queued {item.created_at})")
    print(f"From: {item.sender}\nSubject: {item.subject}")
    print(f"Category: {item.category} | Priority: {item.priority} | QA score: {item.qa_score:.1f}/10")
    print("\nWaiting because:")
    for reason in item.reasons:
        print(f"  - {reason}")
    if item.qa_issues:
        print("QA issues:")
        for issue in item.qa_issues:
            print(f"  - {issue}")
    if item.context_sources:
        print("Answered from: " + "; ".join(item.context_sources))
    print(f"\nCustomer wrote:\n{textwrap.indent(item.body.strip(), '  | ')}")
    print(f"\nDraft reply:\n{textwrap.indent(item.draft.strip(), '  > ')}")
    print(RULE)


def read_multiline(prompt: str) -> str:
    print(f"{prompt} (finish with a line containing only '.')")
    lines = []
    while True:
        line = input()
        if line.strip() == ".":
            return "\n".join(lines)
        lines.append(line)


def decide(args, email_id: str, action: str, text: str = "", notes: str = "") -> None:
    try:
        result = _reviews(args.mock).decide(email_id, action, reviewer=args.reviewer, text=text, notes=notes)
    except StaleDecision as e:
        print(f"Not applied: {e}")
        return
    except ValueError as e:
        print(f"Not applied: {e}")
        return
    status = result.get("status")
    print({
        "sent": "Sent.",
        "awaiting_approval": "New draft written; it is back in the queue.",
        "escalated": "Marked for a person to answer; nothing was sent.",
        "send_failed": "Gmail rejected the reply; it will be retried on the next run.",
        "requires_manual_review": "The send may not have completed; check the thread in Gmail.",
    }.get(status, f"Done ({status})."))


def interactive(args) -> None:
    store = _store(args.mock)
    queue = store.pending()
    if not queue:
        print("Nothing is waiting for review.")
        return
    print(f"{len(queue)} repl{'y is' if len(queue) == 1 else 'ies are'} waiting.\n")
    for item in queue:
        show(item)
        while True:
            choice = input("[a]pprove  [e]dit  [r]ewrite  [x] escalate  [s]kip  [q]uit > ").strip().lower()
            if choice == "a":
                decide(args, item.email_id, "approve")
            elif choice == "e":
                decide(args, item.email_id, "edit", text=read_multiline("Type the reply to send"))
            elif choice == "r":
                decide(args, item.email_id, "rewrite", notes=input("What should the new draft do differently? "))
            elif choice == "x":
                decide(args, item.email_id, "escalate", notes=input("Note for the record (optional): "))
            elif choice == "s":
                pass
            elif choice == "q":
                return
            else:
                continue
            break
    remaining = len(store.pending())
    if remaining:
        print(f"\n{remaining} repl{'y is' if remaining == 1 else 'ies are'} still waiting "
              "(rewrites come back as new drafts).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", nargs="?", default="interactive",
                        choices=["interactive", "list", "show", "approve", "edit", "rewrite",
                                 "escalate", "history", "stats"])
    parser.add_argument("email_id", nargs="?")
    parser.add_argument("--file", help="reply text for 'edit'")
    parser.add_argument("--notes", default="", help="instructions for 'rewrite', or a note for 'escalate'")
    parser.add_argument("--mock", action="store_true", help="use the sample-email demo state")
    parser.add_argument("--reviewer", default=os.getenv("REVIEWER") or getpass.getuser())
    args = parser.parse_args()

    needs_id = {"show", "approve", "edit", "rewrite", "escalate"}
    if args.command in needs_id and not args.email_id:
        parser.error(f"'{args.command}' needs an email id (see: python review.py list)")

    store = _store(args.mock)
    if args.command == "interactive":
        interactive(args)
    elif args.command == "list":
        items = store.pending()
        if not items:
            print("Nothing is waiting for review.")
        for item in items:
            print(f"{item.email_id:<20} {item.category:<18} {item.qa_score:>4.1f}  "
                  f"{item.sender:<28} {item.subject[:40]}")
            print(f"{'':<20} why: {'; '.join(item.reasons)}")
    elif args.command == "show":
        item = store.get(args.email_id)
        show(item) if item else print(f"No review for {args.email_id}")
    elif args.command == "approve":
        decide(args, args.email_id, "approve")
    elif args.command == "edit":
        text = open(args.file, encoding="utf-8").read() if args.file else read_multiline("Type the reply to send")
        decide(args, args.email_id, "edit", text=text)
    elif args.command in ("rewrite", "escalate"):
        decide(args, args.email_id, args.command, notes=args.notes)
    elif args.command == "history":
        for d in store.decisions(args.email_id):
            print(f"{d['decided_at']}  {d['email_id']:<20} round {d['round'] + 1}  {d['action']:<9} "
                  f"by {d['reviewer']:<12} -> {d['outcome']}" + (f"  ({d['notes']})" if d["notes"] else ""))
    elif args.command == "stats":
        s = store.stats()
        print(f"Waiting: {s['pending']}   Decisions: {s['decisions']}")
        for action, n in sorted(s["by_action"].items()):
            print(f"  {action:<9} {n}")
        if s["approved_unchanged_rate"] is not None:
            print(f"Approved unchanged: {s['approved_unchanged_rate']:.0%}  "
                  "(low means the drafts need work: see which reasons and categories get edited)")
        if s["median_minutes_to_decision"] is not None:
            print(f"Median time to decision: {s['median_minutes_to_decision']:.1f} min")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
