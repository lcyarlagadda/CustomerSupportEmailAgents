"""What a reviewer can do with a paused reply. The CLI (review.py) and the web console
(review_app.py) both go through this class.

Actions:
    approve   send the draft as it is
    edit      send the reviewer's text instead
    rewrite   have the model write a new draft following the reviewer's notes; the new draft
              goes through QA and comes back for review
    escalate  send nothing; a person answers the customer directly
"""

from typing import Callable, List, Optional

from utils.review_store import ReviewItem, ReviewStore, StaleDecision
from workflows.support_workflow import validate_decision


class ReviewService:
    def __init__(self, workflow, store: ReviewStore,
                 on_result: Optional[Callable[[str, dict], None]] = None):
        """``on_result(email_id, result)`` runs after each decision, e.g. to update Gmail labels."""
        self.workflow = workflow
        self.store = store
        self.on_result = on_result

    def pending(self) -> List[ReviewItem]:
        return self.store.pending()

    def get(self, email_id: str) -> Optional[ReviewItem]:
        return self.store.get(email_id)

    def decide(self, email_id: str, action: str, reviewer: str,
               text: str = "", notes: str = "") -> dict:
        decision = {"action": action, "reviewer": reviewer, "text": text, "notes": notes}
        validate_decision(decision)          # reject bad input before claiming the item

        item = self.store.claim(email_id)    # raises StaleDecision if someone got there first
        try:
            result = self.workflow.resume(email_id, decision)
        except LookupError as e:
            # The queue said pending but the run is not paused (e.g. its checkpoint was lost).
            self.store.unclaim(item)
            raise StaleDecision(str(e)) from e
        except Exception:
            self.store.unclaim(item)
            raise

        sent_text = result.get("final_response", "") if action in ("approve", "edit") else ""
        self.store.record(item, reviewer=reviewer, action=action, notes=notes,
                          final_text=sent_text, outcome=result.get("status", ""))
        if self.on_result:
            self.on_result(email_id, result)
        return result
