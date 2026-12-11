"""Static checks on the reply prompts.

The prompts are read as text so the test does not need the LLM stack installed.
"""
import re
from pathlib import Path

SOURCE = (Path(__file__).resolve().parents[1] / "agents" / "response_agent.py").read_text(encoding="utf-8")

# A support bot cannot know when a person will pick a ticket up, so it must not say.
PROMISED_TIMEFRAME = re.compile(
    r"within\s+\d+\s*(hour|business day|day|minute)s?|in\s+\d+\s*(hour|day)s?|by\s+tomorrow",
    re.IGNORECASE,
)


def test_prompts_do_not_tell_the_model_to_promise_a_timeframe():
    assert not PROMISED_TIMEFRAME.search(SOURCE)


def test_every_answering_prompt_receives_the_context():
    for category in ("technical_support", "product_inquiry", "billing"):
        start = SOURCE.index(f'"{category}": """')
        end = SOURCE.index('""",', start)
        assert "{context}" in SOURCE[start:end], category
