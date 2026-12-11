"""Test setup: run the real LangGraph workflow and QA agent with no LLM, Gmail or vector store.

Heavy or networked modules (Groq/Instructor clients, Gmail API, ChromaDB, sentence-transformers)
are replaced by small stubs *before* anything is imported, so the tests run offline in seconds.
"""

import sys
import types
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _package(name: str) -> types.ModuleType:
    """Register a package without running its __init__ (which imports everything)."""
    mod = types.ModuleType(name)
    mod.__path__ = [str(ROOT / name)]
    sys.modules[name] = mod
    return mod


def _module(name: str, **attrs) -> types.ModuleType:
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    sys.modules[name] = mod
    return mod


@dataclass
class Email:
    id: str
    sender: str
    subject: str
    body: str
    received_at: datetime = datetime(2026, 1, 1)
    thread_id: str = None
    sender_verified: bool = False


def _no_llm(*args, **kwargs):
    raise RuntimeError("LLM disabled in tests")


_package("utils")
_package("agents")
_module("utils.email_handler", Email=Email, GmailHandler=object)
_module("utils.instructor_llm", get_structured_response=_no_llm)
_module("utils.unified_llm_loader", load_llm=_no_llm)
_module("agents.classifier", EmailClassifierAgent=object, EmailClassification=object)
_module("agents.response_agent", ResponseAgent=object)
_module("agents.database_agent", DatabaseAgent=object, get_database_agent=_no_llm)
