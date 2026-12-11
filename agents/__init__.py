"""AI Agents for customer support automation.

Exports are loaded on first use, so importing one light module (e.g. agents.qa_agent) does not pull
in every model client.
"""

from importlib import import_module

_EXPORTS = {
    "EmailClassifierAgent": "agents.classifier",
    "EmailClassification": "agents.classifier",
    "ResponseAgent": "agents.response_agent",
    "QAAgent": "agents.qa_agent",
    "QAResult": "agents.qa_agent",
    "DatabaseAgent": "agents.database_agent",
    "get_database_agent": "agents.database_agent",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(import_module(_EXPORTS[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
