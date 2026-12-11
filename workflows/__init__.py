"""LangGraph workflows for customer support automation.

Exports are loaded on first use, so importing one light module (e.g. workflows.review_policy) does not pull
in the agents and their models.
"""

from importlib import import_module

_EXPORTS = {
    "SupportWorkflow": "workflows.support_workflow",
    "SupportState": "workflows.support_workflow",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(import_module(_EXPORTS[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
