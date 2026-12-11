"""Utility modules for customer support automation.

Exports are loaded on first use, so importing one light module (e.g. utils.review_store) does not pull
in Gmail, ChromaDB and the embedding model.
"""

from importlib import import_module

_EXPORTS = {
    "validate_config": "utils.config",
    "Email": "utils.email_handler",
    "GmailHandler": "utils.email_handler",
    "VectorStoreManager": "utils.vector_store",
    "retrieve_context": "utils.vector_store",
}

__all__ = list(_EXPORTS)


def __getattr__(name):
    if name in _EXPORTS:
        return getattr(import_module(_EXPORTS[name]), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
