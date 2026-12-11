"""Where the system keeps its local state (no heavy imports, so tools can use it cheaply)."""

import os


def state_dir(mock: bool) -> str:
    """``cache/`` for the Gmail inbox, ``cache/demo/`` for the sample emails."""
    return os.path.join("cache", "demo") if mock else "cache"
