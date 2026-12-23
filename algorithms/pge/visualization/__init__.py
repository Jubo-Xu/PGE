"""Visualisation of PGE's streaming cluster growth.

``record`` drives a cooperative :class:`pge.Stream` and keeps every event with the
state after it as a :class:`Trace` (JSON); the web app (``html``) and the
matplotlib exporter (``export``) render traces.
"""

from .html import render_html, write_html
from .trace import Trace, record

__all__ = ["Trace", "record", "render_html", "write_html"]

# pge.visualization.export is imported on demand (needs matplotlib and scipy).
