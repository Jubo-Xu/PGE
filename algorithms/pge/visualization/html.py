"""The web app: one self-contained HTML file per trace.

``write_html(trace, path)`` inlines the ``app/`` template, style, script, the
vendored three.js r146 (MIT) and the trace JSON; the page opens offline and can
load another trace JSON itself.
"""

from __future__ import annotations

import html
import os
from pathlib import Path

from .trace import Trace

APP_DIR = Path(__file__).resolve().parent / "app"
VENDOR_FILES = ("three.min.js", "OrbitControls.js")


def _read(path: Path) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


def _escape_script(text: str) -> str:
    """Make text safe inside a <script> element (no early close)."""
    return text.replace("</script", "<\\/script").replace("<!--", "<\\!--")


def render_html(trace: Trace, title: str | None = None) -> str:
    """The complete HTML document for a trace."""
    template = _read(APP_DIR / "index.html")
    title = title or f"PGE growth: {trace.data.get('name') or 'trace'}"
    parts = {
        "__TITLE__": html.escape(title),
        "/*__CSS__*/": _read(APP_DIR / "style.css").replace("</style", "<\\/style"),
        "/*__THREE__*/": _escape_script(_read(APP_DIR / "vendor" / "three.min.js")),
        "/*__ORBIT__*/": _escape_script(_read(APP_DIR / "vendor" / "OrbitControls.js")),
        "/*__APP__*/": _escape_script(_read(APP_DIR / "app.js")),
        "__TRACE_JSON__": _escape_script(trace.to_json()),
    }
    for key, value in parts.items():
        if key not in template:
            raise RuntimeError(f"template lacks placeholder {key}")
        template = template.replace(key, value, 1)
    return template


def write_html(trace: Trace, path: str | os.PathLike, title: str | None = None) -> Path:
    """Write the viewer for ``trace`` to ``path`` and return it."""
    path = Path(path)
    path.write_text(render_html(trace, title), encoding="utf-8")
    return path
