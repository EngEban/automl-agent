"""Check docs/API.md covers every registered API route (DOC-03).

Imports the FastAPI app, enumerates its /api routes, and verifies
each ``METHOD /api/path`` appears in docs/API.md. Path parameters
are normalized to ``{...}`` on both sides so parameter naming does
not cause false positives. Exit 1 lists undocumented routes.

Usage: python scripts/check_api_docs.py
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

os.environ.setdefault("MELYRON_TEST_CONFIG", "1")
os.environ.setdefault("ENVIRONMENT", "test")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

REPO = Path(__file__).resolve().parents[2]
API_DOC = REPO / "docs" / "API.md"
_PARAM = re.compile(r"\{[^}]+\}")
_DOC_ROUTE = re.compile(
    r"`(GET|POST|PUT|PATCH|DELETE)(?: or (?:GET|POST|PUT|PATCH|DELETE))? (/api[^`\s]*)`"
)


def _normalize(path: str) -> str:
    path = _PARAM.sub("{}", path.rstrip("/")) or "/"
    return path


def registered_routes() -> set[tuple[str, str]]:
    from app.main import app

    routes: set[tuple[str, str]] = set()
    # The OpenAPI schema is the authoritative route list (the /api/v1
    # alias mount is excluded from the schema by design).
    for path, operations in app.openapi().get("paths", {}).items():
        if not path.startswith("/api/"):
            continue
        for method in operations:
            if method.upper() in {"HEAD", "OPTIONS"}:
                continue
            routes.add((method.upper(), _normalize(path)))
    return routes


def documented_routes() -> set[tuple[str, str]]:
    text = API_DOC.read_text(encoding="utf-8")
    documented: set[tuple[str, str]] = set()
    for match in _DOC_ROUTE.finditer(text):
        documented.add((match.group(1), _normalize(match.group(2))))
        # "GET or POST /api/..." documents both methods.
        full = match.group(0)
        if " or " in full:
            second = full.split(" or ", 1)[1].split(" ", 1)[0]
            documented.add((second, _normalize(match.group(2))))
    return documented


def main() -> int:
    registered = registered_routes()
    documented = documented_routes()
    missing = sorted(registered - documented)
    print(f"registered /api routes: {len(registered)}")
    print(f"documented routes:      {len(documented & registered)}")
    if missing:
        print("Undocumented routes:")
        for method, path in missing:
            print(f"  {method} {path}")
        return 1
    print("docs/API.md covers every registered route.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
