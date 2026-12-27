"""Serves the chat page and the handbook's MCP server at /api/mcp.

No model runs here and no provider key is stored: AI Connect answers on the
visitor's own AI account, and this server only gives that model its tools.
"""

import os
import re
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from mcp.server import MCPServer
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations

from app.retrieval import HandbookIndex, load_sections

ROOT = Path(__file__).resolve().parent.parent
INDEX = HandbookIndex(load_sections(ROOT / "docs"))
READ_ONLY = ToolAnnotations(readOnlyHint=True)

mcp = MCPServer("handbook", version="0.1.0")


def as_dict(section) -> dict:
    return {"id": section.id, "document": section.document, "section": section.title, "text": section.text}


@mcp.tool(annotations=READ_ONLY)
def search_handbook(query: str, limit: int = 3) -> dict:
    """Search the company handbook. Returns the best matching sections with their ids.
    An empty list means the handbook does not cover the question."""
    hits = INDEX.search(query, max(1, min(limit, 5)))
    return {"results": [{**as_dict(hit.section), "score": hit.score} for hit in hits]}


@mcp.tool(annotations=READ_ONLY)
def list_topics() -> dict:
    """List every document and section of the handbook, without their text."""
    topics: dict[str, list[str]] = {}
    for section in INDEX.sections:
        topics.setdefault(section.document, []).append(section.title)
    return {"topics": topics}


def allowed_hosts() -> list[str]:
    """Local hosts, plus the public host names in ALLOWED_HOSTS (comma separated)."""
    extra = [host.strip() for host in os.getenv("ALLOWED_HOSTS", "").split(",") if host.strip()]
    return ["localhost:*", "127.0.0.1:*", *extra]


def render_page() -> str:
    key = os.getenv("TENSORPASS_SITE_KEY", "").strip()
    if key and not re.fullmatch(r"tpk_[A-Za-z0-9_-]+", key):
        raise RuntimeError("TENSORPASS_SITE_KEY must start with tpk_ and hold only letters, digits, - and _")
    page = (ROOT / "app" / "index.html").read_text(encoding="utf-8")
    return page.replace("{{SITE_KEY_ATTRIBUTE}}", f'data-site-key="{key}"' if key else "")


hosts = allowed_hosts()
mcp_app = mcp.streamable_http_app(
    streamable_http_path="/api/mcp",
    stateless_http=True,
    json_response=True,
    transport_security=TransportSecuritySettings(
        allowed_hosts=hosts,
        allowed_origins=[f"{scheme}://{host}" for host in hosts for scheme in ("http", "https")],
    ),
)


@asynccontextmanager
async def lifespan(_: FastAPI):
    async with mcp.session_manager.run():
        yield


app = FastAPI(title="Handbook chat", lifespan=lifespan)
PAGE = render_page()


@app.get("/", response_class=HTMLResponse)
def page() -> str:
    return PAGE


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "sections": len(INDEX.sections)}


app.mount("/", mcp_app)
