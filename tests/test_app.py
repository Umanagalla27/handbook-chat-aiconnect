import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.retrieval import HandbookIndex, tokenize
from eval.run import evaluate

HEADERS = {"accept": "application/json, text/event-stream", "host": "localhost:8000"}


@pytest.fixture(scope="module")
def client():
    with TestClient(main.app) as test_client:
        yield test_client


def rpc(client, method, params=None, **headers):
    body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}
    return client.post("/api/mcp", json=body, headers={**HEADERS, **headers})


def test_tokens_of_one_word_family_match():
    assert len({tokenize(word)[0] for word in ("claim", "claims", "claimed", "claiming")}) == 1


def test_an_empty_or_unrelated_query_finds_nothing():
    assert main.INDEX.search("") == []
    assert main.INDEX.search("quantum chromodynamics lecture") == []


def test_an_empty_handbook_is_an_error():
    with pytest.raises(ValueError):
        HandbookIndex([])


def test_retrieval_does_not_regress():
    result = evaluate("questions")
    assert result["hit_at_3"] >= 0.95
    assert result["out_of_scope_empty"] >= 0.75


def test_mcp_lists_read_only_tools(client):
    tools = {tool["name"]: tool for tool in rpc(client, "tools/list").json()["result"]["tools"]}
    assert set(tools) == {"search_handbook", "list_topics"}
    assert all(tool["annotations"]["readOnlyHint"] for tool in tools.values())


def test_mcp_search_returns_the_section(client):
    call = {"name": "search_handbook", "arguments": {"query": "notice period after probation"}}
    result = rpc(client, "tools/call", call).json()["result"]
    assert "60 days" in result["content"][0]["text"]


def test_mcp_refuses_another_origin(client):
    assert rpc(client, "tools/list", origin="https://evil.example").status_code == 403


def test_the_page_carries_the_site_key(monkeypatch):
    monkeypatch.setenv("TENSORPASS_SITE_KEY", "tpk_test-1")
    assert 'data-site-key="tpk_test-1"' in main.render_page()
    monkeypatch.setenv("TENSORPASS_SITE_KEY", 'tpk_"><script>')
    with pytest.raises(RuntimeError):
        main.render_page()


def test_page_and_health(client):
    assert "<aiconnect-chat" in client.get("/").text
    assert client.get("/health").json()["status"] == "ok"
