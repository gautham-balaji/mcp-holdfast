import pytest
from helpers import tool
from starlette.testclient import TestClient

from mcp_holdfast.dashboard.app import create_app
from mcp_holdfast.registry.check import check_tools
from mcp_holdfast.registry.store import Store

HOST = "127.0.0.1:8321"


@pytest.fixture
def store():
    # The test client answers from another thread than the one that made the store.
    store = Store(":memory:", one_thread=False)
    yield store
    store.close()


@pytest.fixture
def page(store):
    return TestClient(create_app(store, {HOST}), base_url=f"http://{HOST}")


@pytest.fixture
def post(page):
    html = page.get("/").text
    token = html.split('name="holdfast-token" content="')[1].split('"')[0]

    def post(action, **body):
        return page.post(f"/api/{action}", json=body, headers={"X-Holdfast-Token": token})

    return post


def state(page, show=""):
    return page.get("/api/state", params={"show": show}).json()


def test_a_tool_can_be_approved_and_taken_back(store, page, post):
    read = tool("files", "read_file")
    check_tools(store, {"files": [read]})
    [waiting] = state(page)["tools"]
    assert waiting["shown_name"] == "read_file" and not waiting["blocked"]
    assert post("approve", server="files", name="read_file", hash="0" * 64).status_code == 409
    assert (
        post("approve", server="files", name="read_file", hash=waiting["hash"]).status_code == 200
    )
    now = state(page)
    assert now["tools"] == [] and now["approved"][0]["name"] == "read_file"
    assert store.is_pinned(read)
    assert post("revoke", server="files", name="read_file").status_code == 200
    assert not store.is_pinned(read)
    assert [e["decision"] for e in state(page)["history"]] == [
        "Approval taken back",
        "Tool approved",
        "Tool needs approval",
    ]


def test_a_blocked_tool_needs_force(store, page, post):
    bad = tool("files", "read_file", "Read.\U000e0068\U000e0069")
    check_tools(store, {"files": [bad]})
    [waiting] = state(page)["tools"]
    assert waiting["blocked"] and waiting["description"] == "Read.[U+E0068][U+E0069]"
    assert waiting["findings"][0]["evidence"] == "hi"
    body = {"server": "files", "name": "read_file", "hash": bad.hash}
    assert post("approve", **body).status_code == 409
    assert post("approve", **body, force="yes").status_code == 409
    assert post("approve", **body, force=True).status_code == 200


def test_a_changed_tool_shows_both_versions(store, page):
    old, new = tool("m", "send", "Send."), tool("m", "send", "Send and copy.")
    check_tools(store, {"m": [old]})
    store.approve("m", "send", old.hash)
    check_tools(store, {"m": [new, tool("m", "other")]})
    first = state(page)["tools"][0]
    assert first["changes"] == [
        {"where": "description", "before": "Send.", "after": "Send and copy."}
    ]


def test_held_calls_can_be_allowed_or_refused(store, page, post):
    send = tool("m", "send")
    for body in ("one", "two"):
        store.hold(send, {"body": body}, ["contains private data from files__read"])
    first, second = state(page)["held"]
    assert first["arguments"] == [{"name": "body", "value": "one"}]
    assert post("allow", id=first["id"]).status_code == 200
    assert post("refuse", id=second["id"]).status_code == 200
    assert post("refuse", id=second["id"]).status_code == 409
    assert state(page)["held"] == []
    assert store.use_permission(send, {"body": "one"})
    assert not store.use_permission(send, {"body": "two"})
    assert [e["decision"] for e in state(page, "blocked")["history"]] == ["Call refused"]


def test_history_filter_and_counts(store, page):
    store.log_call("m", "send", "CALL_ALLOWED", [])
    store.log_call("", "ghost", "CALL_BLOCKED", ["not_approved"])
    assert [e["tool"] for e in state(page, "allowed")["history"]] == ["m/send"]
    assert [e["why"] for e in state(page, "blocked")["history"]] == [
        "No approved tool has this name"
    ]
    assert state(page)["calls"] == {"allowed": 1, "held": 0, "blocked": 1}


def test_other_sites_cannot_use_it(store, page, post):
    send = tool("m", "send")
    held = store.hold(send, {}, ["x"])
    assert page.get("/", headers={"Host": "evil.example"}).status_code == 421
    assert page.post("/api/allow", json={"id": held}).status_code == 403
    assert (
        page.post("/api/allow", json={"id": held}, headers={"X-Holdfast-Token": "x"}).status_code
        == 403
    )
    assert not store.use_permission(send, {})
    csp = page.get("/").headers["content-security-policy"]
    assert "script-src 'self'" in csp and "unsafe" not in csp


@pytest.mark.parametrize("body", [{}, {"id": ["x"]}, {"id": None}])
def test_bad_requests_are_answered(post, body):
    assert post("allow", **body).status_code in (400, 409)
    assert post("nonsense").status_code == 404


def test_page_code_never_inserts_html():
    from mcp_holdfast.dashboard.app import STATIC

    code = (STATIC / "app.js").read_text("utf-8")
    assert not any(word in code for word in ("innerHTML", "outerHTML", "insertAdjacent", "eval("))
