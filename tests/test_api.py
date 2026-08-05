from __future__ import annotations

from fastapi.testclient import TestClient

from evalwatch.api.app import create_app
from evalwatch.config import Settings

PAYLOAD = {
    "app": "shop",
    "version": "v1",
    "model": "medium-chat",
    "prompt": "How long do refunds take?",
    "response": "Refunds are processed within 5 business days.",
    "reference": "Refunds are processed within 5 business days.",
    "context": ["Refunds are processed within 5 business days."],
    "latency_ms": 800,
    "input_tokens": 300,
    "output_tokens": 20,
}


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_empty_dashboard(client):
    r = client.get("/")
    assert r.status_code == 200 and "No data yet" in r.text


def test_ingest_single_and_batch(client):
    r = client.post("/api/v1/interactions", json=PAYLOAD)
    assert r.status_code == 201
    body = r.json()[0]
    assert body["cost_usd"] > 0 and any(s["evaluator"] == "faithfulness" for s in body["scores"])
    r = client.post("/api/v1/interactions", json=[PAYLOAD, {**PAYLOAD, "version": "v2"}])
    assert r.status_code == 201 and len(r.json()) == 2


def test_ingest_validation(client):
    assert client.post("/api/v1/interactions", json={"prompt": "x"}).status_code == 422
    assert client.post("/api/v1/interactions", json={**PAYLOAD, "latency_ms": -1}).status_code == 422
    assert client.post("/api/v1/interactions", json=[PAYLOAD] * 501).status_code == 413


def test_query_endpoints(client):
    ids = [
        client.post("/api/v1/interactions", json={**PAYLOAD, "version": v}).json()[0]["id"]
        for v in ("v1", "v2")
    ]
    assert client.get("/api/v1/apps").json() == ["shop"]
    s = client.get("/api/v1/apps/shop/summary").json()
    assert s["pass_rate"] == 1.0 and s["operations"]["interactions"] == 2
    assert [v["version"] for v in client.get("/api/v1/apps/shop/versions").json()] == ["v1", "v2"]
    assert client.get("/api/v1/apps/shop/timeseries").json()["days"]
    assert client.get(f"/api/v1/interactions/{ids[0]}").json()["prompt"] == PAYLOAD["prompt"]
    assert client.get("/api/v1/interactions/missing").status_code == 404
    assert (
        client.get("/api/v1/apps/shop/compare", params={"baseline": "v1", "candidate": "v2"}).status_code
        == 200
    )
    assert (
        client.get("/api/v1/apps/shop/compare", params={"baseline": "v1", "candidate": "zz"}).status_code
        == 404
    )
    assert client.get("/api/v1/apps/shop/failures").json() == []
    assert isinstance(client.get("/api/v1/apps/shop/alerts").json(), list)
    assert client.get("/api/v1/runs").json() == []
    assert client.get("/api/v1/runs/compare", params={"baseline": "a", "candidate": "b"}).status_code == 404
    assert len(client.get("/api/v1/evaluators").json()) >= 16


def test_dashboard_renders(client):
    client.post("/api/v1/interactions", json=PAYLOAD)
    r = client.get("/", follow_redirects=True)
    assert r.status_code == 200 and "shop" in r.text and "Quality over time" in r.text


def test_api_key_enforced(tmp_path):
    app = create_app(Settings(database_url=f"sqlite:///{tmp_path / 'k.db'}", api_key="s3cret"))
    c = TestClient(app)
    assert c.post("/api/v1/interactions", json=PAYLOAD).status_code == 401
    assert c.post("/api/v1/interactions", json=PAYLOAD, headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.post("/api/v1/interactions", json=PAYLOAD, headers={"X-API-Key": "s3cret"}).status_code == 201
    assert c.get("/health").status_code == 200  # health stays open for load balancers


def test_custom_suite_file(tmp_path):
    suite = tmp_path / "suite.yaml"
    suite.write_text("evaluators:\n  - pii_leak\n  - name: length_bounds\n    max_words: 5\n")
    c = TestClient(create_app(Settings(database_url=f"sqlite:///{tmp_path / 's.db'}", suite_file=str(suite))))
    scores = c.post("/api/v1/interactions", json=PAYLOAD).json()[0]["scores"]
    assert {s["evaluator"] for s in scores} == {"pii_leak", "length_bounds"}
