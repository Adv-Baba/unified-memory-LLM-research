import json

from fastapi.testclient import TestClient

from backend.api.openai_routes import build_api_app


def test_health_and_models(client, loaded):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["model_loaded"] and h["model"] == "mock-moe-4p1"
    data = client.get("/v1/models").json()
    assert data["object"] == "list" and data["data"][0]["id"] == "mock-moe-4p1"
    st = client.get("/stats").json()
    assert st["engine"]["loaded"] and "resources" in st


def test_chat_completions_non_stream(client, loaded):
    loaded.script.append("<think>r</think>Hello there")
    r = client.post("/v1/chat/completions", json={
        "model": "anything", "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["object"] == "chat.completion" and body["model"] == "mock-moe-4p1"
    msg = body["choices"][0]["message"]
    assert msg["content"] == "Hello there" and msg["reasoning_content"] == "r"
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["usage"]["completion_tokens"] > 0
    assert body["usage"]["total_tokens"] == body["usage"]["prompt_tokens"] + body["usage"]["completion_tokens"]


def test_chat_completions_stream(client, loaded, sse):
    loaded.script.append("<think>r</think>Hello streaming world")
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": [{"type": "text", "text": "hi"}]}], "stream": True,
        "stream_options": {"include_usage": True}})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = sse(r.text)
    assert events[-1] == {"type": "[DONE]"}
    chunks = [e for e in events if e.get("object") == "chat.completion.chunk"]
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks if c["choices"])
    reasoning = "".join(c["choices"][0]["delta"].get("reasoning_content", "") for c in chunks if c["choices"])
    assert content == "Hello streaming world" and reasoning == "r"
    finals = [c for c in chunks if c["choices"] and c["choices"][0]["finish_reason"]]
    assert finals[-1]["choices"][0]["finish_reason"] == "stop"
    assert chunks[-1]["usage"]["completion_tokens"] > 0


def test_chat_completions_tool_calling(client, loaded, sse):
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
    loaded.script.append('<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>')
    body = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "weather?"}], "tools": tools}).json()
    ch = body["choices"][0]
    assert ch["finish_reason"] == "tool_calls"
    tc = ch["message"]["tool_calls"][0]
    assert tc["type"] == "function" and tc["function"]["name"] == "get_weather"
    assert json.loads(tc["function"]["arguments"]) == {"city": "Paris"}
    assert loaded.calls[-1]["tools"] == tools

    # feed the tool result back (assistant tool_calls + tool message are accepted)
    loaded.script.append("It is sunny.")
    body2 = client.post("/v1/chat/completions", json={"tools": tools, "messages": [
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": None, "tool_calls": [tc]},
        {"role": "tool", "tool_call_id": tc["id"], "content": "{\"sky\": \"sun\"}"}]}).json()
    assert body2["choices"][0]["message"]["content"] == "It is sunny."
    sent = loaded.calls[-1]["messages"]
    assert sent[1]["tool_calls"][0]["function"]["arguments"] == {"city": "Paris"}
    assert sent[2]["role"] == "tool" and sent[2]["tool_call_id"] == tc["id"]

    # streaming tool call
    loaded.script.append('<tool_call>{"name": "get_weather", "arguments": {"city": "Rome"}}</tool_call>')
    events = sse(client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "w"}], "tools": tools, "stream": True}).text)
    deltas = [e["choices"][0] for e in events if e.get("choices")]
    tcs = [d["delta"]["tool_calls"][0] for d in deltas if "tool_calls" in d["delta"]]
    assert tcs and json.loads(tcs[0]["function"]["arguments"]) == {"city": "Rome"}
    assert deltas[-1]["finish_reason"] == "tool_calls"
    assert "<tool_call>" not in "".join(d["delta"].get("content", "") for d in deltas)


def test_completions(client, loaded, sse):
    loaded.script.append("raw continuation")
    body = client.post("/v1/completions", json={"prompt": "Once upon"}).json()
    assert body["object"] == "text_completion" and body["choices"][0]["text"] == "raw continuation"
    loaded.script.append("streamed text")
    events = sse(client.post("/v1/completions", json={"prompt": "x", "stream": True}).text)
    assert "".join(e["choices"][0]["text"] for e in events if e.get("choices")) == "streamed text"
    assert events[-1] == {"type": "[DONE]"}


def test_v1_requires_model(client):
    r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "x"}]})
    assert r.status_code == 409


def test_api_key_auth_rate_limit_and_inspector(client, container, loaded):
    key = client.post("/api/keys", json={"name": "ci", "rate_limit_per_min": 2}).json()
    assert key["key"].startswith("tt-")
    listed = client.get("/api/keys").json()
    assert listed[0]["prefix"] == key["prefix"] and "key" not in listed[0]

    container.api_server.cfg["require_api_key"] = True
    api = TestClient(build_api_app(container))
    payload = {"messages": [{"role": "user", "content": "hi"}]}
    assert api.post("/v1/chat/completions", json=payload).status_code == 401
    assert api.post("/v1/chat/completions", json=payload,
                    headers={"Authorization": "Bearer tt-bogus"}).status_code == 401
    auth = {"Authorization": f"Bearer {key['key']}"}
    assert api.post("/v1/chat/completions", json=payload, headers=auth).status_code == 200
    assert api.get("/v1/models", headers=auth).status_code == 200
    assert api.get("/v1/models", headers=auth).status_code == 429  # 2/min
    # studio management routes are not exposed on the API server
    assert api.get("/api/keys").status_code == 404

    logs = client.get("/api/requests").json()
    hit = next(l for l in logs if l["path"] == "/v1/chat/completions" and l["status"] == 200)
    assert hit["key_prefix"] == key["prefix"] and hit["completion_tokens"] > 0 and hit["latency_ms"] >= 0
    assert any(l["status"] == 401 for l in logs)

    assert client.delete(f"/api/keys/{key['id']}").status_code == 200
    assert api.post("/v1/chat/completions", json=payload, headers=auth).status_code == 401


def test_server_config_endpoint(client):
    cfg = client.get("/api/server").json()
    assert cfg["enabled"] is False and cfg["port"] == 18765 and cfg["url"].endswith(":18765")
    cfg = client.post("/api/server", json={"require_api_key": True, "cors_origins": ["http://x.test"]}).json()
    assert cfg["require_api_key"] is True and cfg["cors_origins"] == ["http://x.test"] and not cfg["running"]
