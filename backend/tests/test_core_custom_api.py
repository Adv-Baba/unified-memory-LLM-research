import json


def make_api(client, **over):
    data = {"slug": "extract-invoice", "name": "Extract invoice", "system_prompt": "You extract data.",
            "prompt_template": "Invoice for {{customer}}:\n{{input}}", "params": {"temperature": 0, "max_tokens": 256},
            "output_schema": {"type": "object", "required": ["total"], "properties": {"total": {"type": "number"}}}}
    data.update(over)
    r = client.post("/api/custom-apis", json=data)
    assert r.status_code == 200, r.text
    return r.json()


def test_crud_and_snippets(client):
    api = make_api(client)
    assert api["version"] == 1 and api["enabled"] is True and api["output_schema"]["required"] == ["total"]
    assert client.post("/api/custom-apis", json={"slug": "extract-invoice"}).status_code == 409
    assert client.post("/api/custom-apis", json={"slug": "Bad Slug!"}).status_code == 400
    upd = client.put(f"/api/custom-apis/{api['id']}", json={"description": "v2"}).json()
    assert upd["version"] == 2 and upd["description"] == "v2"
    assert [a["id"] for a in client.get("/api/custom-apis").json()] == [api["id"]]
    sn = client.get(f"/api/custom-apis/{api['id']}/snippets").json()
    assert set(sn) == {"curl", "python_openai", "python_requests", "typescript"}
    assert "/custom/extract-invoice" in sn["curl"] and "Bearer" in sn["typescript"]
    assert "from openai import OpenAI" in sn["python_openai"] and "requests.post" in sn["python_requests"]
    assert client.delete(f"/api/custom-apis/{api['id']}").status_code == 200
    assert client.get(f"/api/custom-apis/{api['id']}").status_code == 404


def test_invoke_with_schema(client, loaded, sse):
    make_api(client)
    loaded.script.append('```json\n{"total": 99.5, "currency": "EUR"}\n```')
    r = client.post("/custom/extract-invoice", json={"input": "Total 99.50 EUR", "variables": {"customer": "ACME"}})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["parsed"] == {"total": 99.5, "currency": "EUR"} and "parse_error" not in body
    assert body["usage"]["completion_tokens"] > 0 and "metrics" in body
    sent = loaded.calls[-1]["messages"]
    assert sent[0]["role"] == "system" and "JSON Schema" in sent[0]["content"]
    assert sent[1]["content"] == "Invoice for ACME:\nTotal 99.50 EUR"

    loaded.script.append("not json at all")
    body = client.post("/custom/extract-invoice", json={"input": "x"}).json()
    assert body["parsed"] is None and body["parse_error"]

    loaded.script.append('{"total": 1}')
    events = sse(client.post("/custom/extract-invoice", json={"input": "x", "stream": True}).text)
    assert events[-1]["type"] == "done" and events[-1]["parsed"] == {"total": 1}
    assert any(e["type"] == "token" for e in events)


def test_invoke_disabled_or_missing(client, loaded):
    api = make_api(client, slug="plain", output_schema=None, prompt_template="{{input}}")
    assert client.post("/custom/nope", json={"input": "x"}).status_code == 404
    loaded.script.append("plain output")
    assert client.post("/custom/plain", json={"input": "x"}).json()["output"] == "plain output"
    client.put(f"/api/custom-apis/{api['id']}", json={"enabled": False})
    assert client.post("/custom/plain", json={"input": "x"}).status_code == 404
