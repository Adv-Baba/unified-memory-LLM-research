import json
import time

from backend.core.interfaces import ToolResult, ToolSpec


def chat(client, sse, session_id, content="hello", **extra):
    r = client.post("/api/chat/stream", json={"session_id": session_id, "content": content, **extra})
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("text/event-stream")
    return sse(r.text)


def test_chat_requires_loaded_model(client):
    sid = client.post("/api/sessions", json={}).json()["id"]
    assert client.post("/api/chat/stream", json={"session_id": sid, "content": "x"}).status_code == 409


def test_chat_stream_events_and_persistence(client, loaded, sse):
    loaded.script.append("<think>pondering</think>The answer is 42.")
    sid = client.post("/api/sessions", json={"system_prompt": "Be terse"}).json()["id"]
    events = chat(client, sse, sid, "What is the answer?")
    types = [e["type"] for e in events]
    assert types[0] == "start" and types[-1] == "done" and "token" in types
    text = "".join(e["text"] for e in events if e["type"] == "token")
    assert text == "<think>pondering</think>The answer is 42."
    done = events[-1]
    assert done["metrics"]["tokens_generated"] > 0 and done["context"]["max"] == 32768
    assert done["context"]["used"] > 0
    s = client.get(f"/api/sessions/{sid}").json()
    assert [m["role"] for m in s["messages"]] == ["user", "assistant"]
    asst = s["messages"][1]
    assert asst["id"] == events[0]["message_id"] and asst["content"] == "The answer is 42."
    assert asst["reasoning"] == "pondering" and asst["parent_id"] == events[0]["user_message_id"]
    assert s["title"] == "What is the answer?"
    # system prompt reached the provider
    assert loaded.calls[-1]["messages"][0] == {"role": "system", "content": "Be terse"}


def test_new_chat_is_fresh_context_without_reload(client, container, loaded, sse):
    sid_a = client.post("/api/sessions", json={}).json()["id"]
    chat(client, sse, sid_a, "secret-token-AAA")
    loads_before = container.engine_manager.load_count
    warm_before = loaded.reset_warmth_calls

    new = client.post("/api/sessions", json={}).json()
    assert new["messages"] == [] and new["context"] == {"used": 0, "max": 32768}
    assert loaded.reset_warmth_calls == warm_before + 1          # reset_context_warmth called
    assert container.engine_manager.load_count == loads_before    # never reloaded
    assert container.engine_manager.current() is loaded           # same warm provider
    assert client.get(f"/api/sessions/{new['id']}").json()["messages"] == []

    chat(client, sse, new["id"], "second chat")
    sent = json.dumps(loaded.calls[-1]["messages"])
    assert "secret-token-AAA" not in sent and "second chat" in sent  # isolated history
    assert client.get("/api/resources").json()["context_used"] > 0


def test_regenerate_and_delete_from_message(client, loaded, sse):
    sid = client.post("/api/sessions", json={}).json()["id"]
    loaded.script += ["first answer", "second answer"]
    chat(client, sse, sid, "q1")
    events = chat(client, sse, sid, "", regenerate=True)
    assert events[-1]["type"] == "done"
    msgs = client.get(f"/api/sessions/{sid}").json()["messages"]
    assert [m["content"] for m in msgs] == ["q1", "second answer"]
    # user message replayed for regenerate, not duplicated
    assert [m["role"] for m in loaded.calls[-1]["messages"]] == ["user"]
    r = client.delete(f"/api/sessions/{sid}/messages/{msgs[1]['id']}")
    assert r.status_code == 200 and r.json()["deleted"] == 1
    assert len(client.get(f"/api/sessions/{sid}").json()["messages"]) == 1


def test_fork_export_patch_delete(client, loaded, sse):
    sid = client.post("/api/sessions", json={"title": "Orig"}).json()["id"]
    chat(client, sse, sid, "one")
    chat(client, sse, sid, "two")
    msgs = client.get(f"/api/sessions/{sid}").json()["messages"]
    assert len(msgs) == 4
    fork = client.post(f"/api/sessions/{sid}/fork", json={"message_id": msgs[1]["id"]}).json()
    assert fork["id"] != sid and fork["title"] == "Fork of Orig"
    assert [m["content"] for m in fork["messages"]] == [msgs[0]["content"], msgs[1]["content"]]
    assert fork["messages"][1]["parent_id"] == fork["messages"][0]["id"]

    md = client.get(f"/api/sessions/{sid}/export?format=markdown")
    assert md.status_code == 200 and "attachment" in md.headers["content-disposition"] and "# Orig" in md.text
    js = client.get(f"/api/sessions/{sid}/export?format=json").json()
    assert len(js["messages"]) == 4

    p = client.patch(f"/api/sessions/{sid}", json={"pinned": True, "folder": "Work", "tags": ["t"]}).json()
    assert p["pinned"] is True and p["folder"] == "Work" and p["tags"] == ["t"]
    lst = client.get("/api/sessions").json()
    assert lst[0]["id"] == sid and lst[0]["message_count"] == 4
    assert [s["id"] for s in client.get("/api/sessions?q=Fork").json()] == [fork["id"]]
    assert client.delete(f"/api/sessions/{sid}").status_code == 200
    assert client.get(f"/api/sessions/{sid}").status_code == 404


def test_compact(client, loaded, sse):
    sid = client.post("/api/sessions", json={}).json()["id"]
    chat(client, sse, sid, "long talk")
    loaded.script.append("User discussed a long talk.")
    s = client.post(f"/api/sessions/{sid}/compact").json()
    assert len(s["messages"]) == 1 and s["messages"][0]["role"] == "system"
    assert "User discussed a long talk." in s["messages"][0]["content"]


def test_stop_cancels_generation(client, loaded, sse):
    import threading

    loaded.delay = 0.02
    loaded.script.append(" ".join(f"w{i}" for i in range(400)))
    sid = client.post("/api/sessions", json={}).json()["id"]
    stop_result = {}

    def stopper():
        for _ in range(200):  # wait until generation is running, then press Stop
            time.sleep(0.02)
            if loaded.calls:
                time.sleep(0.2)
                stop_result.update(client.post("/api/chat/stop", json={"session_id": sid}).json())
                return

    t = threading.Thread(target=stopper)
    t.start()
    events = chat(client, sse, sid, "go")  # TestClient buffers the full SSE body
    t.join()
    assert stop_result.get("stopped") is True
    done = events[-1]
    assert done["type"] == "done"
    assert done["metrics"]["finish_reason"] == "cancelled"
    n_tokens = sum(1 for e in events if e["type"] == "token")
    assert 0 < n_tokens < 400
    msgs = client.get(f"/api/sessions/{sid}").json()["messages"]
    assert msgs[-1]["role"] == "assistant"
    assert client.post("/api/chat/stop", json={"session_id": sid}).json()["stopped"] is False
    time.sleep(0.1)
    assert client.get("/api/resources").json()["busy"] is False


def test_uploads_tokens_and_images(client, loaded, sse):
    r = client.post("/api/uploads", files={"file": ("notes.txt", b"hello world file", "text/plain")})
    up = r.json()
    assert up["kind"] == "text" and up["content"] == "hello world file" and up["id"]
    img = client.post("/api/uploads", files={"file": ("pic.png", b"\x89PNG fake", "image/png")}).json()
    assert img["kind"] == "image" and "content" not in img
    assert client.post("/api/tokens/count", json={"text": "abcdefgh"}).json()["tokens"] == 2

    sid = client.post("/api/sessions", json={}).json()["id"]
    chat(client, sse, sid, "see file", attachments=[{"name": "notes.txt", "content": up["content"]}],
         images=[img["id"]])
    call = loaded.calls[-1]
    assert "hello world file" in call["messages"][-1]["content"]
    assert call["images"] == [img["path"]]
    assert client.post("/api/chat/stream", json={"session_id": sid, "content": "x",
                                                 "images": ["bogus"]}).status_code == 400


class FakePlugins:
    def __init__(self):
        self.executed = []

    def list_tools(self, allowed=None):
        return [ToolSpec(name="echo", description="Echo text", plugin_id="test",
                         parameters={"type": "object", "properties": {"text": {"type": "string"}}})]

    async def execute(self, tool_name, arguments, context, on_event=None, approval_timeout=300.0):
        if on_event:
            await on_event({"type": "approval_required", "approval_id": "ap1", "name": tool_name,
                            "arguments": arguments})
        self.executed.append((tool_name, arguments, context.caller))
        return ToolResult(ok=True, output={"echo": arguments.get("text")})


def test_tool_loop_with_approval_events(client, container, loaded, sse):
    container.plugins = FakePlugins()
    loaded.script += ['Calling.\n<tool_call>\n{"name": "echo", "arguments": {"text": "hi"}}\n</tool_call>',
                      "Tool said hi."]
    sid = client.post("/api/sessions", json={}).json()["id"]
    events = chat(client, sse, sid, "use the tool", tools_enabled=True)
    types = [e["type"] for e in events]
    assert types.index("tool_call") < types.index("approval_required") < types.index("tool_result") < types.index("done")
    tc = next(e for e in events if e["type"] == "tool_call")
    assert tc["name"] == "echo" and tc["arguments"] == {"text": "hi"}
    tr = next(e for e in events if e["type"] == "tool_result")
    assert tr["call_id"] == tc["call_id"] and tr["result"]["output"] == {"echo": "hi"}
    tokens = "".join(e["text"] for e in events if e["type"] == "token")
    assert "<tool_call>" not in tokens and "Tool said hi." in tokens
    assert container.plugins.executed == [("echo", {"text": "hi"}, "chat")]
    # tool schema was passed to the model and tool result fed back
    assert loaded.calls[0]["tools"][0]["function"]["name"] == "echo"
    assert loaded.calls[1]["messages"][-1]["role"] == "tool"
    msgs = client.get(f"/api/sessions/{sid}").json()["messages"]
    assert msgs[-1]["content"] == "Tool said hi."
    assert msgs[-1]["tool_calls"][0]["result"]["output"] == {"echo": "hi"}


def test_tool_loop_caps_rounds(client, container, loaded, sse):
    container.plugins = FakePlugins()
    loaded.script += ['<tool_call>{"name": "echo", "arguments": {"text": "again"}}</tool_call>'] * 10
    sid = client.post("/api/sessions", json={}).json()["id"]
    events = chat(client, sse, sid, "loop", tools_enabled=True)
    assert sum(1 for e in events if e["type"] == "tool_call") == 5
    assert events[-1]["type"] == "done"
