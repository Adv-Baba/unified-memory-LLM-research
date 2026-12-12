from backend.core.tool_calls import DisplayFilter, StreamSplitter, parse_output, parse_tool_calls, split_reasoning


def test_json_tool_call():
    text = 'Let me check.\n<tool_call>\n{"name": "read_file", "arguments": {"path": "a.txt"}}\n</tool_call>'
    content, reasoning, calls = parse_output(text)
    assert content == "Let me check." and reasoning is None
    assert len(calls) == 1 and calls[0].name == "read_file" and calls[0].arguments == {"path": "a.txt"}
    assert calls[0].id.startswith("call_")


def test_xml_parameter_tool_call():
    text = ("<tool_call>\n<function=run>\n<parameter=command>\nls -la\n</parameter>\n"
            "<parameter=timeout>\n30\n</parameter>\n</function>\n</tool_call>")
    calls = parse_tool_calls(text)
    assert calls[0].name == "run" and calls[0].arguments == {"command": "ls -la", "timeout": 30}


def test_malformed_json_tolerated():
    calls = parse_tool_calls("<tool_call>{'name': 'x', 'arguments': {'a': True,}}</tool_call>")
    assert calls[0].name == "x" and calls[0].arguments == {"a": True}
    calls = parse_tool_calls('<tool_call>{"name": "y", "arguments": {"a": 1,}}</tool_call>')
    assert calls[0].arguments == {"a": 1}
    calls = parse_tool_calls('<tool_call>{"name": "z", "arguments": "{\\"q\\": 2}"}</tool_call>')
    assert calls[0].arguments == {"q": 2}
    calls = parse_tool_calls('<tool_call>{"name": "w", "arguments": {broken</tool_call>')
    assert calls[0].name == "w" and "_raw" in calls[0].arguments
    assert parse_tool_calls("<tool_call>garbage</tool_call>") == []
    # unterminated block (max_tokens hit)
    assert parse_tool_calls('<tool_call>\n{"name": "u", "arguments": {}}')[0].name == "u"


def test_think_split_variants():
    assert split_reasoning("<think>plan</think>\nanswer") == ("plan", "answer")
    assert split_reasoning("plan only</think>answer") == ("plan only", "answer")  # template opened <think>
    assert split_reasoning("<think>unfinished") == ("unfinished", "")
    assert split_reasoning("plain") == (None, "plain")
    content, reasoning, calls = parse_output('<think>hmm</think>ok<tool_call>{"name":"a","arguments":{}}</tool_call>')
    assert (content, reasoning, [c.name for c in calls]) == ("ok", "hmm", ["a"])


def test_stream_splitter_handles_split_tags():
    s = StreamSplitter()
    pieces = ["<th", "ink>rea", "son</th", "ink>Hello <tool", "_call>{\"name\":", "\"a\"}</tool_c", "all> bye"]
    out = []
    for p in pieces:
        out += s.feed(p)
    out += s.flush()
    reasoning = "".join(t for k, t in out if k == "reasoning")
    content = "".join(t for k, t in out if k == "content")
    assert reasoning == "reason"
    assert content == "Hello  bye"
    assert "".join(s.tool_text) == '{"name":"a"}'


def test_display_filter_hides_tool_calls_keeps_think():
    f = DisplayFilter()
    text = "<think>x</think>Hi<tool_call>{}</tool_call>!"
    shown = "".join(f.feed(ch) for ch in text) + f.flush()
    assert shown == "<think>x</think>Hi!"
