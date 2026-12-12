"""`thinking` switch reaches the chat template; parsed from studio/OpenAI-style params."""

from __future__ import annotations

from types import SimpleNamespace

from backend.api.studio_routes import params_from
from backend.core.providers import NPlus1Provider


class _Tok:
    chat_template = "x"

    def __init__(self):
        self.calls = []

    def apply_chat_template(self, messages, **kw):
        self.calls.append(kw)
        return "PROMPT"


def _provider():
    p = object.__new__(NPlus1Provider)
    p.engine = SimpleNamespace(tokenizer=_Tok())
    p.supports_vision = False
    return p


def test_template_receives_enable_thinking():
    p = _provider()
    msgs = [SimpleNamespace(role="user", content="hi", images=[])]
    p._prepare(msgs, None, False)
    p._prepare(msgs, None, None)
    first, second = p.engine.tokenizer.calls
    assert first["enable_thinking"] is False
    assert "enable_thinking" not in second


def test_params_from_variants():
    assert params_from({}).thinking is None
    assert params_from({"thinking": False}).thinking is False
    assert params_from({"enable_thinking": True}).thinking is True
    assert params_from({"chat_template_kwargs": {"enable_thinking": False}}).thinking is False
