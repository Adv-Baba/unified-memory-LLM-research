"""5-field cron parser, condition evaluator, templating and YAML round-trip."""

from __future__ import annotations

from datetime import datetime

import pytest

from ..automation.cron import CronError, CronExpression, next_fire
from ..automation.runner import ConditionError, evaluate_condition, render
from ..automation.scheduler import from_yaml, to_yaml

# 2026-12-05 is a Saturday


@pytest.mark.parametrize("expr, after, expected", [
    ("* * * * *", datetime(2026, 12, 5, 10, 0, 30), datetime(2026, 12, 5, 10, 1)),
    ("*/15 * * * *", datetime(2026, 12, 5, 10, 7), datetime(2026, 12, 5, 10, 15)),
    ("*/15 * * * *", datetime(2026, 12, 5, 10, 45), datetime(2026, 12, 5, 11, 0)),
    ("0 9 * * *", datetime(2026, 12, 5, 9, 0), datetime(2026, 12, 6, 9, 0)),
    ("0 9 * * *", datetime(2026, 12, 5, 8, 59, 59), datetime(2026, 12, 5, 9, 0)),
    ("30 8 * * 1-5", datetime(2026, 12, 5, 12, 0), datetime(2026, 12, 7, 8, 30)),   # skip weekend
    ("0 0 * * 0", datetime(2026, 12, 5, 12, 0), datetime(2026, 12, 6, 0, 0)),       # sunday = 0
    ("0 0 * * 7", datetime(2026, 12, 5, 12, 0), datetime(2026, 12, 6, 0, 0)),       # sunday = 7
    ("0 12 1 * *", datetime(2026, 12, 5, 0, 0), datetime(2027, 1, 1, 12, 0)),       # year rollover
    ("0 0 29 2 *", datetime(2026, 3, 1), datetime(2028, 2, 29, 0, 0)),              # leap day
    ("5,35 1-3 * * *", datetime(2026, 12, 5, 1, 35), datetime(2026, 12, 5, 2, 5)),
    ("10-20/5 * * * *", datetime(2026, 12, 5, 4, 16), datetime(2026, 12, 5, 4, 20)),
    ("0 0 13 * 5", datetime(2026, 12, 5), datetime(2026, 12, 11, 0, 0)),            # dom OR dow (Fri 11th)
    ("@hourly", datetime(2026, 12, 5, 10, 30), datetime(2026, 12, 5, 11, 0)),
    ("@daily", datetime(2026, 12, 5, 10, 30), datetime(2026, 12, 6, 0, 0)),
    ("@weekly", datetime(2026, 12, 5, 10, 30), datetime(2026, 12, 6, 0, 0)),
    ("@monthly", datetime(2026, 12, 5, 10, 30), datetime(2027, 1, 1, 0, 0)),
])
def test_next_fire(expr, after, expected):
    assert next_fire(expr, after) == expected


@pytest.mark.parametrize("bad", ["", "* * * *", "60 * * * *", "* 24 * * *", "* * 0 * *", "* * * 13 *",
                                 "* * * * 8", "*/0 * * * *", "a * * * *", "5-1 * * * *", "1,,2 * * * *",
                                 "* * * * MON"])
def test_invalid_expressions(bad):
    with pytest.raises(CronError):
        CronExpression.parse(bad)


def test_never_firing_expression():
    with pytest.raises(CronError):
        next_fire("0 0 30 2 *", datetime(2026, 1, 1))


def test_matches():
    expr = CronExpression.parse("*/10 9-17 * * 1-5")
    assert expr.matches(datetime(2026, 12, 7, 9, 20))
    assert not expr.matches(datetime(2026, 12, 6, 9, 20))  # sunday


STATE = {"steps": {"a": {"output": "The build PASSED with 3 warnings", "status": "success"},
                   "n": {"output": {"count": 7, "items": ["x", "y"]}, "status": "success"}},
         "trigger": {"kind": "webhook", "payload": {"user": "ann", "priority": "high"}}}


@pytest.mark.parametrize("expr, expected", [
    ("{{steps.a.output}} contains PASSED", True),
    ("{{steps.a.output}} contains 'FAILED'", False),
    ("{{steps.n.output.count}} > 5", True),
    ("{{steps.n.output.count}} < 5", False),
    ("{{steps.n.output.count}} >= 7 and {{trigger.payload.user}} == ann", True),
    ("{{steps.n.output.count}} == 7.0", True),
    ("{{trigger.payload.priority}} != \"high\" or {{steps.n.output.items}} contains y", True),
    ("not ({{trigger.payload.user}} == bob)", True),
    ("{{steps.missing.output}}", False),
    ("{{steps.a.output}}", True),
    ("true and false", False),
    ("(1 < 2) and (\"b\" > \"a\")", True),
    ("{{steps.n.output}} contains count", True),
])
def test_condition_evaluator(expr, expected):
    assert evaluate_condition(expr, STATE) is expected


@pytest.mark.parametrize("bad", ["", "1 ==", "(1 == 1", "== 2", "__import__('os').system('x')) or (", "1 == 1 )"])
def test_condition_errors(bad):
    with pytest.raises(ConditionError):
        evaluate_condition(bad, STATE)


def test_condition_is_not_eval():
    # python-looking input is treated as plain strings, never executed
    assert evaluate_condition("os.system == x", STATE) is False
    assert evaluate_condition("'__import__(\"os\")' contains import", STATE) is True


def test_render_templates():
    out = render({"msg": "user={{trigger.payload.user}} count={{steps.n.output.count}} now={{now}}",
                  "raw": "{{steps.n.output}}", "keep": "{{secret:TOKEN}} {{unknown.thing}}", "n": 3}, STATE)
    assert out["msg"].startswith("user=ann count=7 now=20")
    assert out["raw"] == '{"count": 7, "items": ["x", "y"]}'
    assert out["keep"] == "{{secret:TOKEN}} {{unknown.thing}}"
    assert out["n"] == 3


def test_yaml_round_trip():
    doc = {"name": "Daily: digest", "enabled": False, "trigger": {"kind": "cron", "config": {"expression": "0 9 * * *"}},
           "steps": [{"id": "s1", "kind": "llm", "config": {"prompt": "multi\nline \"quoted\" #notcomment", "temperature": 0.2}},
                     {"id": "s2", "kind": "tool", "config": {"tool": "write_file", "arguments": {"path": "a", "content": ""}}},
                     {"id": "s3", "kind": "output", "config": {}}],
           "tags": [], "nested": [[1, 2], {"a": None}]}
    assert from_yaml(to_yaml(doc)) == doc
    hand = "name: Hand written\ntrigger:\n  kind: manual\nsteps:\n- id: a\n  kind: llm\n  config:\n    prompt: 'hi there'\n"
    assert from_yaml(hand) == {"name": "Hand written", "trigger": {"kind": "manual"},
                               "steps": [{"id": "a", "kind": "llm", "config": {"prompt": "hi there"}}]}
