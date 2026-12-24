#!/usr/bin/env python3
"""Unit tests for the P1 curriculum, eval decontamination, held-out scoring and pillar-mix sampler."""

from __future__ import annotations

import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

from nplus1_moe import p1_curriculum as c
from nplus1_moe.kl_distill import build_symbolic_distillation_corpus

EVAL_P1_PROMPTS = (
    "What is 7 + 5? Answer with the number.",
    "What is 17 * 24? Show the final number clearly.",
    "Compute 13 * 27 step by step and give the final number.",
    "Write a 5-line Python function `is_palindrome(s: str) -> bool` that checks if a string is a palindrome "
    "(case-insensitive, ignoring non-alphanumeric characters).",
    "Write a concise Python function `binary_search(arr: list[int], target: int) -> int` returning the index "
    "of target in a sorted list or -1 if not found.",
    "All bloops are razzies. All razzies are lazzies. Are all bloops definitely lazzies? Answer Yes or No and briefly explain.",
)


def test_decontamination_removes_eval_questions() -> None:
    hold = c.EvalHoldout.from_prompts(EVAL_P1_PROMPTS)
    assert {"5+7", "17*24", "13*27"} <= set(hold.arith_keys)
    assert {"is_palindrome", "binary_search"} <= set(hold.function_names)
    # Commutative operands and suffix-extended prompts are both caught
    assert hold.blocks("Compute 27 * 13 step by step using place-value decomposition and show the final number.")
    assert hold.blocks("All bloops are razzies. All razzies are lazzies. Are all bloops definitely lazzies?")
    assert not hold.blocks("Compute 14 * 27 step by step and give the final number.")

    base = c.tag_base_corpus(build_symbolic_distillation_corpus())
    kept, dropped = c.decontaminate(base, hold)
    assert dropped >= 5, f"legacy corpus should contain the eval questions verbatim, dropped={dropped}"
    assert not any(hold.blocks(e.user) for e in kept)
    pillars = Counter(e.pillar for e in base)
    assert all(pillars[p] > 0 for p in range(4)), pillars
    print(f"1. Decontamination: removed {dropped} eval-overlapping base examples, pillars={dict(pillars)} -> PASS")


def test_curriculum_is_verified_unique_and_leveled() -> None:
    hold = c.EvalHoldout.from_prompts(EVAL_P1_PROMPTS)
    heldout = c.build_heldout_p1_set(16, seed=7, holdout=hold)
    never = hold.merge(c.heldout_as_holdout(heldout))
    cur = c.build_p1_curriculum(600, seed=1, holdout=never, remediation_per_category=20)
    main = [e for e in cur if not e.reserve]
    reserve = [e for e in cur if e.reserve]
    assert len(main) == 600 and reserve, (len(main), len(reserve))
    assert len({e.user for e in cur}) == len(cur), "duplicate prompts"
    assert not any(never.blocks(e.user) for e in cur), "curriculum leaks eval / held-out questions"
    assert set(e.level for e in main) == {1, 2, 3, 4, 5}
    assert all(e.pillar == c.P1_CODE_MATH for e in cur)
    # Math answers carry the verified final number
    for e in main:
        if e.category in ("math.mul", "math.mul_steps"):
            a, b = (int(x) for x in re.search(r"(\d+) \* (\d+)", e.user).groups())
            assert c._final_int(e.assistant) == a * b, e.user
    # Deterministic
    assert c.corpus_fingerprint(cur) == c.corpus_fingerprint(c.build_p1_curriculum(600, seed=1, holdout=never, remediation_per_category=20))
    # A broken reference solution is rejected
    bad = c.CodeTask(1, "code.index", ("f",), "{name}(x: int) -> int", "doubles x", "def {name}(x: int) -> int:\n    return x + 1",
                     lambda x: 2 * x, ((3,),))
    try:
        c.generate_code_examples(holdout=c.EvalHoldout(), tasks=(bad,))
        raise AssertionError("unverified solution accepted")
    except ValueError:
        pass
    print(f"2. Curriculum: {len(main)} main + {len(reserve)} reserve, verified, unique, levels 1-5, no leakage -> PASS")


def test_heldout_scoring_and_failure_categories() -> None:
    items = c.build_heldout_p1_set(8, seed=3, holdout=c.EvalHoldout())
    math_items = [i for i in items if i.kind == "math"]
    code_items = [i for i in items if i.kind == "code"]
    assert math_items and code_items
    answers = []
    for it in items:
        if it.kind == "math":
            answers.append(f"Working... so the answer is **{it.expected}**.")
        elif it.fn_name == "count_odd":
            answers.append("```python\ndef count_odd(nums):\n    return sum(1 for x in nums if x % 2)\n```")
        else:
            answers.append("```python\ndef broken(:\n```")
    res = c.score_heldout(items, answers)
    n_ok = len(math_items) + sum(1 for i in code_items if i.fn_name == "count_odd")
    assert abs(res.score - n_ok / len(items)) < 1e-9, res.to_dict()
    assert "code.debug" in res.failing_categories  # syntax errors trigger syntax-repair remediation
    assert not any(cat.startswith("math.") for cat in res.failing_categories)
    assert c.run_code_tests("def f(x):\n    while True:\n        pass", "f", [((1,), 1)], timeout_s=1.0)[0] == "timeout"
    assert c.failing_categories_from_eval({"arith_mul_13x27": 0.0, "code_bsearch": 1.0, "bat_and_ball": 0.0}) == ["math.mul_steps"]
    print(f"3. Held-out scoring (score={res.score:.2f}, failing={res.failing_categories}) + sandbox timeout -> PASS")


def test_sampler_mix_phases_boost_and_partial_batches() -> None:
    exs = [
        c.TaggedExample("s", "a", "a", 0),
        c.TaggedExample("s", "b", "b", 1, 1, "math.basic"),
        c.TaggedExample("s", "c", "c", 1, 4, "math.mul_steps"),
        c.TaggedExample("s", "d", "d", 2),
        c.TaggedExample("s", "e", "e", 3),
        c.TaggedExample("s", "f", "f", 1, 4, "math.mul_steps", reserve=True),
    ]
    lab = c.TokenLabels.from_sequences(exs, [300, 60, 60, 300, 300, 50])
    mix = (0.15, 0.60, 0.15, 0.10)
    phases = c.build_phase_plan(curriculum=True, pillar_mix=mix)
    assert [p.name for p in phases] == ["fundamentals", "intermediate", "advanced", "error_correction", "mixed"]

    s = c.PillarMixSampler(lab, max_pillar_repeat=0.0)
    rng = np.random.default_rng(0)
    assert s.epoch_tokens == 1020
    steps = c.auto_steps_per_layer(s.epoch_tokens, 100, 3.0)
    assert steps == 33  # ceil(1020 / 100) * 3: the final partial batch counts as a step
    plan = s.batch_plan(phases, steps, 100, rng)
    assert len(plan) == steps and min(len(b) for b in plan) >= 1 and max(len(b) for b in plan) <= 100
    share = np.bincount(lab.pillar[np.concatenate(plan)], minlength=4) / sum(len(b) for b in plan)
    assert np.allclose(share, mix, atol=0.03), share

    fund = s.epoch_order(phases[0], rng)
    assert not np.any((lab.pillar[fund] == 1) & (lab.level[fund] > 2)), "fundamentals leaked level>2 P1 tokens"
    assert not np.any(lab.reserve[fund]), "reserve sampled without a failure"

    boosted = c.PillarMixSampler(lab, failing_categories=["math.mul_steps"], failure_boost=3.0)
    err = boosted.epoch_order(phases[3], rng)
    assert np.any(lab.reserve[err]), "failing category did not unlock its remediation reserve"
    p1 = err[lab.pillar[err] == 1]
    assert np.mean(lab.level[p1] == 4) > 0.75, "failing category not boosted"
    # Repeat cap: a 300-token P0 pool asked for 60% of a 1020-token epoch is held to 1x and the excess moves to others
    tiny = c.PillarMixSampler(lab, max_pillar_repeat=1.0)
    rs = tiny.realized_shares(c.CurriculumPhase("x", 5, (0.6, 0.2, 0.1, 0.1), False, 1.0))
    assert abs(rs[0] - 300 / 1020) < 1e-6 and abs(rs.sum() - 1.0) < 1e-9 and rs[2] > 0.1 and rs[3] > 0.1, rs
    order = tiny.epoch_order(c.CurriculumPhase("x", 5, (0.6, 0.2, 0.1, 0.1), False, 1.0), rng)
    assert np.sum(lab.pillar[order] == 0) <= 300 + 5
    print(f"4. Sampler: mix={np.round(share, 3).tolist()}, {steps} steps (partial batch kept), gating + failure boost -> PASS")


def main() -> None:
    test_decontamination_removes_eval_questions()
    test_curriculum_is_verified_unique_and_leveled()
    test_heldout_scoring_and_failure_categories()
    test_sampler_mix_phases_boost_and_partial_batches()
    print("ALL P1 CURRICULUM TESTS PASSED!")


if __name__ == "__main__":
    main()
