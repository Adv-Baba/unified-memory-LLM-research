"""P1 (Code & Math) curriculum data for the evolutionary `1+4` trainer.

This module owns *what* the trainer sees and *in which order*; it contains no MLX or model code, so
every piece is unit-testable on CPU in milliseconds:

  1. **Verified curriculum generators**: math (levels 1-5: single-digit facts -> carries -> 2x2-digit
     place-value multiplication -> multi-step word problems) and Python (levels 1-5: indexing ->
     loops -> strings/lists -> search/sort/recursion -> debugging & full algorithms). Every math
     answer is recomputed by an independent path, and every reference solution is executed against
     an oracle before it is allowed into the corpus.
  2. **Eval decontamination** (`EvalHoldout`): the final DeepEval questions (exact prompts, their
     arithmetic operand pairs and their function names) never enter training data.
  3. **Independent held-out P1 validation set**: math operands and whole code tasks that are
     disjoint from training, scored by exact numeric match or by running the generated code in an
     isolated subprocess with a timeout.
  4. **Pillar-mix sampler + curriculum phases** (`PillarMixSampler`): explicit P0/P1/P2/P3 token
     ratios (e.g. 15/60/15/10) instead of router-weighted emphasis, easy -> hard progression inside
     every layer's step budget, keeping each epoch's final partial batch.
  5. **Failure-based remediation**: a reserve pool per failure category that is only sampled (and
     boosted) while that category is failing in the latest evaluation.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Sequence

import numpy as np

P0_REASONING, P1_CODE_MATH, P2_MEMORY, P3_PHILOSOPHY = 0, 1, 2, 3
NUM_PILLARS = 4

SYS_GENERAL = "You are a helpful, concise AI assistant."
SYS_PY = "You are a concise Python engineer."

MATH_CATEGORIES = ("math.basic", "math.mul", "math.carry", "math.mul_steps", "math.word")
CODE_CATEGORIES = ("code.index", "code.loop", "code.string", "code.search", "code.recursion", "code.debug", "code.algo")

# DeepEval P1 case_id -> curriculum categories that remediate it.
EVAL_CASE_CATEGORIES: dict[str, tuple[str, ...]] = {
    "arith_add": ("math.basic", "math.carry"),
    "arith_mul_17x24": ("math.mul", "math.mul_steps"),
    "arith_mul_13x27": ("math.mul_steps",),
    "code_palindrome": ("code.string",),
    "code_bsearch": ("code.search",),
}


@dataclass(frozen=True)
class TaggedExample:
    """One `(system, user, assistant)` training example with pillar / curriculum metadata."""

    system: str
    user: str
    assistant: str
    pillar: int
    level: int = 0           # 0 = legacy base corpus; 1..5 = curriculum difficulty
    category: str = "base"
    reserve: bool = False    # remediation reserve: only sampled while `category` is failing

    def as_triple(self) -> tuple[str, str, str]:
        return (self.system, self.user, self.assistant)


# ---------------------------------------------------------------------------
# 1. Base-corpus pillar tagging & eval decontamination
# ---------------------------------------------------------------------------

_MATH_PROMPT_RE = re.compile(r"^(compute|what is|solve|calculate)\b[^?]*\d", re.IGNORECASE)


def classify_base_pillar(system: str, user: str) -> int:
    """Map a legacy `build_symbolic_distillation_corpus` example to its cognitive pillar."""
    s = system.strip()
    if s.startswith("You are P2") or "JSON extraction" in s:
        return P2_MEMORY
    if s.startswith("You are P3") or s.startswith("You are a translation bot"):
        return P3_PHILOSOPHY
    if s == SYS_PY or _MATH_PROMPT_RE.match(user.strip()):
        return P1_CODE_MATH
    return P0_REASONING


def tag_base_corpus(corpus: Sequence[tuple[str, str, str]]) -> list[TaggedExample]:
    return [TaggedExample(sp, up, ap, pillar=classify_base_pillar(sp, up)) for sp, up, ap in corpus]


_ARITH_RE = re.compile(r"(\d+)\s*([+\-*×/])\s*(\d+)")
_FN_NAME_RE = re.compile(r"`([A-Za-z_]\w*)\s*\(")


def _arith_key(a: int, op: str, b: int) -> str:
    op = "*" if op == "×" else op
    if op in "+*":
        a, b = sorted((a, b))
    return f"{a}{op}{b}"


def _norm_prompt(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


@dataclass(frozen=True)
class EvalHoldout:
    """Questions that must never appear in training: exact prompts, operand pairs, function names."""

    prompts: frozenset[str] = frozenset()
    arith_keys: frozenset[str] = frozenset()
    function_names: frozenset[str] = frozenset()

    @classmethod
    def from_prompts(cls, prompts: Iterable[str]) -> "EvalHoldout":
        ps, ak, fn = set(), set(), set()
        for p in prompts:
            ps.add(_norm_prompt(p))
            for a, op, b in _ARITH_RE.findall(p):
                ak.add(_arith_key(int(a), op, int(b)))
            fn.update(_FN_NAME_RE.findall(p))
        return cls(frozenset(ps), frozenset(ak), frozenset(fn))

    def merge(self, other: "EvalHoldout") -> "EvalHoldout":
        return EvalHoldout(
            self.prompts | other.prompts,
            self.arith_keys | other.arith_keys,
            self.function_names | other.function_names,
        )

    def blocks(self, user_prompt: str) -> bool:
        up = _norm_prompt(user_prompt)
        for p in self.prompts:
            # Exact match, or one prompt is a long-enough sub-span of the other (e.g. an added suffix).
            if up == p or (min(len(up), len(p)) >= 25 and (up in p or p in up)):
                return True
        for a, op, b in _ARITH_RE.findall(user_prompt):
            if _arith_key(int(a), op, int(b)) in self.arith_keys:
                return True
        return any(fn in self.function_names for fn in _FN_NAME_RE.findall(user_prompt))


def decontaminate(examples: Sequence[TaggedExample], holdout: EvalHoldout) -> tuple[list[TaggedExample], int]:
    kept = [ex for ex in examples if not holdout.blocks(ex.user)]
    return kept, len(examples) - len(kept)


# ---------------------------------------------------------------------------
# 2. Verified math curriculum (levels 1-5)
# ---------------------------------------------------------------------------

def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(f"Curriculum verification failed: {msg}")


def _column_addition_steps(a: int, b: int) -> tuple[list[str], int]:
    """Explain `a + b` column by column with explicit carries; returns (lines, result)."""
    da, db = str(a)[::-1], str(b)[::-1]
    names = ("ones", "tens", "hundreds", "thousands", "ten-thousands")
    lines: list[str] = []
    carry = 0
    digits: list[int] = []
    for i in range(max(len(da), len(db))):
        x = int(da[i]) if i < len(da) else 0
        y = int(db[i]) if i < len(db) else 0
        s = x + y + carry
        expr = f"{x} + {y}" + (f" + {carry} (carry)" if carry else "")
        name = names[i] if i < len(names) else f"10^{i}"
        if s >= 10:
            lines.append(f"- {name.capitalize()}: {expr} = {s}, write {s % 10} and carry 1")
        else:
            lines.append(f"- {name.capitalize()}: {expr} = {s}, write {s}")
        digits.append(s % 10)
        carry = s // 10
    if carry:
        digits.append(carry)
        lines.append(f"- Final carry: write {carry}")
    result = int("".join(str(d) for d in reversed(digits)))
    return lines, result


def _math_level1(r: random.Random) -> TaggedExample:
    a, b = r.randint(2, 9), r.randint(2, 9)
    kind = r.choice(("mul", "add", "mul_bold"))
    if kind == "add":
        _check(a + b == sum((a, b)), "add")
        return TaggedExample(SYS_GENERAL, f"What is {a} + {b}? Answer with the number.", f"{a + b}", P1_CODE_MATH, 1, "math.basic")
    p = a * b
    _check(p == sum([a] * b), "mul as repeated addition")
    if kind == "mul":
        return TaggedExample(SYS_GENERAL, f"What is {a} * {b}? Answer with the number.", f"{p}", P1_CODE_MATH, 1, "math.basic")
    return TaggedExample(SYS_GENERAL, f"Compute {a} × {b}.", f"{a} × {b} = **{p}**.", P1_CODE_MATH, 1, "math.basic")


def _math_level2(r: random.Random) -> TaggedExample:
    a, b = r.randint(11, 99), r.randint(3, 9)
    t, o = (a // 10) * 10, a % 10
    p1, p2 = t * b, o * b
    prod = a * b
    _check(p1 + p2 == prod, f"{a}*{b} decomposition")
    q = r.choice((
        f"What is {a} * {b}? Show the final number clearly.",
        f"Compute {a} * {b} step by step and give the final number.",
    ))
    ans = f"Split {a} into {t} + {o}:\n- {t} × {b} = {p1}\n- {o} × {b} = {p2}\n- {p1} + {p2} = **{prod}**\n\nFinal answer: **{prod}**."
    return TaggedExample(SYS_GENERAL, q, ans, P1_CODE_MATH, 2, "math.mul")


def _math_level3(r: random.Random) -> TaggedExample:
    if r.random() < 0.7:
        a, b = r.randint(100, 989), r.randint(11, 99)
        lines, res = _column_addition_steps(a, b)
        _check(res == a + b, f"{a}+{b} column addition")
        q = r.choice((f"What is {a} + {b}? Show the final number clearly.", f"Add {a} + {b} column by column and give the final number."))
        ans = "Add column by column:\n" + "\n".join(lines) + f"\n\n{a} + {b} = **{res}**."
        return TaggedExample(SYS_GENERAL, q, ans, P1_CODE_MATH, 3, "math.carry")
    a, b = r.randint(150, 999), r.randint(11, 99)
    t, o = (b // 10) * 10, b % 10
    mid = a - t
    res = mid - o
    _check(res == a - b, f"{a}-{b}")
    q = f"What is {a} - {b}? Show the final number clearly."
    ans = f"Subtract in two steps: {a} - {t} = {mid}, then {mid} - {o} = {res}.\n\n{a} - {b} = **{res}**."
    return TaggedExample(SYS_GENERAL, q, ans, P1_CODE_MATH, 3, "math.carry")


def _math_level4(r: random.Random) -> TaggedExample:
    a, b = r.randint(12, 98), r.randint(12, 98)
    bt, bo = (b // 10) * 10, b % 10
    at, ao = (a // 10) * 10, a % 10
    p1, p2 = a * bt, a * bo
    q1, q2 = b * at, b * ao
    prod = a * b
    _check(p1 + p2 == prod and q1 + q2 == prod, f"{a}*{b} two-way decomposition")
    q = r.choice((
        f"Compute {a} * {b} step by step and give the final number.",
        f"What is {a} * {b}? Show the final number clearly.",
        f"Compute {a} * {b} step by step using place-value decomposition and show the final number.",
    ))
    ans = (
        f"Break {b} into {bt} + {bo}:\n- {a} × {bt} = {p1}\n- {a} × {bo} = {p2}\n- {p1} + {p2} = **{prod}**\n\n"
        f"Double-check: {b} × {at} + {b} × {ao} = {q1} + {q2} = {prod}. Final answer: **{prod}**."
    )
    return TaggedExample(SYS_GENERAL, q, ans, P1_CODE_MATH, 4, "math.mul_steps")


_NAMES = ("Asha", "Ravi", "Mia", "Leo", "Noor", "Kenji", "Sara", "Omar", "Lena", "Tariq")


def _math_level5(r: random.Random) -> TaggedExample:
    kind = r.choice(("change", "distance", "linear", "average", "boxes"))
    if kind == "change":
        nm = r.choice(_NAMES)
        p, q = r.randint(3, 19), r.randint(2, 9)
        m, n = r.randint(2, 6), r.randint(2, 8)
        cost = p * m + q * n
        paid = ((cost // 50) + 1) * 50 + r.choice((0, 50))
        change = paid - cost
        _check(change > 0 and cost == sum([p] * m) + sum([q] * n), "change")
        u = (f"A notebook costs ${p} and a pen costs ${q}. {nm} buys {m} notebooks and {n} pens and pays with ${paid}. "
             f"How much change does {nm} get?")
        a = (f"Notebooks: {m} × ${p} = ${p * m}. Pens: {n} × ${q} = ${q * n}. Total: ${p * m} + ${q * n} = ${cost}.\n"
             f"Change: ${paid} - ${cost} = **${change}**.")
        return TaggedExample(SYS_GENERAL, u, a, P1_CODE_MATH, 5, "math.word")
    if kind == "distance":
        v1, h1, v2, h2 = r.randint(30, 90), r.randint(2, 5), r.randint(30, 90), r.randint(1, 4)
        d1, d2 = v1 * h1, v2 * h2
        _check(d1 + d2 == v1 * h1 + v2 * h2, "distance")
        u = f"A train travels at {v1} km/h for {h1} hours, then at {v2} km/h for {h2} hours. What total distance does it cover?"
        a = f"First part: {v1} × {h1} = {d1} km. Second part: {v2} × {h2} = {d2} km. Total: {d1} + {d2} = **{d1 + d2} km**."
        return TaggedExample(SYS_GENERAL, u, a, P1_CODE_MATH, 5, "math.word")
    if kind == "linear":
        k, x, b = r.randint(2, 12), r.randint(2, 30), r.randint(1, 40)
        sign = r.choice(("+", "-"))
        rhs = k * x + b if sign == "+" else k * x - b
        inv = "Subtract" if sign == "+" else "Add"
        mid = rhs - b if sign == "+" else rhs + b
        _check(mid == k * x and mid // k == x, "linear")
        u = f"Solve for x and verify: {k}x {sign} {b} = {rhs}."
        a = (f"{inv} {b} {'from' if sign == '+' else 'to'} both sides: {k}x = {mid}. Divide by {k}: x = {x}.\n"
             f"Verify: {k} × {x} {sign} {b} = {k * x} {sign} {b} = {rhs}. **x = {x}.**")
        return TaggedExample(SYS_GENERAL, u, a, P1_CODE_MATH, 5, "math.word")
    if kind == "average":
        vals = [r.randint(40, 99) for _ in range(3)]
        need = (-sum(vals)) % 4
        vals.append(r.choice([v for v in range(40, 100) if v % 4 == need % 4]))
        tot = sum(vals)
        _check(tot % 4 == 0, "average divisible")
        u = f"The test scores are {vals[0]}, {vals[1]}, {vals[2]} and {vals[3]}. What is the average score?"
        a = f"Sum: {' + '.join(map(str, vals))} = {tot}. Average: {tot} ÷ 4 = **{tot // 4}**."
        return TaggedExample(SYS_GENERAL, u, a, P1_CODE_MATH, 5, "math.word")
    per, boxes, extra = r.randint(6, 24), r.randint(3, 15), r.randint(1, 20)
    tot = per * boxes + extra
    _check(tot - extra == per * boxes, "boxes")
    u = f"A warehouse has {boxes} boxes with {per} bottles each, plus {extra} loose bottles. How many bottles are there in total?"
    a = f"Boxed: {boxes} × {per} = {per * boxes}. Add loose: {per * boxes} + {extra} = **{tot}** bottles."
    return TaggedExample(SYS_GENERAL, u, a, P1_CODE_MATH, 5, "math.word")


MATH_CATEGORY_LEVEL = {"math.basic": 1, "math.mul": 2, "math.carry": 3, "math.mul_steps": 4, "math.word": 5}
_MATH_LEVEL_CATEGORY = {v: k for k, v in MATH_CATEGORY_LEVEL.items()}

_MATH_LEVELS: dict[int, Callable[[random.Random], TaggedExample]] = {
    1: _math_level1, 2: _math_level2, 3: _math_level3, 4: _math_level4, 5: _math_level5,
}


def generate_math_examples(
    n: int,
    *,
    seed: int,
    holdout: EvalHoldout,
    levels: Sequence[int] = (1, 2, 3, 4, 5),
    categories: Sequence[str] | None = None,
    reserve: bool = False,
    seen_prompts: set[str] | None = None,
) -> list[TaggedExample]:
    """Generate `n` unique verified math examples spread evenly over `levels`, avoiding `holdout`."""
    r = random.Random(seed)
    seen = seen_prompts if seen_prompts is not None else set()
    out: list[TaggedExample] = []
    attempts = 0
    lv_cycle = list(levels)
    if categories is not None:
        lv_cycle = [lv for lv in lv_cycle if MATH_CATEGORY_LEVEL.get(_MATH_LEVEL_CATEGORY.get(lv, ""), lv) in
                    {MATH_CATEGORY_LEVEL[c] for c in categories if c in MATH_CATEGORY_LEVEL}]
        lv_cycle = lv_cycle or sorted({MATH_CATEGORY_LEVEL[c] for c in categories if c in MATH_CATEGORY_LEVEL})
        if not lv_cycle:
            return []
    while len(out) < n and attempts < n * 60:
        attempts += 1
        lv = lv_cycle[len(out) % len(lv_cycle)]
        ex = _MATH_LEVELS[lv](r)
        if categories is not None and ex.category not in categories:
            continue
        key = _norm_prompt(ex.user)
        if key in seen or holdout.blocks(ex.user):
            continue
        seen.add(key)
        out.append(TaggedExample(ex.system, ex.user, ex.assistant, ex.pillar, ex.level, ex.category, reserve))
    return out


# ---------------------------------------------------------------------------
# 3. Verified Python curriculum (levels 1-5)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CodeTask:
    """A Python task with alternative function names, a reference solution and oracle-checked inputs."""

    level: int
    category: str
    names: tuple[str, ...]
    signature: str           # e.g. "{name}(items: list[int], n: int) -> list[int]"
    desc: str                # verb phrase: "returns the last n items of the list"
    solution: str            # full function source using {name}
    oracle: Callable[..., Any]
    inputs: tuple[tuple[Any, ...], ...]
    buggy: str | None = None  # level-5 debugging tasks: the broken version shown in the prompt
    bug_note: str = ""


def _ct(level, category, names, signature, desc, solution, oracle, inputs, buggy=None, bug_note="") -> CodeTask:
    return CodeTask(level, category, tuple(names), signature, desc, solution.strip("\n"), oracle, tuple(inputs), buggy, bug_note)


def _fizz(n: int) -> str:
    return "FizzBuzz" if n % 15 == 0 else "Fizz" if n % 3 == 0 else "Buzz" if n % 5 == 0 else str(n)


def _flatten(x: list) -> list:
    out: list = []
    for v in x:
        out.extend(_flatten(v) if isinstance(v, list) else [v])
    return out


def _rle(s: str) -> str:
    out, i = [], 0
    while i < len(s):
        j = i
        while j < len(s) and s[j] == s[i]:
            j += 1
        out.append(f"{s[i]}{j - i}")
        i = j
    return "".join(out)


def _merge_iv(iv: list[list[int]]) -> list[list[int]]:
    out: list[list[int]] = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return out


def _lower_bound(a: list[int], t: int) -> int:
    for i, v in enumerate(a):
        if v >= t:
            return i
    return len(a)


CODE_TASKS: tuple[CodeTask, ...] = (
    # --- Level 1: variables, indexing, slicing ---
    _ct(1, "code.index", ("last_n", "tail_items"), "{name}(items: list[int], n: int) -> list[int]",
        "returns the last n items of the list (an empty list when n <= 0)",
        "def {name}(items: list[int], n: int) -> list[int]:\n    if n <= 0:\n        return []\n    return items[-n:]",
        lambda items, n: items[-n:] if n > 0 else [], [([1, 2, 3, 4], 2), ([5], 3), ([1, 2], 0), ([], 1)]),
    _ct(1, "code.index", ("first_or_none", "head_or_none"), "{name}(items: list[int]) -> int | None",
        "returns the first element, or None for an empty list",
        "def {name}(items: list[int]) -> int | None:\n    return items[0] if items else None",
        lambda items: items[0] if items else None, [([7, 8],), ([],), ([0],)]),
    _ct(1, "code.index", ("reverse_list", "reversed_copy"), "{name}(items: list[int]) -> list[int]",
        "returns a reversed copy of the list using slicing",
        "def {name}(items: list[int]) -> list[int]:\n    return items[::-1]",
        lambda items: items[::-1], [([1, 2, 3],), ([],), ([4],)]),
    _ct(1, "code.index", ("middle_element", "center_item"), "{name}(items: list[int]) -> int",
        "returns the middle element of a non-empty list (the right-middle one for even lengths)",
        "def {name}(items: list[int]) -> int:\n    return items[len(items) // 2]",
        lambda items: items[len(items) // 2], [([1, 2, 3],), ([1, 2, 3, 4],), ([9],)]),
    _ct(1, "code.index", ("every_other", "even_positions"), "{name}(items: list[int]) -> list[int]",
        "returns the elements at even indices (0, 2, 4, ...)",
        "def {name}(items: list[int]) -> list[int]:\n    return items[::2]",
        lambda items: items[::2], [([1, 2, 3, 4, 5],), ([],), ([1, 2],)]),
    _ct(1, "code.index", ("swap_ends", "swap_first_last"), "{name}(items: list[int]) -> list[int]",
        "returns a copy of the list with the first and last elements swapped",
        "def {name}(items: list[int]) -> list[int]:\n    out = list(items)\n    if len(out) >= 2:\n        out[0], out[-1] = out[-1], out[0]\n    return out",
        lambda items: ([items[-1]] + items[1:-1] + [items[0]]) if len(items) >= 2 else list(items),
        [([1, 2, 3],), ([5],), ([],), ([1, 2],)]),
    # --- Level 2: conditions, loops, functions ---
    _ct(2, "code.loop", ("sum_multiples", "sum_divisible"), "{name}(nums: list[int], k: int) -> int",
        "returns the sum of the numbers that are divisible by k",
        "def {name}(nums: list[int], k: int) -> int:\n    total = 0\n    for x in nums:\n        if x % k == 0:\n            total += x\n    return total",
        lambda nums, k: sum(x for x in nums if x % k == 0), [([1, 2, 3, 4, 6], 2), ([3, 5, 9], 3), ([], 4), ([7], 7)]),
    _ct(2, "code.loop", ("count_positive", "num_positive"), "{name}(nums: list[int]) -> int",
        "counts how many numbers are strictly greater than zero",
        "def {name}(nums: list[int]) -> int:\n    count = 0\n    for x in nums:\n        if x > 0:\n            count += 1\n    return count",
        lambda nums: sum(1 for x in nums if x > 0), [([1, -2, 3, 0],), ([],), ([-1],)]),
    _ct(2, "code.loop", ("max_of_three", "largest_of_three"), "{name}(a: int, b: int, c: int) -> int",
        "returns the largest of three numbers using if/else instead of max()",
        "def {name}(a: int, b: int, c: int) -> int:\n    best = a\n    if b > best:\n        best = b\n    if c > best:\n        best = c\n    return best",
        lambda a, b, c: max(a, b, c), [(1, 2, 3), (3, 2, 1), (-1, -5, -2), (4, 4, 1)]),
    _ct(2, "code.loop", ("clamp", "clip_value"), "{name}(x: int, lo: int, hi: int) -> int",
        "limits x to the inclusive range [lo, hi]",
        "def {name}(x: int, lo: int, hi: int) -> int:\n    if x < lo:\n        return lo\n    if x > hi:\n        return hi\n    return x",
        lambda x, lo, hi: min(max(x, lo), hi), [(5, 0, 10), (-3, 0, 10), (12, 0, 10)]),
    _ct(2, "code.loop", ("fizzbuzz_word", "fizzbuzz_value"), "{name}(n: int) -> str",
        "returns 'FizzBuzz' for multiples of 15, 'Fizz' for multiples of 3, 'Buzz' for multiples of 5, otherwise str(n)",
        "def {name}(n: int) -> str:\n    if n % 15 == 0:\n        return \"FizzBuzz\"\n    if n % 3 == 0:\n        return \"Fizz\"\n    if n % 5 == 0:\n        return \"Buzz\"\n    return str(n)",
        _fizz, [(15,), (9,), (10,), (7,)]),
    _ct(2, "code.loop", ("factorial_iter", "iterative_factorial"), "{name}(n: int) -> int",
        "returns n! computed with a loop (0! is 1)",
        "def {name}(n: int) -> int:\n    result = 1\n    for i in range(2, n + 1):\n        result *= i\n    return result",
        math.factorial, [(0,), (1,), (5,), (7,)]),
    _ct(2, "code.loop", ("count_in_range", "count_between"), "{name}(nums: list[int], lo: int, hi: int) -> int",
        "counts the numbers in the inclusive range [lo, hi]",
        "def {name}(nums: list[int], lo: int, hi: int) -> int:\n    return sum(1 for x in nums if lo <= x <= hi)",
        lambda nums, lo, hi: sum(1 for x in nums if lo <= x <= hi), [([1, 5, 10, 15], 5, 10), ([], 0, 1)]),
    _ct(2, "code.loop", ("letter_grade", "score_to_grade"), "{name}(score: int) -> str",
        "returns 'A' for 90+, 'B' for 80-89, 'C' for 70-79 and 'F' otherwise",
        "def {name}(score: int) -> str:\n    if score >= 90:\n        return \"A\"\n    if score >= 80:\n        return \"B\"\n    if score >= 70:\n        return \"C\"\n    return \"F\"",
        lambda s: "A" if s >= 90 else "B" if s >= 80 else "C" if s >= 70 else "F", [(95,), (85,), (70,), (12,)]),
    # --- Level 3: strings & list manipulation ---
    _ct(3, "code.string", ("normalize_alnum", "clean_text"), "{name}(s: str) -> str",
        "lowercases the string and keeps only alphanumeric characters",
        "def {name}(s: str) -> str:\n    return \"\".join(c.lower() for c in s if c.isalnum())",
        lambda s: "".join(c.lower() for c in s if c.isalnum()), [("Hi, There!",), ("",), ("A1 b2",)]),
    _ct(3, "code.string", ("is_mirror_phrase", "reads_same_backwards"), "{name}(text: str) -> bool",
        "checks whether the text reads the same backwards when spaces are removed and case is ignored",
        "def {name}(text: str) -> bool:\n    cleaned = text.replace(\" \", \"\").lower()\n    return cleaned == cleaned[::-1]",
        lambda t: t.replace(" ", "").lower() == t.replace(" ", "").lower()[::-1], [("Never odd or even",), ("abc",), ("",)]),
    _ct(3, "code.string", ("is_palindrome_number", "number_is_palindrome"), "{name}(n: int) -> bool",
        "checks whether a non-negative integer reads the same backwards",
        "def {name}(n: int) -> bool:\n    s = str(n)\n    return s == s[::-1]",
        lambda n: str(n) == str(n)[::-1], [(121,), (123,), (7,), (1001,)]),
    _ct(3, "code.string", ("count_char", "char_count"), "{name}(s: str, ch: str) -> int",
        "counts occurrences of the character ch in s, ignoring case",
        "def {name}(s: str, ch: str) -> int:\n    return s.lower().count(ch.lower())",
        lambda s, ch: s.lower().count(ch.lower()), [("Banana", "a"), ("ABBA", "b"), ("", "x")]),
    _ct(3, "code.string", ("capitalize_words", "title_words"), "{name}(s: str) -> str",
        "capitalizes the first letter of every space-separated word",
        "def {name}(s: str) -> str:\n    return \" \".join(w[:1].upper() + w[1:] for w in s.split(\" \"))",
        lambda s: " ".join(w[:1].upper() + w[1:] for w in s.split(" ")), [("hello world",), ("a",), ("x yz",)]),
    _ct(3, "code.string", ("remove_vowels", "strip_vowels"), "{name}(s: str) -> str",
        "removes every vowel (a, e, i, o, u in either case)",
        "def {name}(s: str) -> str:\n    return \"\".join(c for c in s if c.lower() not in \"aeiou\")",
        lambda s: "".join(c for c in s if c.lower() not in "aeiou"), [("Education",), ("xyz",), ("",)]),
    _ct(3, "code.string", ("unique_sorted", "sorted_unique"), "{name}(nums: list[int]) -> list[int]",
        "returns the distinct numbers in ascending order",
        "def {name}(nums: list[int]) -> list[int]:\n    return sorted(set(nums))",
        lambda nums: sorted(set(nums)), [([3, 1, 3, 2],), ([],)]),
    _ct(3, "code.string", ("longest_word", "first_longest_word"), "{name}(text: str) -> str",
        "returns the first longest space-separated word (empty string for empty text)",
        "def {name}(text: str) -> str:\n    best = \"\"\n    for w in text.split():\n        if len(w) > len(best):\n            best = w\n    return best",
        lambda t: max(t.split(), key=len) if t.split() else "", [("a bb ccc dd",), ("",), ("hi yo",)]),
    _ct(3, "code.string", ("pairwise_sum", "elementwise_sum"), "{name}(a: list[int], b: list[int]) -> list[int]",
        "returns the element-wise sums of two equal-length lists",
        "def {name}(a: list[int], b: list[int]) -> list[int]:\n    return [x + y for x, y in zip(a, b)]",
        lambda a, b: [x + y for x, y in zip(a, b)], [([1, 2], [3, 4]), ([], [])]),
    # --- Level 4: searching, sorting, recursion ---
    _ct(4, "code.search", ("linear_search", "index_of"), "{name}(items: list[int], target: int) -> int",
        "returns the index of the first occurrence of target, or -1 if it is absent",
        "def {name}(items: list[int], target: int) -> int:\n    for i, x in enumerate(items):\n        if x == target:\n            return i\n    return -1",
        lambda items, t: items.index(t) if t in items else -1, [([4, 2, 7], 7), ([4, 2], 9), ([], 1)]),
    _ct(4, "code.search", ("lower_bound", "first_at_least"), "{name}(arr: list[int], target: int) -> int",
        "uses binary search on a sorted list to return the first index whose value is >= target (len(arr) if none)",
        "def {name}(arr: list[int], target: int) -> int:\n    lo, hi = 0, len(arr)\n    while lo < hi:\n        mid = (lo + hi) // 2\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid\n    return lo",
        _lower_bound, [([1, 3, 5, 7], 4), ([1, 3, 5, 7], 0), ([1, 3, 5, 7], 9), ([], 3)]),
    _ct(4, "code.search", ("find_sorted_index", "search_sorted"), "{name}(arr: list[int], target: int) -> int",
        "uses binary search on a sorted list and returns the index of target or -1",
        "def {name}(arr: list[int], target: int) -> int:\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1",
        lambda a, t: a.index(t) if t in a else -1, [([2, 4, 6, 8, 10], 8), ([2, 4, 6], 2), ([2, 4, 6], 5), ([], 1)]),
    _ct(4, "code.search", ("insertion_sort", "sort_by_insertion"), "{name}(nums: list[int]) -> list[int]",
        "returns a new ascending list using insertion sort",
        "def {name}(nums: list[int]) -> list[int]:\n    out = list(nums)\n    for i in range(1, len(out)):\n        key = out[i]\n        j = i - 1\n        while j >= 0 and out[j] > key:\n            out[j + 1] = out[j]\n            j -= 1\n        out[j + 1] = key\n    return out",
        sorted, [([3, 1, 2],), ([],), ([5, -1, 5, 0],)]),
    _ct(4, "code.recursion", ("sum_digits", "digit_sum"), "{name}(n: int) -> int",
        "recursively returns the sum of the decimal digits of a non-negative integer",
        "def {name}(n: int) -> int:\n    if n < 10:\n        return n\n    return n % 10 + {name}(n // 10)",
        lambda n: sum(int(c) for c in str(n)), [(0,), (9,), (1234,), (505,)]),
    _ct(4, "code.recursion", ("power", "int_power"), "{name}(base: int, exp: int) -> int",
        "recursively computes base ** exp for exp >= 0",
        "def {name}(base: int, exp: int) -> int:\n    if exp == 0:\n        return 1\n    return base * {name}(base, exp - 1)",
        lambda b, e: b ** e, [(2, 10), (5, 0), (3, 3)]),
    _ct(4, "code.recursion", ("flatten", "deep_flatten"), "{name}(nested: list) -> list",
        "recursively flattens arbitrarily nested lists into one flat list",
        "def {name}(nested: list) -> list:\n    out = []\n    for x in nested:\n        if isinstance(x, list):\n            out.extend({name}(x))\n        else:\n            out.append(x)\n    return out",
        _flatten, [([1, [2, [3, 4]], 5],), ([],), ([[[]]],)]),
    _ct(4, "code.recursion", ("gcd_recursive", "euclid_gcd"), "{name}(a: int, b: int) -> int",
        "recursively computes the greatest common divisor with Euclid's algorithm",
        "def {name}(a: int, b: int) -> int:\n    if b == 0:\n        return abs(a)\n    return {name}(b, a % b)",
        math.gcd, [(48, 18), (7, 3), (0, 5)]),
    # --- Level 5: complete algorithms ---
    _ct(5, "code.algo", ("run_length_encode", "rle_encode"), "{name}(s: str) -> str",
        "run-length encodes the string, e.g. 'aaabcc' -> 'a3b1c2'",
        "def {name}(s: str) -> str:\n    out = []\n    i = 0\n    while i < len(s):\n        j = i\n        while j < len(s) and s[j] == s[i]:\n            j += 1\n        out.append(f\"{{s[i]}}{{j - i}}\")\n        i = j\n    return \"\".join(out)",
        _rle, [("aaabcc",), ("",), ("z",)]),
    _ct(5, "code.algo", ("merge_intervals", "merge_ranges"), "{name}(intervals: list[list[int]]) -> list[list[int]]",
        "merges overlapping [start, end] intervals and returns them sorted by start",
        "def {name}(intervals: list[list[int]]) -> list[list[int]]:\n    out: list[list[int]] = []\n    for start, end in sorted(intervals):\n        if out and start <= out[-1][1]:\n            out[-1][1] = max(out[-1][1], end)\n        else:\n            out.append([start, end])\n    return out",
        _merge_iv, [([[1, 3], [2, 6], [8, 10]],), ([],), ([[5, 6], [1, 2]],)]),
    _ct(5, "code.algo", ("transpose", "transpose_matrix"), "{name}(matrix: list[list[int]]) -> list[list[int]]",
        "returns the transpose of a rectangular matrix",
        "def {name}(matrix: list[list[int]]) -> list[list[int]]:\n    return [list(row) for row in zip(*matrix)]",
        lambda m: [list(r) for r in zip(*m)], [([[1, 2, 3], [4, 5, 6]],), ([],)]),
    _ct(5, "code.algo", ("move_zeros", "zeros_to_end"), "{name}(nums: list[int]) -> list[int]",
        "returns a copy with all zeros moved to the end, keeping the order of other numbers",
        "def {name}(nums: list[int]) -> list[int]:\n    non_zero = [x for x in nums if x != 0]\n    return non_zero + [0] * (len(nums) - len(non_zero))",
        lambda nums: [x for x in nums if x != 0] + [0] * nums.count(0), [([0, 1, 0, 3, 12],), ([],), ([0],)]),
    # --- Level 5: debugging (syntax/logic repair) ---
    _ct(5, "code.debug", ("sum_list",), "{name}(nums: list[int]) -> int", "returns the sum of all numbers",
        "def {name}(nums: list[int]) -> int:\n    total = 0\n    for i in range(len(nums)):\n        total += nums[i]\n    return total",
        sum, [([1, 2, 3],), ([],), ([5],)],
        buggy="def {name}(nums: list[int]) -> int:\n    total = 0\n    for i in range(1, len(nums)):\n        total += nums[i]\n    return total",
        bug_note="The loop started at index 1 and skipped the first element; it must start at 0."),
    _ct(5, "code.debug", ("is_even",), "{name}(n: int) -> bool", "returns True when n is even",
        "def {name}(n: int) -> bool:\n    return n % 2 == 0",
        lambda n: n % 2 == 0, [(4,), (7,), (0,)],
        buggy="def {name}(n: int) -> bool\n    return n % 2 = 0",
        bug_note="The `def` line was missing its colon and `=` (assignment) was used instead of `==` (comparison)."),
    _ct(5, "code.debug", ("find_sorted",), "{name}(arr: list[int], target: int) -> int",
        "binary-searches a sorted list and returns the index of target or -1",
        "def {name}(arr: list[int], target: int) -> int:\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1",
        lambda a, t: a.index(t) if t in a else -1, [([1, 3, 5, 7], 7), ([1, 3, 5, 7], 4), ([], 2)],
        buggy="def {name}(arr: list[int], target: int) -> int:\n    lo, hi = 0, len(arr)\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid\n        else:\n            hi = mid - 1\n    return -1",
        bug_note="`hi` must start at len(arr) - 1 (index out of range otherwise) and `lo` must move to mid + 1 (infinite loop otherwise)."),
    _ct(5, "code.debug", ("same_ignoring_case",), "{name}(a: str, b: str) -> bool",
        "checks whether two strings are equal when case is ignored",
        "def {name}(a: str, b: str) -> bool:\n    return a.lower() == b.lower()",
        lambda a, b: a.lower() == b.lower(), [("Abc", "aBC"), ("a", "b")],
        buggy="def {name}(a: str, b: str) -> bool:\n    return a.lower == b.lower",
        bug_note="`a.lower` is the method object; it must be called as `a.lower()`."),
    _ct(5, "code.debug", ("average",), "{name}(nums: list[float]) -> float",
        "returns the mean of the list, or 0.0 for an empty list",
        "def {name}(nums: list[float]) -> float:\n    if not nums:\n        return 0.0\n    return sum(nums) / len(nums)",
        lambda nums: (sum(nums) / len(nums)) if nums else 0.0, [([2, 4],), ([],), ([5],)],
        buggy="def {name}(nums: list[float]) -> float:\n    return sum(nums) / len(nums)",
        bug_note="An empty list caused ZeroDivisionError; return 0.0 first."),
)

_CODE_PHRASINGS_MAIN = (
    "Write a Python function `{sig}` that {desc}.",
    "Implement `{sig}` in Python so that it {desc}.",
    "Write a concise Python function `{sig}` which {desc}. Keep it short.",
)
_CODE_PHRASINGS_RESERVE = (
    "Create a Python function `{sig}` that {desc}. Return only the code.",
    "In Python, define `{sig}`: it {desc}.",
)
_DEBUG_PHRASINGS_MAIN = ("Fix the bug in this Python function. It should {desc}.\n```python\n{buggy}\n```",)
_DEBUG_PHRASINGS_RESERVE = ("This function is broken. Repair it so it {desc}.\n```python\n{buggy}\n```",)


def verify_code_solution(source: str, fn_name: str, oracle: Callable[..., Any], inputs: Sequence[tuple[Any, ...]]) -> None:
    """Execute a reference solution (written in this module, never model output) against its oracle."""
    ns: dict[str, Any] = {}
    exec(compile(source, f"<curriculum:{fn_name}>", "exec"), ns)  # noqa: S102 - trusted, module-authored source
    fn = ns[fn_name]
    for args in inputs:
        got = fn(*[json.loads(json.dumps(a)) for a in args])
        exp = oracle(*[json.loads(json.dumps(a)) for a in args])
        _check(got == exp, f"{fn_name}{args}: got {got!r}, expected {exp!r}")


def _render_code_task(task: CodeTask, name: str, phrasing: str, reserve: bool) -> TaggedExample:
    sig = task.signature.format(name=name)
    sol = task.solution.replace("{name}", name).replace("{{", "{").replace("}}", "}")
    verify_code_solution(sol, name, task.oracle, task.inputs)
    if task.buggy is not None:
        buggy = task.buggy.replace("{name}", name)
        user = phrasing.format(desc=task.desc, buggy=buggy)
        ans = f"{task.bug_note}\n\n```python\n{sol}\n```"
    else:
        user = phrasing.format(sig=sig, desc=task.desc)
        ans = f"```python\n{sol}\n```"
    return TaggedExample(SYS_PY, user, ans, P1_CODE_MATH, task.level, task.category, reserve)


def generate_code_examples(
    *,
    holdout: EvalHoldout,
    reserve: bool = False,
    categories: Sequence[str] | None = None,
    tasks: Sequence[CodeTask] = CODE_TASKS,
) -> list[TaggedExample]:
    """All verified variants (names x phrasings); `reserve=True` uses phrasings disjoint from the main set."""
    out: list[TaggedExample] = []
    for task in tasks:
        if categories is not None and task.category not in categories:
            continue
        if task.buggy is not None:
            phrasings = _DEBUG_PHRASINGS_RESERVE if reserve else _DEBUG_PHRASINGS_MAIN
        else:
            phrasings = _CODE_PHRASINGS_RESERVE if reserve else _CODE_PHRASINGS_MAIN
        for name in task.names:
            if name in holdout.function_names:
                continue
            for ph in phrasings:
                ex = _render_code_task(task, name, ph, reserve)
                if not holdout.blocks(ex.user):
                    out.append(ex)
    return out


# ---------------------------------------------------------------------------
# 4. Independent held-out P1 validation set (never trained on)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class HeldoutItem:
    item_id: str
    category: str
    system: str
    user: str
    kind: str                       # "math" | "code"
    expected: int | None = None     # math
    fn_name: str = ""               # code
    tests: tuple[tuple[tuple[Any, ...], Any], ...] = ()
    max_tokens: int = 220


# Whole tasks reserved for validation only: none of these names or behaviours appear in training.
_HELDOUT_CODE_TASKS: tuple[tuple[str, str, str, str, Callable[..., Any], tuple[tuple[Any, ...], ...]], ...] = (
    ("code.index", "second_item", "second_item(items: list[int]) -> int | None",
     "returns the second element, or None if the list has fewer than two items",
     lambda items: items[1] if len(items) >= 2 else None, (([4, 5, 6],), ([1],), ([],))),
    ("code.loop", "count_odd", "count_odd(nums: list[int]) -> int", "counts the odd numbers in the list",
     lambda nums: sum(1 for x in nums if x % 2), (([1, 2, 3, 5],), ([],), ([2, 4],))),
    ("code.string", "is_clean_palindrome", "is_clean_palindrome(text: str) -> bool",
     "checks whether the text is a palindrome when case is ignored and only letters and digits are kept",
     lambda t: (lambda c: c == c[::-1])("".join(ch.lower() for ch in t if ch.isalnum())),
     (("No 'x' in Nixon",), ("Hello",), ("12a21",))),
    ("code.string", "count_words", "count_words(text: str) -> int", "counts the whitespace-separated words",
     lambda t: len(t.split()), (("a b  c",), ("",), ("one",))),
    ("code.search", "index_in_sorted", "index_in_sorted(values: list[int], x: int) -> int",
     "finds x in an ascending list with binary search and returns its index or -1",
     lambda v, x: v.index(x) if x in v else -1, (([1, 4, 9, 16, 25], 16), ([1, 4, 9], 2), ([], 3), ([5], 5))),
    ("code.search", "is_sorted_asc", "is_sorted_asc(nums: list[int]) -> bool",
     "returns True when the list is in non-decreasing order",
     lambda nums: all(a <= b for a, b in zip(nums, nums[1:])), (([1, 2, 2, 5],), ([3, 1],), ([],))),
    ("code.recursion", "reverse_digits", "reverse_digits(n: int) -> int",
     "returns the non-negative integer with its decimal digits reversed (e.g. 1230 -> 321)",
     lambda n: int(str(n)[::-1]), ((1230,), (7,), (456,))),
    ("code.algo", "remove_adjacent_duplicates", "remove_adjacent_duplicates(items: list[int]) -> list[int]",
     "collapses runs of equal adjacent values into one value",
     lambda items: [x for i, x in enumerate(items) if i == 0 or items[i - 1] != x], (([1, 1, 2, 2, 2, 1],), ([],), ([3],))),
)


def heldout_code_function_names() -> frozenset[str]:
    return frozenset(t[1] for t in _HELDOUT_CODE_TASKS)


def build_heldout_p1_set(n: int, *, seed: int, holdout: EvalHoldout) -> list[HeldoutItem]:
    """Build a deterministic held-out P1 set: ~half math (levels 2-5), ~half whole unseen code tasks."""
    if n <= 0:
        return []
    n_code = min(len(_HELDOUT_CODE_TASKS), n // 2)
    n_math = n - n_code
    items: list[HeldoutItem] = []
    math_ex = generate_math_examples(n_math, seed=seed, holdout=holdout, levels=(2, 3, 4, 5, 4))
    for i, ex in enumerate(math_ex):
        exp = _final_int(ex.assistant)
        _check(exp is not None, f"held-out math answer for {ex.user!r}")
        items.append(HeldoutItem(f"ho_math_{i}", ex.category, ex.system, ex.user, "math", expected=exp, max_tokens=220))
    for cat, fn, sig, desc, oracle, inputs in _HELDOUT_CODE_TASKS[:n_code]:
        tests = tuple((args, json.loads(json.dumps(oracle(*args)))) for args in inputs)
        items.append(HeldoutItem(f"ho_{fn}", cat, SYS_PY, f"Write a concise Python function `{sig}` that {desc}.",
                                 "code", fn_name=fn, tests=tests, max_tokens=260))
    return items


def heldout_as_holdout(items: Sequence[HeldoutItem]) -> EvalHoldout:
    """Everything the held-out validation set asks about, so training never sees it."""
    return EvalHoldout.from_prompts(it.user for it in items).merge(
        EvalHoldout(function_names=heldout_code_function_names())
    )


_BOLD_INT_RE = re.compile(r"\*\*\s*\$?(-?\d[\d,]*)")
_INT_RE = re.compile(r"-?\d[\d,]*")


def _final_int(text: str) -> int | None:
    """The answer's final integer: last bold number if any, else the last number in the text."""
    bold = _BOLD_INT_RE.findall(text)
    src = bold if bold else _INT_RE.findall(text)
    for tok in reversed(src):
        tok = tok.replace(",", "").rstrip(".")
        if re.fullmatch(r"-?\d+", tok):
            return int(tok)
    return None


def score_math_answer(answer: str, expected: int) -> bool:
    got = _final_int(answer)
    return got is not None and got == int(expected)


def extract_code_block(text: str) -> str | None:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1)
    if "def " in text:
        return text[text.index("def "):]
    return None


_HARNESS = r"""
import json, sys
p = json.loads(sys.stdin.read())
ns = {}
try:
    exec(compile(p["code"], "<candidate>", "exec"), ns)
except SyntaxError:
    print(json.dumps({"status": "syntax", "passed": 0})); sys.exit(0)
except Exception:
    print(json.dumps({"status": "error", "passed": 0})); sys.exit(0)
fn = ns.get(p["fn"])
if not callable(fn):
    print(json.dumps({"status": "missing", "passed": 0})); sys.exit(0)
passed = 0
for args, exp in p["tests"]:
    try:
        if json.loads(json.dumps(fn(*args))) == exp:
            passed += 1
    except Exception:
        pass
print(json.dumps({"status": "ok", "passed": passed}))
"""


def run_code_tests(code: str | None, fn_name: str, tests: Sequence[tuple[tuple[Any, ...], Any]], *, timeout_s: float = 5.0) -> tuple[str, float]:
    """Run model-generated code in an isolated subprocess (`python -I`, empty env, temp cwd, timeout).

    Returns `(status, fraction_of_tests_passed)` where status is one of
    `ok | syntax | error | missing | no_code | timeout | crash`.
    """
    if not code or not code.strip():
        return "no_code", 0.0
    payload = json.dumps({"code": code, "fn": fn_name, "tests": [[list(a), e] for a, e in tests]})
    with tempfile.TemporaryDirectory(prefix="p1_heldout_") as tmp:
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-S", "-c", _HARNESS],
                input=payload, capture_output=True, text=True, timeout=timeout_s, cwd=tmp,
                env={"PATH": os.environ.get("PATH", "/usr/bin:/bin")},
            )
        except subprocess.TimeoutExpired:
            return "timeout", 0.0
    try:
        res = json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:
        return "crash", 0.0
    return str(res.get("status", "crash")), float(res.get("passed", 0)) / max(len(tests), 1)


@dataclass
class HeldoutResult:
    score: float
    per_item: dict[str, float] = field(default_factory=dict)
    per_category: dict[str, float] = field(default_factory=dict)
    failing_categories: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": round(float(self.score), 4),
            "per_category": {k: round(float(v), 3) for k, v in sorted(self.per_category.items())},
            "failing_categories": sorted(self.failing_categories),
        }


def score_heldout(items: Sequence[HeldoutItem], answers: Sequence[str], *, pass_threshold: float = 1.0) -> HeldoutResult:
    """Score held-out answers; a code answer with a syntax error/missing code also flags `code.debug`."""
    per_item: dict[str, float] = {}
    cats: dict[str, list[float]] = {}
    failing: set[str] = set()
    for it, ans in zip(items, answers):
        if it.kind == "math":
            sc = 1.0 if (it.expected is not None and score_math_answer(ans, it.expected)) else 0.0
        else:
            status, sc = run_code_tests(extract_code_block(ans), it.fn_name, it.tests)
            if status in ("syntax", "no_code", "missing"):
                failing.add("code.debug")
        per_item[it.item_id] = sc
        cats.setdefault(it.category, []).append(sc)
        if sc < pass_threshold:
            failing.add(it.category)
    per_cat = {k: sum(v) / len(v) for k, v in cats.items()}
    total = sum(per_item.values()) / max(len(per_item), 1)
    return HeldoutResult(total, per_item, per_cat, sorted(failing))


def failing_categories_from_eval(per_case: dict[str, float], *, threshold: float = 0.8) -> list[str]:
    out: set[str] = set()
    for case_id, sc in per_case.items():
        if float(sc) < threshold:
            out.update(EVAL_CASE_CATEGORIES.get(case_id, ()))
    return sorted(out)


# ---------------------------------------------------------------------------
# 5. Full P1 curriculum assembly
# ---------------------------------------------------------------------------

def build_p1_curriculum(
    n_examples: int,
    *,
    seed: int,
    holdout: EvalHoldout,
    remediation_per_category: int = 50,
    code_fraction: float = 0.4,
) -> list[TaggedExample]:
    """Main curriculum (`n_examples`, math + code across levels 1-5) followed by the remediation reserve."""
    seen: set[str] = set()
    code_main = generate_code_examples(holdout=holdout, reserve=False)
    rng = random.Random(seed)
    rng.shuffle(code_main)
    n_code = min(len(code_main), int(round(n_examples * code_fraction)))
    code_main = code_main[:n_code]
    seen.update(_norm_prompt(e.user) for e in code_main)
    math_main = generate_math_examples(max(0, n_examples - n_code), seed=seed, holdout=holdout, seen_prompts=seen)
    out = code_main + math_main

    if remediation_per_category > 0:
        for i, cat in enumerate(MATH_CATEGORIES):
            out.extend(
                generate_math_examples(remediation_per_category, seed=seed + 1000 + i, holdout=holdout,
                                       categories=(cat,), reserve=True, seen_prompts=seen)
            )
        code_res = generate_code_examples(holdout=holdout, reserve=True)
        by_cat: dict[str, list[TaggedExample]] = {}
        for ex in code_res:
            by_cat.setdefault(ex.category, []).append(ex)
        for cat in sorted(by_cat):
            out.extend(by_cat[cat][:remediation_per_category])
    return out


def corpus_fingerprint(examples: Sequence[TaggedExample]) -> str:
    h = hashlib.sha256()
    for ex in examples:
        h.update(json.dumps([ex.system, ex.user, ex.assistant, ex.pillar, ex.level, ex.category, ex.reserve]).encode("utf-8"))
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------
# 6. Token labels, curriculum phases & pillar-mix sampler
# ---------------------------------------------------------------------------

@dataclass
class TokenLabels:
    """Per-token labels aligned with the flattened teacher cache."""

    pillar: np.ndarray     # (N,) int8
    level: np.ndarray      # (N,) int8
    category: np.ndarray   # (N,) int16 index into `categories`
    reserve: np.ndarray    # (N,) bool
    categories: list[str]

    @classmethod
    def from_sequences(cls, examples: Sequence[TaggedExample], seq_lens: Sequence[int]) -> "TokenLabels":
        cats = sorted({ex.category for ex in examples})
        cid = {c: i for i, c in enumerate(cats)}
        n = int(sum(seq_lens))
        pil = np.zeros((n,), dtype=np.int8)
        lvl = np.zeros((n,), dtype=np.int8)
        cat = np.zeros((n,), dtype=np.int16)
        res = np.zeros((n,), dtype=bool)
        off = 0
        for ex, L in zip(examples, seq_lens):
            pil[off:off + L] = ex.pillar
            lvl[off:off + L] = ex.level
            cat[off:off + L] = cid[ex.category]
            res[off:off + L] = ex.reserve
            off += L
        return cls(pil, lvl, cat, res, cats)

    @classmethod
    def uniform(cls, n: int) -> "TokenLabels":
        return cls(np.zeros((n,), np.int8), np.zeros((n,), np.int8), np.zeros((n,), np.int16), np.zeros((n,), bool), ["base"])

    def category_ids(self, names: Iterable[str]) -> np.ndarray:
        idx = {c: i for i, c in enumerate(self.categories)}
        return np.asarray(sorted(idx[n] for n in names if n in idx), dtype=np.int16)

    def counts(self) -> dict[str, int]:
        out = {f"P{p}": int(np.sum((self.pillar == p) & ~self.reserve)) for p in range(NUM_PILLARS)}
        out["reserve"] = int(np.sum(self.reserve))
        return out


@dataclass(frozen=True)
class CurriculumPhase:
    name: str
    max_level: int                       # P1 curriculum tokens with level > max_level are excluded
    pillar_mix: tuple[float, ...] | None  # None = natural corpus distribution
    boost_failures: bool
    frac: float


def build_phase_plan(
    *,
    curriculum: bool,
    pillar_mix: tuple[float, ...] | None,
    mixed_phase_mix: tuple[float, ...] | None = None,
    phase_fracs: Sequence[float] = (0.15, 0.15, 0.25, 0.20, 0.25),
) -> list[CurriculumPhase]:
    """Fundamentals -> Intermediate -> Advanced -> Error correction -> Mixed review.

    `mixed_phase_mix=None` reuses `pillar_mix` for the final mixed phase so the overall P1 share
    stays at the configured ratio; pass e.g. `(0.25,) * 4` for a balanced final review instead.
    """
    if mixed_phase_mix is None:
        mixed_phase_mix = pillar_mix
    if not curriculum:
        return [CurriculumPhase("all", 5, pillar_mix, True, 1.0)]
    names = ("fundamentals", "intermediate", "advanced", "error_correction", "mixed")
    max_lv = (2, 3, 5, 5, 5)
    boost = (False, False, False, True, True)
    mixes = (pillar_mix, pillar_mix, pillar_mix, pillar_mix, mixed_phase_mix)
    fr = list(phase_fracs) + [0.0] * (5 - len(phase_fracs))
    s = sum(fr[:5]) or 1.0
    return [CurriculumPhase(names[i], max_lv[i], mixes[i], boost[i], fr[i] / s) for i in range(5) if fr[i] > 0]


class PillarMixSampler:
    """Draws mini-batch index plans with explicit pillar ratios, curriculum gating and failure boosting."""

    def __init__(
        self,
        labels: TokenLabels,
        *,
        failing_categories: Iterable[str] = (),
        failure_boost: float = 3.0,
        max_pillar_repeat: float = 8.0,
    ):
        self.labels = labels
        self.failing_ids = labels.category_ids(failing_categories)
        self.failure_boost = float(failure_boost)
        # A pillar whose pool is tiny (e.g. ~1.3K P0 tokens vs a 135K-token epoch) would otherwise be
        # repeated ~15x per epoch to hit its share; cap repeats and hand the excess to the other pillars.
        self.max_pillar_repeat = float(max_pillar_repeat)
        self._base = ~labels.reserve

    @property
    def epoch_tokens(self) -> int:
        """Size of one epoch: every non-reserve token once."""
        return int(np.sum(self._base))

    def _eligible(self, phase: CurriculumPhase) -> tuple[np.ndarray, np.ndarray]:
        lab = self.labels
        level_ok = (lab.pillar != P1_CODE_MATH) | (lab.level == 0) | (lab.level <= phase.max_level)
        elig = self._base & level_ok
        w = np.ones((len(lab.pillar),), dtype=np.float64)
        if phase.boost_failures and self.failing_ids.size:
            failing = np.isin(lab.category, self.failing_ids)
            elig = elig | (lab.reserve & failing)
            w[failing] *= self.failure_boost
        return elig, w

    def epoch_order(self, phase: CurriculumPhase, rng: np.random.Generator) -> np.ndarray:
        lab = self.labels
        elig, w = self._eligible(phase)
        n_epoch = max(1, self.epoch_tokens)
        if phase.pillar_mix is None:
            idx = np.flatnonzero(elig)
            ww = w[idx]
            share = {None: (idx, ww, 1.0)}
        else:
            mix = np.asarray(list(phase.pillar_mix) + [0.0] * (NUM_PILLARS - len(phase.pillar_mix)), dtype=np.float64)[:NUM_PILLARS]
            pools = {p: np.flatnonzero(elig & (lab.pillar == p)) for p in range(NUM_PILLARS)}
            avail = np.array([mix[p] if pools[p].size else 0.0 for p in range(NUM_PILLARS)])
            if avail.sum() <= 0:
                idx = np.flatnonzero(elig)
                share = {None: (idx, w[idx], 1.0)}
            else:
                avail = self._cap_shares(avail / avail.sum(), np.array([pools[p].size for p in range(NUM_PILLARS)]), n_epoch)
                share = {p: (pools[p], w[pools[p]], float(avail[p])) for p in range(NUM_PILLARS) if avail[p] > 0}
        parts: list[np.ndarray] = []
        for _p, (idx, ww, frac) in share.items():
            if idx.size == 0:
                continue
            expected = n_epoch * frac * ww / ww.sum()
            cnt = np.floor(expected).astype(np.int64)
            cnt += (rng.random(idx.size) < (expected - cnt)).astype(np.int64)
            parts.append(np.repeat(idx, cnt))
        order = np.concatenate(parts) if parts else np.flatnonzero(elig)
        rng.shuffle(order)
        return order

    def _cap_shares(self, shares: np.ndarray, pool_sizes: np.ndarray, n_epoch: int) -> np.ndarray:
        """Water-fill: no pillar is drawn more than `max_pillar_repeat` times its pool size per epoch."""
        if self.max_pillar_repeat <= 0:
            return shares
        cap = self.max_pillar_repeat * pool_sizes.astype(np.float64) / max(n_epoch, 1)
        out = shares.copy()
        for _ in range(NUM_PILLARS):
            over = out > cap + 1e-12
            if not np.any(over):
                break
            excess = float(np.sum(out[over] - cap[over]))
            out[over] = cap[over]
            free = (~over) & (out > 0) & (out < cap - 1e-12)
            if not np.any(free):
                break
            out[free] += excess * out[free] / np.sum(out[free])
        return out

    def realized_shares(self, phase: CurriculumPhase) -> np.ndarray:
        """Expected per-pillar token share of one epoch of `phase` after repeat capping."""
        elig, _w = self._eligible(phase)
        sizes = np.array([np.sum(elig & (self.labels.pillar == p)) for p in range(NUM_PILLARS)])
        if phase.pillar_mix is None:
            return sizes / max(sizes.sum(), 1)
        mix = np.asarray(list(phase.pillar_mix) + [0.0] * NUM_PILLARS, dtype=np.float64)[:NUM_PILLARS]
        mix = np.where(sizes > 0, mix, 0.0)
        mix = mix / max(mix.sum(), 1e-12)
        out = self._cap_shares(mix, sizes, max(1, self.epoch_tokens))
        return out / max(out.sum(), 1e-12)

    def batch_plan(self, phases: Sequence[CurriculumPhase], total_steps: int, batch_size: int, rng: np.random.Generator) -> list[np.ndarray]:
        """`total_steps` batches split across phases; each epoch order keeps its final partial batch."""
        plan: list[np.ndarray] = []
        alloc = [int(round(ph.frac * total_steps)) for ph in phases]
        if phases:
            alloc[-1] = max(0, total_steps - sum(alloc[:-1]))
        B = max(1, int(batch_size))
        for ph, n_steps in zip(phases, alloc):
            done = 0
            while done < n_steps:
                order = self.epoch_order(ph, rng)
                if order.size == 0:
                    break
                for s0 in range(0, order.size, B):
                    if done >= n_steps:
                        break
                    plan.append(order[s0:s0 + B])
                    done += 1
        return plan


def auto_steps_per_layer(epoch_tokens: int, batch_size: int, epochs: float) -> int:
    """`ceil(tokens / batch) * epochs`, i.e. full epochs including the final partial batch."""
    return max(1, int(math.ceil(math.ceil(max(epoch_tokens, 1) / max(batch_size, 1)) * max(epochs, 0.0))))
