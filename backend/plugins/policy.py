"""Tool approval policies: auto | ask | disabled."""

from __future__ import annotations

AUTO = "auto"
ASK = "ask"
DISABLED = "disabled"
POLICIES = (AUTO, ASK, DISABLED)

_ALIASES = {
    "auto-allow": AUTO, "auto_allow": AUTO, "allow": AUTO, "always": AUTO,
    "ask-user": ASK, "ask_user": ASK, "prompt": ASK,
    "disable": DISABLED, "deny": DISABLED, "off": DISABLED,
}


def normalize_policy(value: str | None, default: str | None = None) -> str | None:
    if value is None:
        return default
    v = str(value).strip().lower()
    v = _ALIASES.get(v, v)
    if v not in POLICIES:
        raise ValueError(f"invalid policy {value!r}; expected one of {POLICIES}")
    return v
