"""Minimal 5-field cron parser (minute hour day-of-month month day-of-week), local time.

Supports ``*``, ``*/n``, ``a-b``, ``a-b/n``, ``a,b,c`` and the macros ``@hourly @daily @midnight @weekly
@monthly @yearly @annually``. Day-of-week 0-7 (0 and 7 = Sunday). When both day-of-month and day-of-week are
restricted, a day matches if EITHER matches (Vixie cron semantics).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

MACROS = {
    "@yearly": "0 0 1 1 *", "@annually": "0 0 1 1 *", "@monthly": "0 0 1 * *", "@weekly": "0 0 * * 0",
    "@daily": "0 0 * * *", "@midnight": "0 0 * * *", "@hourly": "0 * * * *",
}
_BOUNDS = [(0, 59), (0, 23), (1, 31), (1, 12), (0, 7)]
_NAMES = ["minute", "hour", "day-of-month", "month", "day-of-week"]
MAX_YEARS = 5


class CronError(ValueError):
    pass


def _parse_field(text: str, lo: int, hi: int, name: str) -> tuple[frozenset[int], bool]:
    values: set[int] = set()
    restricted = text.strip() not in ("*", "?")
    for part in text.split(","):
        part = part.strip()
        if not part:
            raise CronError(f"empty value in {name} field")
        step = 1
        if "/" in part:
            base, step_s = part.split("/", 1)
            if not step_s.isdigit() or int(step_s) < 1:
                raise CronError(f"invalid step {step_s!r} in {name} field")
            step = int(step_s)
        else:
            base = part
        if base in ("*", "?"):
            start, end = lo, hi
        elif "-" in base:
            a, b = base.split("-", 1)
            if not (a.isdigit() and b.isdigit()):
                raise CronError(f"invalid range {base!r} in {name} field")
            start, end = int(a), int(b)
        elif base.isdigit():
            start = int(base)
            end = hi if "/" in part else start
        else:
            raise CronError(f"invalid value {base!r} in {name} field")
        if start < lo or end > hi or start > end:
            raise CronError(f"{name} value out of range {lo}-{hi}: {part!r}")
        values.update(range(start, end + 1, step))
    return frozenset(values), restricted


@dataclass(frozen=True)
class CronExpression:
    expression: str
    minutes: frozenset[int]
    hours: frozenset[int]
    days: frozenset[int]
    months: frozenset[int]
    weekdays: frozenset[int]  # 0 = Sunday ... 6 = Saturday
    dom_restricted: bool
    dow_restricted: bool

    @classmethod
    def parse(cls, expression: str) -> "CronExpression":
        if not isinstance(expression, str) or not expression.strip():
            raise CronError("cron expression is empty")
        expr = MACROS.get(expression.strip().lower(), expression.strip())
        fields = expr.split()
        if len(fields) != 5:
            raise CronError("cron expression must have 5 fields: minute hour day-of-month month day-of-week")
        parsed = [_parse_field(f, lo, hi, n) for f, (lo, hi), n in zip(fields, _BOUNDS, _NAMES)]
        weekdays = frozenset(0 if d == 7 else d for d in parsed[4][0])
        return cls(expression=expression.strip(), minutes=parsed[0][0], hours=parsed[1][0], days=parsed[2][0],
                   months=parsed[3][0], weekdays=weekdays, dom_restricted=parsed[2][1],
                   dow_restricted=parsed[4][1])

    def _day_matches(self, dt: datetime) -> bool:
        if dt.month not in self.months:
            return False
        dom_ok = dt.day in self.days
        dow_ok = ((dt.weekday() + 1) % 7) in self.weekdays  # python Monday=0 -> cron Sunday=0
        if self.dom_restricted and self.dow_restricted:
            return dom_ok or dow_ok
        if self.dom_restricted:
            return dom_ok
        if self.dow_restricted:
            return dow_ok
        return True

    def matches(self, dt: datetime) -> bool:
        return self._day_matches(dt) and dt.hour in self.hours and dt.minute in self.minutes

    def next_fire(self, after: datetime) -> datetime:
        """First matching minute strictly after ``after`` (naive local datetimes or tz-aware alike)."""
        dt = after.replace(second=0, microsecond=0) + timedelta(minutes=1)
        limit = after + timedelta(days=366 * MAX_YEARS)
        while dt <= limit:
            if not self._day_matches(dt):
                dt = (dt + timedelta(days=1)).replace(hour=0, minute=0)
                continue
            if dt.hour not in self.hours:
                dt = (dt + timedelta(hours=1)).replace(minute=0)
                continue
            if dt.minute not in self.minutes:
                dt += timedelta(minutes=1)
                continue
            return dt
        raise CronError(f"cron expression {self.expression!r} never fires within {MAX_YEARS} years")


def next_fire(expression: str, after: datetime) -> datetime:
    return CronExpression.parse(expression).next_fire(after)
