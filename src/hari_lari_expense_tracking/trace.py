"""A record of why the pipeline did what it did with one message.

The message log says what happened (a row, a question, nothing). It cannot say
which of the dozen gates in between decided it, and that is the first thing
anyone asks when a receipt was handled strangely. So each message gets a trace
while it is handled: the route it took, every check it passed or failed, and
what came of it. It is written into the `trace` column of the log, beside the
outcome it explains, and a one-line summary goes to the server log.

The trace is collected in a context variable rather than passed around, so the
many small decisions deep in matching and answering can note themselves with a
single call and no new parameter. Outside a trace, `note` does nothing, which
keeps the functions that use it callable from tests and tools on their own.

`brief` holds what the sender claimed (see `brief.py`), or null for a message
with no words. `reconcile` holds how those claims compared with the photo (see
`reconcile.py`), or null when no photo was read. `plan` holds the plan behind
the record it is written with (see `plan.py`): what filing did, or what a
question proposed. It is null on a record no plan was made for, and on rows
written before plans existed, so the shape of a trace never changes under
whoever is reading old rows.
"""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

TRACE_VERSION = 1

# A cell in Google Sheets holds 50,000 characters, and a failed append would
# lose the whole log record, which is worse than losing part of the trace.
MAX_TRACE_CHARS = 30_000
MAX_DETAIL_CHARS = 300
MAX_STEPS = 80


def _tidy(value: Any) -> Any:
    """Something that survives `json.dumps`, and is short enough to read."""
    if value is None or isinstance(value, bool | int | float):
        return value
    if isinstance(value, str):
        return value if len(value) <= MAX_DETAIL_CHARS else value[: MAX_DETAIL_CHARS - 1] + "…"
    if isinstance(value, dict):
        return {str(key): _tidy(item) for key, item in value.items()}
    if isinstance(value, list | tuple | set | frozenset):
        return [_tidy(item) for item in list(value)[:20]]
    # Enums, dates and the rest read well as their text.
    return _tidy(getattr(value, "value", None) or str(value))


@dataclass
class DecisionTrace:
    chat_id: int | None = None
    message_id: int | None = None
    route: str = ""
    steps: list[dict[str, Any]] = field(default_factory=list)
    brief: dict[str, Any] | None = None
    reconcile: dict[str, Any] | None = None
    plan: dict[str, Any] | None = None

    def step(self, name: str, result: str, **details: Any) -> None:
        entry: dict[str, Any] = {"step": name, "result": _tidy(result)}
        if details:
            entry["detail"] = _tidy(details)
        self.steps.append(entry)

    def snapshot(self, action: str, detail: str) -> dict[str, Any]:
        """The trace as it stands, with the outcome it is being recorded against."""
        steps = list(self.steps)
        if len(steps) > MAX_STEPS:
            # The start says how the message got in and the end says how it
            # finished; the middle is what can be spared.
            keep = MAX_STEPS // 2
            dropped = len(steps) - 2 * keep
            steps = [
                *steps[:keep],
                {"step": "trace", "result": f"{dropped} steps left out"},
                *steps[-keep:],
            ]
        payload: dict[str, Any] = {
            "v": TRACE_VERSION,
            "message_id": self.message_id,
            "route": self.route,
            "brief": self.brief,
            "steps": steps,
            "reconcile": self.reconcile,
            "plan": self.plan,
            "outcome": {"action": action, "detail": _tidy(detail)},
        }
        while len(json.dumps(payload, ensure_ascii=False)) > MAX_TRACE_CHARS and len(steps) > 4:
            del steps[len(steps) // 2]
        return payload

    def summary(self) -> str:
        """One line for the server log: the route, then each step's result."""
        parts = [f"route={self.route or '?'}"]
        parts += [f"{entry['step']}={entry['result']}" for entry in self.steps]
        return f"message {self.message_id}: " + "; ".join(parts)


_current: ContextVar[DecisionTrace | None] = ContextVar("decision_trace", default=None)


def current() -> DecisionTrace | None:
    return _current.get()


@contextmanager
def tracing(chat_id: int | None, message_id: int | None) -> Iterator[DecisionTrace]:
    """Everything noted inside the block belongs to this message."""
    trace = DecisionTrace(chat_id=chat_id, message_id=message_id)
    token = _current.set(trace)
    try:
        yield trace
    finally:
        _current.reset(token)


def note(name: str, result: str, **details: Any) -> None:
    """Record one check and how it came out. A no-op outside a trace."""
    trace = _current.get()
    if trace is not None:
        trace.step(name, result, **details)


def route(name: str) -> None:
    """How the message got in: photo, command, answer, loose text."""
    trace = _current.get()
    if trace is not None:
        trace.route = name


def brief(reading: dict[str, Any]) -> None:
    """What the sender claimed, as the understander read it."""
    trace = _current.get()
    if trace is not None:
        trace.brief = _tidy(reading)


def reconciled(result: dict[str, Any]) -> None:
    """How the claims and the photo compared, and what was taken from each."""
    trace = _current.get()
    if trace is not None:
        trace.reconcile = _tidy(result)


def planned(plan: dict[str, Any] | None) -> None:
    """The plan behind the record about to be written, or None when there is none."""
    trace = _current.get()
    if trace is not None:
        trace.plan = _tidy(plan) if plan is not None else None
