"""Replay a corpus case and diff it against the frozen staging sheet and log.

    uv run python scripts/corpus_diff.py                 # bf-everything, recorded
    uv run python scripts/corpus_diff.py --live-briefs   # the real understander reads the words
    uv run python scripts/corpus_diff.py gl-small --json out.json

`expense-bot replay` checks the fields a case lists. This compares every column
of every row, comments included, and every message's final action and whether
the bot asked about it, so a difference the case does not name still shows.
Rows are paired by the messages that are their evidence (the Bill Photo and
Transfer Photo links), then by amount. The frozen snapshots are the ones
`build_corpus.py` reads.
"""

import argparse
import asyncio
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from hari_lari_expense_tracking import replay  # noqa: E402
from hari_lari_expense_tracking.config import get_settings  # noqa: E402
from hari_lari_expense_tracking.schema import Action, ExpenseRecord  # noqa: E402
from hari_lari_expense_tracking.sheets import EXPENSE_FIELD_BY_HEADER  # noqa: E402

BACKUPS = ROOT / "data" / "backups"
FIELDS = [field for field in EXPENSE_FIELD_BY_HEADER.values() if field != "expense_id"]


def _table(path: Path) -> list[dict[str, str]]:
    header, *body = json.loads(path.read_text(encoding="utf-8"))
    return [dict(zip(header, row, strict=False)) for row in body]


def _mid(url: str | None) -> int | None:
    return int(url.rsplit("/", 1)[-1]) if url else None


def _frozen_row(row: dict[str, str]) -> dict[str, str]:
    return {field: row.get(header, "") for header, field in EXPENSE_FIELD_BY_HEADER.items()}


def _replay_row(row: ExpenseRecord) -> dict[str, str]:
    def text(value) -> str:
        if value is None:
            return ""
        if isinstance(value, bool):
            return "TRUE" if value else "FALSE"
        return str(getattr(value, "value", value))

    return {field: text(getattr(row, field)) for field in EXPENSE_FIELD_BY_HEADER.values()}


def _same(field: str, a: str, b: str) -> bool:
    if field in ("bill_sent", "transfer_sent"):
        return a.upper() == b.upper()
    if field == "amount_k_idr":
        return float(a or 0) == float(b or 0)
    return a.strip() == b.strip()


def _evidence(row: dict[str, str]) -> tuple[int | None, int | None]:
    return _mid(row["bill_photo_url"]), _mid(row["transfer_photo_url"])


def _pair(frozen: list[dict], replayed: list[dict]) -> tuple[list, list, list]:
    """(frozen, replayed) pairs, then frozen rows left over, then replayed rows left over."""
    pairs, spare = [], list(replayed)

    def take(test) -> None:
        paired = {id(a) for a, _ in pairs}
        for row in [r for r in frozen if id(r) not in paired]:
            for other in spare:
                if test(row, other):
                    pairs.append((row, other))
                    spare.remove(other)
                    break

    def amount(a, b) -> bool:
        return _same("amount_k_idr", a["amount_k_idr"], b["amount_k_idr"])

    def shared(a, b) -> bool:
        return bool(set(_evidence(a)) & set(_evidence(b)) - {None})

    take(lambda a, b: _evidence(a) == _evidence(b) and amount(a, b))
    take(lambda a, b: _evidence(a) == _evidence(b))
    take(lambda a, b: shared(a, b) and amount(a, b))
    take(shared)
    paired = {id(a) for a, _ in pairs}
    return pairs, [r for r in frozen if id(r) not in paired], spare


def _frozen_actions(log: list[dict[str, str]], mids: set[int]) -> dict[int, list[str]]:
    actions: dict[int, list[str]] = defaultdict(list)
    for record in log:
        if record["message_id"].isdigit() and int(record["message_id"]) in mids:
            actions[int(record["message_id"])].append(record["action"])
    return actions


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("case", nargs="?", default="bf-everything")
    parser.add_argument("--live-briefs", action="store_true")
    parser.add_argument("--expenses", type=Path, default=None)
    parser.add_argument("--log", type=Path, default=None)
    parser.add_argument("--json", type=Path, default=None, help="also write the diff here")
    parser.add_argument("--report", type=Path, default=None, help="write the replay's report here")
    args = parser.parse_args()

    expenses_path = args.expenses or max(BACKUPS.glob("staging_frozen_*_expenses.json"))
    log_path = args.log or max(BACKUPS.glob("staging_frozen_*_message_log.json"))
    case = replay.load_case(replay.find_cases([args.case], ROOT / "corpus")[0])
    mids = {message.message_id for message in case.messages}

    result = await replay.run_case(
        case,
        live_settings=get_settings() if args.live_briefs else None,
        live_briefs=args.live_briefs,
    )

    frozen = [
        _frozen_row(row)
        for row in _table(expenses_path)
        if row["Expense ID"].startswith("exp_")
        and any(_mid(row[h]) in mids for h in ("Bill Photo", "Transfer Photo"))
    ]
    replayed = [_replay_row(row) for row in result.rows]
    pairs, only_frozen, only_replayed = _pair(frozen, replayed)

    out: dict = {"case": case.name, "live_briefs": args.live_briefs, "cost_usd": result.cost_usd}
    out["rows"] = {"frozen": len(frozen), "replayed": len(replayed), "paired": len(pairs)}
    out["row_diffs"] = []
    for a, b in pairs:
        diffs = {f: [a[f], b[f]] for f in FIELDS if not _same(f, a[f], b[f])}
        if diffs:
            out["row_diffs"].append(
                {"frozen_id": a["expense_id"], "evidence": _evidence(a), **diffs}
            )
    out["only_frozen"] = only_frozen
    out["only_replayed"] = only_replayed

    before = _frozen_actions(_table(log_path), mids)
    after: dict[int, list[str]] = defaultdict(list)
    for record in result.records:
        if record.message_id in mids and record.action is not Action.BOT_SAID:
            after[record.message_id].append(str(record.action.value))
    asked_after = {ask.receipt for ask in result.asked}
    out["message_diffs"] = []
    for mid in sorted(mids):
        was, now = before.get(mid, []), after.get(mid, [])
        was_asked, now_asked = "asked human" in was, mid in asked_after
        if (was[-1:] != now[-1:]) or was_asked != now_asked:
            out["message_diffs"].append(
                {"message_id": mid, "frozen": was, "replay": now, "asked": [was_asked, now_asked]}
            )
    out["questions"] = {
        "frozen": sum(a.count("asked human") for a in before.values()),
        "replay": len(result.asked),
    }
    out["warnings"] = result.warnings
    out["owner_notices"] = [sent.text for sent in result.owner_notices]

    print(f"{case.name}  ({'live briefs' if args.live_briefs else 'recorded'})")
    print(f"rows: {out['rows']}, questions: {out['questions']}, cost ${result.cost_usd:.4f}")
    for diff in out["row_diffs"]:
        print(f"\n  {diff['frozen_id']}  evidence={diff['evidence']}")
        for field in FIELDS:
            if field in diff:
                a, b = diff[field]
                print(f"    {field}:\n      frozen: {a!r}\n      replay: {b!r}")
    for label, leftover in (("ONLY FROZEN", only_frozen), ("ONLY REPLAY", only_replayed)):
        for row in leftover:
            print(
                f"\n  {label}  {row['expense_id']} {row['amount_k_idr']}k {row['vendor']} "
                f"{_evidence(row)}"
            )
    print("\nmessages whose handling differs:")
    for diff in out["message_diffs"]:
        print(
            f"  #{diff['message_id']}: frozen {diff['frozen']} -> replay {diff['replay']}  "
            f"asked {diff['asked']}"
        )
    for notice in out["owner_notices"]:
        print(f"  owner notice: {notice[:160]}")
    if args.report:
        args.report.write_text(replay.report(result, replay.check(result)), encoding="utf-8")
    if args.json:
        args.json.write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
