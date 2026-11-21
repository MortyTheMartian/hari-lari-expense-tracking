"""Turn the frozen staging backfill into replayable regression cases.

    uv run python scripts/build_corpus.py

Reads the snapshots in data/backups and writes `corpus/*.json`, in the format
described at the top of `src/hari_lari_expense_tracking/replay.py`. The corpus
holds real receipts and captions, so `.gitignore` keeps it (and the snapshots)
out of the repository; this script is how anyone with the snapshots rebuilds it.

How a case is made:

- The messages are the ones in the log, in the order they reached the group,
  with the photo's `file_id`, the caption as typed and Telegram's own date.
- Each photo carries every reading the model gave it: the first when it
  arrived, and a later one for each time an answer sent it back to be read
  again. Those are the log records that cost tokens, in order.
- The log does not keep what the interpreter made of a typed answer, only what
  it cost, so those are written out below in `UNDERSTOOD`, each read by hand
  from the sentence and from what the bot did next, and recorded as the Brief
  the understander would give. Only the captions a case turns on get a Brief,
  read the same way and written out in `CAPTIONED`; the rest claim nothing, so
  the reading's own doubts decide as they did when the backfill ran.
  `expense-bot replay --live-briefs` is how the real readings of the words are
  tried against these cases.
- The expected rows are the rows in the staging sheet that point at one of the
  case's messages. The backfill was reviewed (t17) and frozen (t18) before
  promotion, so those rows are the accepted answer.
- Messages are grouped into the smallest sets that share a row or an answer, so
  a case is one conversation. Single messages with nothing linking them are
  gathered into one case, as are the pairs.
- A message the bot handled with a bug since fixed ("could not re-read" after a
  restart) is left out: replaying it would give it the behaviour it should have
  had, and the row would not be the one in the sheet.

`335-337` is written by hand below, because the sheet holds the wrong rows for
it: the expected rows are what the sender said they should be.
"""

import argparse
import json
import re
import sys
from collections import Counter, OrderedDict, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BACKUPS = ROOT / "data" / "backups"
CHAT_ID = -1007654321098

# What the interpreter made of each typed answer that needed it. (intent,
# amount in whole rupiah or None, shares for a split). The message the answer is
# about comes from the log, so it is not repeated here.
UNDERSTOOD: dict[int, tuple[str, int | None, list[dict] | None]] = {
    81: ("agrees", None, None),
    90: (
        "splits_the_expense",
        None,
        [
            {"amount_idr": 3_500_000, "what": "kitchen worker"},
            {"amount_idr": 3_500_000, "what": "construction worker"},
        ],
    ),
    105: ("agrees", None, None),
    151: ("its_own_expense", None, None),
    164: ("corrects_the_reading", 297_000, None),
    175: ("corrects_the_reading", 268_000, None),
    199: ("agrees", None, None),
    221: ("agrees", None, None),
    236: ("corrects_the_reading", 123_000, None),
    243: ("corrects_the_reading", 417_000, None),
    261: ("agrees", None, None),
    276: ("agrees", None, None),
    298: ("agrees", None, None),
    310: ("its_own_expense", None, None),
    315: ("agrees", None, None),
    319: ("agrees", None, None),
    # 335/337, which are not in the frozen log.
    339: ("corrects_the_reading", None, None),
    343: ("agrees", None, None),
}

# What the understander makes of a caption, for the captions a case turns on.
# Read by hand from the words, as `UNDERSTOOD` is for answers. Every other
# caption is replayed claiming nothing, which leaves the reading's own doubts
# to decide, as they did when the backfill ran.
WAGES = [
    ("kitchen worker", 3_500_000),
    ("construction worker", 3_500_000),
]
CAPTIONED: dict[int, dict] = {
    # One 7,000,000 transfer, divided by its caption between two kinds of wages.
    84: {"items": [(amount, what, "bill", 1) for what, amount in WAGES]},
    91: {"items": [(amount, what, "bill", 1) for what, amount in WAGES]},
    335: {
        "declared_count": 4,
        "stated_date": "2026-11-15",
        "items": [
            (286_000, "building materials", "bill", 1),
            (30_000, "building materials", "bill", 1),
            (56_000, "building materials", "bill", 1),
            (59_200, "laundry", "bill", 1),
        ],
    },
    337: {
        "relation": "reimburses_these",
        "items": [
            (59_200, "laundry", "bill", 1),
            (372_000, "building materials", "bill", 3),
        ],
    },
}


def caption_brief(mid: int) -> dict | None:
    said = CAPTIONED.get(mid)
    if said is None:
        return None
    return {
        "speech_act": "new_documents",
        "refers_to": {"message_id": None, "expense_id": None, "description": None},
        "declared_count": said.get("declared_count"),
        "items": [
            {
                "amount_idr": amount,
                "the_rest": False,
                "count": count,
                "vendor_hint": None,
                "category_hint": what,
                "role": role,
            }
            for amount, what, role, count in said["items"]
        ],
        "stated_date": said.get("stated_date"),
        "relation": said.get("relation", "unstated"),
        "directives": [],
        "intent": None,
        "confidence": 0.95,
        "note": "",
    }


# Cases whose replay differs from the frozen sheet, and why. Each is reviewed in
# uF1-corpus-diff, which decides whether the sheet or the current code is right;
# until then they are announced as failing so that they neither hide nor cause
# a new failure.
KNOWN_FAILING: dict[str, str] = {
    "bf-138-143": (
        "uF1-corpus-diff: six bills of 1086k were settled by one transfer of the same total; "
        "the current matching asks first ('nothing but the amounts links this transfer')"
    ),
    "bf-everything": (
        "uF1-corpus-diff: replayed in one run, differences from the frozen sheet are not "
        "yet reviewed (bf-138-143 above among them)"
    ),
}

# One transfer of 7,000,000 for two kinds of wages, held on the classifier's
# `covers_several` flag when the backfill ran and divided on the answer. Its
# caption already gave the division, so reconcile now divides it on arrival and
# the answer finds nothing waiting. Replayed as a case of its own, because its
# path differs from the frozen log's while its rows are the same.
WAGE_SPLIT = {84, 90, 91}

# Messages the bot handled with a bug that has since been fixed.
ARTIFACTS = re.compile(r"could not re-read")


def table(rows: list[list[str]]) -> list[dict[str, str]]:
    header, *body = rows
    return [dict(zip(header, row, strict=False)) for row in body]


def answer_item(amount: int | None, what: str | None = None) -> dict:
    return {
        "amount_idr": amount,
        "the_rest": amount is None,
        "count": 1,
        "vendor_hint": None,
        "category_hint": what,
        "role": "unknown" if what is None else "bill",
    }


def answer_brief(
    intent: str,
    about: int | None,
    items: list[dict],
    confidence: float,
    note: str,
    relation: str = "unstated",
) -> dict:
    return {
        "speech_act": "answer",
        "refers_to": {"message_id": about, "expense_id": None, "description": None},
        "declared_count": None,
        "items": items,
        "stated_date": None,
        "relation": relation,
        "directives": [],
        "intent": intent,
        "confidence": confidence,
        "note": note,
    }


def load(path: Path) -> list[dict[str, str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return table(data["MessageLog"] if isinstance(data, dict) else data)


def load_expenses(path: Path) -> list[dict[str, str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return table(data["ExpensesByLineItem"] if isinstance(data, dict) else data)


def tokens(record: dict[str, str]) -> int:
    return int(float(record.get("input_tokens") or 0))


def message_id(record: dict[str, str]) -> int:
    return int(record["message_id"])


class Conversation:
    """The log for a range of messages, ready to be cut into cases."""

    def __init__(
        self,
        log: list[dict[str, str]],
        lo: int,
        hi: int,
        expenses: list[dict[str, str]] | None = None,
    ) -> None:
        self.records: dict[int, list[dict[str, str]]] = OrderedDict()
        for record in log:
            if lo <= message_id(record) <= hi:
                self.records.setdefault(message_id(record), []).append(record)
        for mid in [
            mid
            for mid, records in self.records.items()
            if any(ARTIFACTS.search(record["detail"]) for record in records)
        ]:
            del self.records[mid]
        if expenses is not None:
            self._drop_superseded(expenses)
        # Only the message as it arrived names its sender: a record rewritten
        # for an answer has none. There is one person in the group.
        senders = Counter(
            record["sender"]
            for records in self.records.values()
            for record in records
            if record["sender"]
        )
        self.sender = (senders.most_common(1) or [("@tester", 0)])[0][0].lstrip("@")

    def _drop_superseded(self, expenses: list[dict[str, str]]) -> None:
        """Leave out what the sheet no longer shows.

        The backfill was run more than once, and a receipt that went wrong was
        fixed by deleting its row and sending it again as a new message. The
        first message is still in the log, but nothing in the sheet answers to
        it, so a case that replayed it would expect a row that was removed on
        purpose. A photo stays if a row points at it, or if the bot rightly
        filed nothing for it; an answer stays if the photo it answered does.
        """
        pointed_at = {
            int(url.rsplit("/", 1)[-1])
            for row in expenses
            if row["Expense ID"].startswith("exp_")
            for url in (row["Bill Photo"], row["Transfer Photo"])
            if url
        }
        filed_nothing = ("ignored", "duplicate expense")
        for mid in list(self.records):
            records = self.records[mid]
            if records[0]["has_photo"] == "TRUE" and not (
                mid in pointed_at or records[-1]["action"] in filed_nothing
            ):
                del self.records[mid]
        for mid in list(self.records):
            about = self.answered(mid)
            if about is not None and about not in self.records:
                del self.records[mid]

    def answered(self, mid: int) -> int | None:
        for record in self.records[mid]:
            found = re.search(
                r"(?:answers|about) (?:the question about )?message (\d+)", record["detail"]
            )
            if found and record["action"] in ("answered", "ignored"):
                return int(found.group(1))
        return None

    def message(self, mid: int) -> dict:
        records = self.records[mid]
        first = records[0]
        has_photo = first["has_photo"] == "TRUE"
        date = int(float(first.get("message_date") or 0)) or int(
            datetime.fromisoformat(first["received_at"]).timestamp()
        )
        entry: dict = {"message_id": mid, "date": date, "sender": self.sender}
        if has_photo:
            entry["caption"] = first["body"]
            readings = [
                json.loads(record["classification"])
                for record in records
                if record["classification"] and tokens(record) > 0
            ]
            entry["photo"] = {
                "file_id": next((r["file_id"] for r in records if r["file_id"]), None)
                or f"case-{mid}",
                "readings": readings,
            }
            brief = caption_brief(mid)
            if brief is not None:
                entry["brief"] = brief
        else:
            entry["text"] = first["body"]
            about = self.answered(mid)
            if about is not None and about in self.records:
                entry["reply_to_question_about"] = about
            brief = self.brief(mid, about)
            if brief is not None:
                entry["brief"] = brief
        return entry

    def brief(self, mid: int, about: int | None) -> dict | None:
        """The Brief the model would have given, built from what the interpreter gave."""
        records = self.records[mid]
        if not any(tokens(record) > 0 for record in records):
            return None
        if mid in UNDERSTOOD:
            intent, amount, parts = UNDERSTOOD[mid]
            items = [answer_item(amount)] if amount is not None else []
            items += [answer_item(part["amount_idr"], part["what"]) for part in parts or []]
            return answer_brief(
                intent,
                about,
                items,
                0.95,
                "",
                relation="its_own" if intent == "its_own_expense" else "unstated",
            )
        # Read, and not usable: the bot said what was missing and nothing changed.
        note = next(
            (
                record["detail"].split(": ", 1)[-1]
                for record in records
                if record["action"] == "ignored" and "could not use" in record["detail"]
            ),
            "",
        )
        return answer_brief("unclear", None, [], 0.3, note)

    def questions(self, mids: set[int]) -> int:
        return len(
            {
                record["question_message_id"]
                for mid in mids
                for record in self.records[mid]
                if record["action"] == "asked human" and record["question_message_id"]
            }
        )


def components(conversation: Conversation, expenses: list[dict[str, str]]) -> list[list[int]]:
    parent = {mid: mid for mid in conversation.records}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        if a in parent and b in parent:
            parent[find(a)] = find(b)

    by_expense: dict[str, set[int]] = defaultdict(set)
    for mid, records in conversation.records.items():
        for record in records:
            if record["expense_id"]:
                by_expense[record["expense_id"]].add(mid)
    for row in expenses:
        if not row["Expense ID"].startswith("exp_"):
            continue
        linked = set(by_expense.get(row["Expense ID"], ()))
        for url in (row["Bill Photo"], row["Transfer Photo"]):
            if url:
                linked.add(int(url.rsplit("/", 1)[-1]))
        members = [mid for mid in linked if mid in parent]
        for other in members[1:]:
            union(members[0], other)
    for mid in conversation.records:
        about = conversation.answered(mid)
        if about is not None:
            union(mid, about)

    groups: dict[int, list[int]] = defaultdict(list)
    for mid in conversation.records:
        groups[find(mid)].append(mid)
    return list(groups.values())


def expected_rows(expenses: list[dict[str, str]], mids: set[int]) -> list[dict]:
    wanted = []
    for row in expenses:
        if not row["Expense ID"].startswith("exp_"):
            continue
        urls = [row["Bill Photo"], row["Transfer Photo"]]
        if not any(url and int(url.rsplit("/", 1)[-1]) in mids for url in urls):
            continue
        expect: dict = {
            "amount_k_idr": int(float(row["Expense Amount (in k IDR)"])),
            "vendor": row["Recipient"],
            "category_1": row["Expense Category1"],
            "category_2": row["Expense Category2"],
            "expense_date": row["Expense Date"],
            "bill_sent": row["Bill/Screenshot was sent"].upper() == "TRUE",
            "transfer_sent": row["Transfer Receipt was sent"].upper() == "TRUE",
        }
        if row["Reimbursed to"]:
            expect["reimbursed_to"] = row["Reimbursed to"]
        wanted.append(expect)
    return wanted


def case_for(
    conversation: Conversation,
    expenses: list[dict[str, str]],
    mids: list[int],
    name: str,
    description: str,
) -> dict:
    ordered = [mid for mid in conversation.records if mid in set(mids)]
    return {
        "name": name,
        "description": description,
        "messages": [conversation.message(mid) for mid in ordered],
        "expect": {"rows": expected_rows(expenses, set(ordered))},
    }


def write(out: Path, case: dict) -> None:
    if case["name"] in KNOWN_FAILING:
        case["known_failing"] = KNOWN_FAILING[case["name"]]
    (out / f"{case['name']}.json").write_text(
        json.dumps(case, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )


def build_frozen(
    out: Path, log: Path, expenses: Path, lo: int, hi: int, prefix: str, label: str
) -> list[str]:
    rows = load_expenses(expenses)
    conversation = Conversation(load(log), lo, hi, rows)
    written = []
    small: list[int] = []
    for group in sorted(components(conversation, rows), key=min):
        if len(group) <= 2:
            small += group
            continue
        name = f"{prefix}-{min(group)}-{max(group)}"
        write(
            out,
            case_for(
                conversation,
                rows,
                group,
                name,
                f"{label}, messages {min(group)} to {max(group)} ({len(group)} messages)",
            ),
        )
        written.append(name)
    held = sorted(set(small) & WAGE_SPLIT)
    if held:
        small = [mid for mid in small if mid not in WAGE_SPLIT]
        name = f"{prefix}-wage-split"
        case = case_for(
            conversation,
            rows,
            held,
            name,
            f"{label}: the 7,000,000 wage transfer, divided as its caption says, "
            f"messages {min(held)} to {max(held)}",
        )
        case["expect"]["questions"] = 0
        write(out, case)
        written.append(name)
    if small:
        name = f"{prefix}-small"
        description = (
            f"{label}: {len(small)} messages that stand alone or in pairs, "
            f"{min(small)} to {max(small)}"
        )
        case = case_for(conversation, rows, small, name, description)
        if f"{name}-loops" in KNOWN_FAILING:
            # The same conversation twice. The rows are checked in one case and
            # the repeated question in the other, so that a loop announced as
            # failing cannot hide a wrong row, and a wrong row cannot hide the loop.
            case["expect"]["no_repeat_question"] = False
            looping = json.loads(json.dumps(case))
            looping["name"] = f"{name}-loops"
            looping["description"] = description + ", checked only for a question asked twice"
            looping["expect"] = {"rows": None, "rows_exact": False}
            write(out, looping)
            written.append(looping["name"])
        write(out, case)
        written.append(name)
    if len(written) > 1:
        name = f"{prefix}-everything"
        write(
            out,
            case_for(
                conversation,
                rows,
                list(conversation.records),
                name,
                f"{label}, all {len(conversation.records)} messages in one run, in order. "
                "Rows are those the sheet holds.",
            ),
        )
        written.append(name)
    return written


def bill_reading(amount: int, vendor: str, what: str, c1: str, c2: str, note: str | None = None):
    return {
        "document_date": "2026-11-15",
        "category_1": c1,
        "category_2": c2,
        "category_3": None,
        "description": what,
        "recipient": vendor,
        "currency": "IDR",
        "amount": float(amount),
        "payment_method": "Unknown",
        "transfer_txn_id": None,
        "caption_note": note,
    }


def new_readings_for_335_337(case: dict) -> None:
    """What the reading prompt is meant to return now, written out by hand.

    The recorded readings are what the model gave under the old prompt: one
    431,700 document, in doubt. Under the new one the same photo is four
    documents with the caption's figures standing, and the transfer is its
    printed 430,800 with the caption's 431,200 noted and not doubted. Written
    here so the pipeline's side can be tested offline; `expense-bot replay
    --live` is what shows whether the model really does it.
    """
    materials = ("Construction", "Construction Materials")
    laundry = ("Operations", "Utilities & Services")
    documents = [
        bill_reading(286_000, "Toko Bangunan", "building materials", *materials),
        bill_reading(
            30_000,
            "Toko Bangunan",
            "building materials",
            *materials,
            note="the photo reads 50,000; the caption says 30,000",
        ),
        bill_reading(56_000, "Toko Bangunan", "building materials", *materials),
        bill_reading(59_200, "Laundry", "laundry", *laundry),
    ]
    first, *rest = documents
    bills = {
        "kind": "expense",
        "document_type": "bill",
        "confidence": 0.9,
        "note": "Four bills: 286,000, 30,000, 56,000 and 59,200, as the caption says.",
        "documents": [first, *rest],
        "covers_several": False,
        "amount_in_doubt": False,
    }
    transfer_row = case["messages"][1]["photo"]["readings"][0]["expense"] | {
        "caption_note": "the caption's bills add to 431,200; the transfer is 430,800"
    }
    transfer = {
        "kind": "expense",
        "document_type": "transfer_receipt",
        "confidence": 0.9,
        "note": "A transfer of 430,800 to DNID.",
        "documents": [transfer_row],
        "covers_several": False,
        "amount_in_doubt": False,
    }
    case["messages"][0]["photo"]["readings"] = [bills]
    case["messages"][1]["photo"]["readings"] = [transfer]


def build_335_337(out: Path, log: Path) -> list[str]:
    """Four bills photographed together, and the transfer that paid for them.

    The sheet holds the wrong rows for this (one row of 431 k), so the expected
    rows are what the sender said: one row per bill, the captions' figures
    standing over the photo's, the transfer settling all four. 59.2 k rounds up
    to 60 k, and the four come to 432 k against a 430.8 k transfer; the gap is
    the tolerance's to absorb.

    Two cases come out of it. One is the conversation as it went wrong, with the
    readings of the day: it must now end without asking the same thing twice or
    asking more than twice. The other has the readings the new prompt should
    give, and must end as four settled rows and no question at all.
    """
    conversation = Conversation(load(log), 335, 343)
    mids = [335, 337, 339, 343]
    # The sheet's own order for 335's repeats is not a conversation, so only
    # the records that made a first reading or a re-reading are kept, which
    # `message()` already does by cost.
    recorded = case_for(conversation, [], mids, "335-337-as-recorded", "")
    recorded["description"] = (
        "Four bills in one photo (286k, 30k, 56k building materials; 59.2k laundry) and the "
        "430.8k transfer that paid them, with the sender's answers, read as the bot read them "
        "that day: one document in doubt, asked about three times. Whatever it comes to, it "
        "may not repeat a question or ask about a receipt more than twice."
    )
    recorded["expect"] = {"rows": None, "rows_exact": False, "no_repeat_question": True}
    write(out, recorded)

    case = json.loads(json.dumps(recorded))
    case["name"] = "335-337-four-bills"
    case["description"] = (
        "Four bills in one photo (286k, 30k, 56k building materials; 59.2k laundry) and the "
        "430.8k transfer that paid them. Read as the new prompt should read them: four "
        "documents with the caption's figures standing, the photo's 50k for the second bill "
        "noted on its row. The answers that followed are not sent, because nothing is asked."
    )
    new_readings_for_335_337(case)
    case["messages"] = case["messages"][:2]
    case["expect"] = {
        "rows": [
            {
                "amount_k_idr": amount,
                "expense_date": "2026-11-15",
                "bill_sent": True,
                "transfer_sent": True,
                "reimbursed_to": "DNID",
                "category_1": "Construction" if amount != 60 else "Operations",
                "category_2": "Construction Materials" if amount != 60 else "Utilities & Services",
            }
            for amount in (286, 30, 56, 60)
        ],
        "questions": 0,
        "no_repeat_question": True,
    }
    write(out, case)
    return [recorded["name"], case["name"]]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, default=ROOT / "corpus")
    parser.add_argument(
        "--frozen",
        default="staging_frozen_20261115_202125",
        help="stem of the frozen snapshot in data/backups",
    )
    parser.add_argument(
        "--after-freeze",
        type=Path,
        default=None,
        help="a later full snapshot (all tabs in one file), for messages 320 onwards",
    )
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    frozen_log = BACKUPS / f"{args.frozen}_message_log.json"
    frozen_expenses = BACKUPS / f"{args.frozen}_expenses.json"
    for path in (frozen_log, frozen_expenses):
        if not path.exists():
            print(f"missing {path}")
            return 1

    written = build_frozen(
        args.out, frozen_log, frozen_expenses, 0, 319, "bf", "Staging backfill (frozen)"
    )
    later = args.after_freeze or max(BACKUPS.glob("staging-before-u1-cleanup-*.json"), default=None)
    if later is not None:
        written += build_frozen(args.out, later, later, 320, 334, "gl", "Go-live week")
        written += build_335_337(args.out, later)
    for name in written:
        print(name)
    print(f"{len(written)} cases in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
