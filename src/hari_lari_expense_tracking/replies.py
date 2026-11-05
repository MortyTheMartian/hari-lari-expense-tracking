"""Reading the answer a person types back.

The bot asks its questions in the group, underneath the receipt it is asking
about, so answering means replying to the question in the same thread where the
photos are. That is the whole reason this is typed text rather than buttons: the
answer is usually a number nobody could read off a photo, and a number cannot be
offered as a button.

Amounts are the dangerous part. A reply of "260" could mean 260 rupiah or the
260 thousand the bot was hinting at, and the two differ by a factor of a
thousand, so this refuses to guess rather than silently picking one.
"""

import re
from dataclasses import dataclass
from enum import StrEnum

# Written the way the team writes amounts: "260000", "260.000", "Rp 260.000",
# "260k", "260rb", "2,5jt".
_THOUSANDS = {"k", "rb", "ribu"}
_MILLIONS = {"jt", "juta"}
_AMOUNT = re.compile(r"^([\d.,]+)\s*(k|rb|ribu|jt|juta)?$")

# Below this an amount is ambiguous rather than small: nothing the cafe buys
# costs a few hundred rupiah, so it is far likelier that the thousands were
# left off. Asking again costs a message; being wrong by a thousandfold does
# not get noticed.
SMALLEST_PLAUSIBLE_IDR = 1_000

_YES = {"ok", "oke", "okay", "ya", "yes", "y", "betul", "benar", "file", "correct"}
_NO = {"no", "n", "tidak", "bukan", "nope", "not an expense", "ignore"}
_ALONE = {"alone", "sendiri", "separate", "own", "itself"}
_SKIP = {"skip", "later", "nanti", "dunno", "?"}


class Answer(StrEnum):
    AMOUNT = "amount"
    CONFIRM = "confirm"
    REJECT = "reject"
    ALONE = "alone"
    SKIP = "skip"
    UNCLEAR = "unclear"


@dataclass(frozen=True)
class Reply:
    answer: Answer
    amount_idr: int | None = None
    said: str = ""
    candidates: tuple[int, ...] = ()

    @property
    def is_usable(self) -> bool:
        return self.answer not in (Answer.UNCLEAR, Answer.SKIP)


def parse_reply(text: str) -> Reply:
    """What a person typed, as something the pipeline can act on.

    People answer in sentences, not in form fields. "The Lunas/Restoware
    expense is 260k IDR for a kitchen knife" is a complete answer and was
    being thrown away, so an amount is looked for inside the prose once the
    short forms have been ruled out.
    """
    said = (text or "").strip()
    word = said.lower().rstrip(".!")
    if not word:
        return Reply(Answer.UNCLEAR, said=said)
    if word in _YES:
        return Reply(Answer.CONFIRM, said=said)
    if word in _NO:
        return Reply(Answer.REJECT, said=said)
    if word in _ALONE:
        return Reply(Answer.ALONE, said=said)
    if word in _SKIP:
        return Reply(Answer.SKIP, said=said)

    amount = parse_amount(said)
    if amount is not None:
        return Reply(Answer.AMOUNT, amount_idr=amount, said=said)

    found = find_amounts(said)
    if len(found) == 1:
        return Reply(Answer.AMOUNT, amount_idr=found[0], said=said)
    if len(found) > 1:
        # Two figures in one sentence, with nothing to say which is the total.
        return Reply(Answer.UNCLEAR, said=said, candidates=found)
    return Reply(Answer.UNCLEAR, said=said)


def parse_amount(text: str) -> int | None:
    """An IDR total, or None when it is missing, malformed or ambiguous."""
    # "Rp" runs straight into the digits as often as not, so this cannot rely
    # on a word boundary to find it.
    cleaned = re.sub(r"(?i)^\s*(rp|idr)\.?\s*", "", text)
    cleaned = re.sub(r"(?i)\s*(rp|idr)\.?\s*$", "", cleaned)
    cleaned = cleaned.replace(" ", "")
    match = _AMOUNT.match(cleaned)
    if not match:
        return None
    digits, suffix = match.group(1), (match.group(2) or "").lower()

    multiplier = 1
    if suffix in _THOUSANDS:
        multiplier = 1_000
    elif suffix in _MILLIONS:
        multiplier = 1_000_000

    value = _as_number(digits, decimal_allowed=multiplier > 1)
    if value is None:
        return None
    total = round(value * multiplier)

    # "260" on its own, after the bot has just said "about 258 k". Likelier to
    # be 260 thousand than 260 rupiah, but likelier is not good enough here.
    if total < SMALLEST_PLAUSIBLE_IDR:
        return None
    return total


# A figure somewhere inside a sentence, with the units people write after it.
_MONEY_IN_PROSE = re.compile(
    r"(?<![\d.,:])(\d[\d.,]*)\s*(k|rb|ribu|jt|juta)?(?![\d.,:])", re.IGNORECASE
)

# Below this a bare figure needs a unit or a separator before it counts as
# money, which is what keeps a year out of "the 2026 invoice" and the hour out
# of a timestamp from being read as a total.
BARE_FIGURE_FLOOR = 10_000


def find_amounts(text: str) -> tuple[int, ...]:
    """Every figure in a sentence that is plainly an amount of money.

    Returned in the order written and without duplicates, so a caller can tell
    the difference between one answer and a sentence mentioning two figures.
    """
    found: list[int] = []
    for digits, suffix in _MONEY_IN_PROSE.findall(text):
        has_unit = bool(suffix)
        has_separator = any(character in digits for character in ".,")
        value = parse_amount(f"{digits}{suffix}")
        if value is None:
            continue
        if not (has_unit or has_separator or value >= BARE_FIGURE_FLOOR):
            continue
        if value not in found:
            found.append(value)
    return tuple(found)


def _as_number(digits: str, *, decimal_allowed: bool) -> float | None:
    """Separators are thousands marks, unless a multiplier makes them decimal.

    Indonesian writes 260.000 for two hundred and sixty thousand, so a dot is
    normally a thousands mark. It only means a decimal point alongside a
    multiplier, as in "2,5jt" for two and a half million.
    """
    if not any(character.isdigit() for character in digits):
        return None
    if decimal_allowed:
        normalised = digits.replace(".", ",")
        whole, _, fraction = normalised.partition(",")
        if fraction and "," not in fraction and len(fraction) <= 2:
            try:
                return float(f"{whole}.{fraction}")
            except ValueError:
                return None
    try:
        return float(re.sub(r"[.,]", "", digits))
    except ValueError:
        return None


def what_went_wrong(reply: Reply) -> str:
    """Said back to the group when an answer cannot be used."""
    if reply.answer is Answer.SKIP:
        return "Left as it is. Reply to this message again when you want it filed."
    if reply.candidates:
        written = " or ".join(f"{value:,} IDR" for value in reply.candidates)
        return f"I can see more than one figure there. Is the total {written}?"
    if any(character.isdigit() for character in reply.said):
        return (
            f"I could not read an amount in \u201c{reply.said}\u201d. "
            "Please write the thousands out, like 260000 or 260k."
        )
    return (
        "I did not understand that. Reply with the total in IDR, "
        "'ok' to accept what I read, or 'no' if it is not an expense."
    )
