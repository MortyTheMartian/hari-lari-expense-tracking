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

    @property
    def is_usable(self) -> bool:
        return self.answer not in (Answer.UNCLEAR, Answer.SKIP)


def parse_reply(text: str) -> Reply:
    """What a person typed, as something the pipeline can act on."""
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
    if amount is None:
        return Reply(Answer.UNCLEAR, said=said)
    return Reply(Answer.AMOUNT, amount_idr=amount, said=said)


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
    if parse_amount(reply.said) is None and any(c.isdigit() for c in reply.said):
        return (
            f"I could not read \u201c{reply.said}\u201d as an amount. "
            "Please write the thousands out, like 260000 or 260k."
        )
    return (
        "I did not understand that. Reply with the total in IDR, "
        "'ok' to accept what I read, or 'no' if it is not an expense."
    )
