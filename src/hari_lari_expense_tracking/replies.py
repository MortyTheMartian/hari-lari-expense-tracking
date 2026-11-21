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
from datetime import date, timedelta
from enum import StrEnum

# Written the way the team writes amounts: "260000", "260.000", "Rp 260.000",
# "260k", "260rb", "2,5jt", "3.5j".
_THOUSANDS = {"k", "rb", "ribu"}
_MILLIONS = {"jt", "juta", "j"}
_AMOUNT = re.compile(r"^([\d.,]+)\s*(k|rb|ribu|jt|juta|j)?$")

# Below this an amount is ambiguous rather than small: nothing the cafe buys
# costs a few hundred rupiah, so it is far likelier that the thousands were
# left off. Asking again costs a message; being wrong by a thousandfold does
# not get noticed.
SMALLEST_PLAUSIBLE_IDR = 1_000

_YES = {"ok", "oke", "okay", "ya", "yes", "y", "betul", "benar", "file", "correct"}
# Indonesian sentence particles, which carry no meaning of their own. Stripped
# so that "ok lah" is the plain yes it is, rather than prose worth a reading.
_PARTICLES = re.compile(r"(?i)[\s,]*\b(lah|deh|dong|sih|aja|saja|nih|ya)\b[\s,.!]*$")
_NO = {"no", "n", "tidak", "bukan", "nope", "not an expense", "ignore"}
_ALONE = {"alone", "sendiri", "separate", "own", "itself"}
_SKIP = {"skip", "later", "nanti", "dunno", "?"}


class Answer(StrEnum):
    AMOUNT = "amount"
    DESCRIBED = "described"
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

    @property
    def needs_reading(self) -> bool:
        """Whether this says more than a parser can take from it.

        A sentence names the shop and what was bought as well as the total,
        and those are worth having: the reading that prompted the question is
        usually wrong about all three. So prose goes back to the model with
        the photo, and what is parsed here is only the fallback.
        """
        return self.answer is Answer.DESCRIBED


def parse_reply(text: str) -> Reply:
    """What a person typed, as something the pipeline can act on.

    People answer in sentences, not in form fields. A short answer is settled
    here, for nothing: "ok" and "260k" need no help. Anything longer is marked
    as prose for the model to read against the photo, with whatever can be
    parsed out carried along in case that reading cannot be done.
    """
    said = (text or "").strip()
    word = said.lower().rstrip(".!")
    if not word:
        return Reply(Answer.UNCLEAR, said=said)
    stripped = _PARTICLES.sub("", word)
    word = stripped or word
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
    if not _says_something(said):
        return Reply(Answer.UNCLEAR, said=said, candidates=found)
    # One figure is the fallback total; several, and only the model reading the
    # photo can say which is the one being corrected.
    return Reply(
        Answer.DESCRIBED,
        amount_idr=found[0] if len(found) == 1 else None,
        said=said,
        candidates=found,
    )


# Short enough to be a stray tap or an emoji rather than an answer. Two words
# clears "pak 260" and "bintang 107k" while stopping "ok" sliding in here.
_FEWEST_WORDS_WORTH_READING = 2


def _says_something(text: str) -> bool:
    """Whether there is enough here to be worth a model's time."""
    words = [word for word in re.findall(r"[^\W\d_]+", text, re.UNICODE) if len(word) > 1]
    return len(words) >= _FEWEST_WORDS_WORTH_READING


def parse_amount(text: str) -> int | None:
    """An IDR total, or None when it is missing, malformed or ambiguous."""
    # 28.10.2026 is a day, not twenty-eight million rupiah.
    whole = text.strip()
    if any(span == (0, len(whole)) for span, _ in _dates_written(whole)):
        return None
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
# A unit has to end the word, so the 2 in "2kg" of coffee is not 2,000 rupiah,
# and what follows may be punctuation but not more of a number, so the comma
# in "286k, 30k" ends a figure while the one in "14:30" does not start one.
_MONEY_IN_PROSE = re.compile(
    r"(?<![\d.,:])(\d[\d.,]*)\s*(?:(k|rb|ribu|jt|juta|j)\b)?(?![\d]|[.,:]\d)", re.IGNORECASE
)

# Below this a bare figure needs a unit or a separator before it counts as
# money, which is what keeps a year out of "the 2026 invoice" and the hour out
# of a timestamp from being read as a total.
BARE_FIGURE_FLOOR = 10_000


def find_amounts(text: str) -> tuple[int, ...]:
    """Every figure in a sentence that is plainly an amount of money.

    Returned in the order written and without duplicates, so a caller can tell
    the difference between one answer and a sentence mentioning two figures.
    A date is not money, so whatever `find_date` would take is passed over.
    """
    text = without_dates(text)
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


# A date typed beside a photo. It outranks anything read off the document,
# because it is the one date a person has vouched for, so a misreading here is
# worse than a miss: a miss falls back to the document's own date and then the
# day the photo arrived, while a wrong day files the expense in the wrong week
# and stops it matching the transfer that paid it. So everything ambiguous is
# refused rather than resolved.
_MONTHS = {
    "januari": 1, "january": 1, "jan": 1,
    "februari": 2, "february": 2, "feb": 2,
    "maret": 3, "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "mei": 5, "may": 5,
    "juni": 6, "june": 6, "jun": 6,
    "juli": 7, "july": 7, "jul": 7,
    "agustus": 8, "august": 8, "agu": 8, "agt": 8, "ags": 8, "aug": 8,
    "september": 9, "sept": 9, "sep": 9,
    "oktober": 10, "october": 10, "okt": 10, "oct": 10,
    "november": 11, "nov": 11, "nop": 11,
    "desember": 12, "december": 12, "des": 12, "dec": 12,
}  # fmt: skip

# Day-first, as Indonesian documents are, so 04/11 is November. ISO is the one
# year-first form allowed, because nobody writes a year-first date day-last.
_NUMERIC_DATE = re.compile(
    r"(?<!\d)(?<!\d[./-])"
    r"(?:(?P<iso_y>\d{4})-(?P<iso_m>\d{1,2})-(?P<iso_d>\d{1,2})"
    r"|(?P<d>\d{1,2})(?P<sep>[./-])(?P<m>\d{1,2})(?:(?P=sep)(?P<y>\d{4}|\d{2}))?)"
    r"(?!\d)(?![./-]\d)"
)

# "28 Okt", "28 Oktober 2026", "3rd of November". Only day-first: a month name
# leading is how a nota gives a month and no day, and that is not a date.
_NAMED_DATE = re.compile(
    r"(?<!\w)(?P<d>\d{1,2})(?:st|nd|rd|th)?\s*(?:of\s+)?"
    rf"(?P<month>{'|'.join(sorted(_MONTHS, key=len, reverse=True))})\.?"
    r"(?:,?\s*(?P<y>\d{4})(?![\d.,]|\s*(?:k|rb|ribu|jt|juta)\b))?(?!\w)",
    re.IGNORECASE,
)

# How far back a typed date may reach. The backfill goes back two weeks and an
# answer rarely more than a few days; beyond a season it is likelier a slip of
# the year, 28/10/25 for 28/10/26, than a receipt that sat unsent for months.
HAND_DATE_REACH = timedelta(days=90)

_Written = tuple[tuple[int, int], tuple[int, int, int | None]]


def find_date(text: str, sent_on: date) -> date | None:
    """The day a person wrote beside a photo, or None if there is any doubt.

    `sent_on` is the day the photo reached the group. A date without a year is
    the latest such day not after it, and a date after it, or further back
    than `HAND_DATE_REACH`, is refused. Two different dates in one caption are
    refused too, since nothing says which of them the expense belongs to.
    """
    days = {_on_the_calendar(written, sent_on) for _, written in _dates_written(text)}
    if len(days) != 1:
        return None
    (day,) = days
    if day is None or not (sent_on - HAND_DATE_REACH <= day <= sent_on):
        return None
    return day


def without_dates(text: str) -> str:
    """The text with every date blanked out, the same length, so its numbers are not counted."""
    for (start, end), _ in _dates_written(text):
        text = text[:start] + " " * (end - start) + text[end:]
    return text


def _dates_written(text: str) -> list[_Written]:
    """Every span shaped like a real calendar date, with its day, month and year.

    Shape alone, with no judgement of whether the date is plausible, because
    this is also what keeps a date out of the amounts: 28.10.2026 must not be
    twenty-eight million rupiah even when it is too old to be worth filing.
    """
    found: list[_Written] = []
    for match in _NUMERIC_DATE.finditer(text):
        if match["iso_y"]:
            written = (int(match["iso_d"]), int(match["iso_m"]), int(match["iso_y"]))
        else:
            # Without a year only a slash makes it a date, since 2.5 is two and
            # a half million and 14.30 is the time. And it must run to three
            # digits, because 1/2 and 3/4 are fractions far more often than days.
            if match["y"] is None and (match["sep"] != "/" or len(match["d"] + match["m"]) < 3):
                continue
            written = (int(match["d"]), int(match["m"]), _full_year(match["y"]))
        if _is_a_day(*written):
            found.append((match.span(), written))
    for match in _NAMED_DATE.finditer(text):
        written = (int(match["d"]), _MONTHS[match["month"].lower()], _full_year(match["y"]))
        if _is_a_day(*written):
            found.append((match.span(), written))
    return found


def _full_year(year: str | None) -> int | None:
    if year is None:
        return None
    return 2000 + int(year) if len(year) == 2 else int(year)


def _is_a_day(day: int, month: int, year: int | None) -> bool:
    # A leap year stands in for a missing one, so 29/02 is not refused early.
    try:
        date(year or 2000, month, day)
    except ValueError:
        return False
    return True


def _on_the_calendar(written: tuple[int, int, int | None], sent_on: date) -> date | None:
    day, month, year = written
    try:
        if year is not None:
            return date(year, month, day)
        this_year = date(sent_on.year, month, day)
        return this_year if this_year <= sent_on else date(sent_on.year - 1, month, day)
    except ValueError:
        return None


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
