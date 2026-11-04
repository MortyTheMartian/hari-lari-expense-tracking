"""Bringing the hand-kept history into the vocabulary the schema uses.

The 437 rows entered by hand before this service existed use category names
that have drifted: "Salary" where the schema says "Construction Labour",
"Utilities & services" in the wrong case, "Equipment" and "Tools" and
"Construction Tools" for one thing, and a handful of rows where a description
was typed into the category column.

Every fix is addressed by content rather than by row number, because the sheet
is edited by hand between runs and a row number goes stale the moment a row is
inserted. The mapping is deliberately explicit: a fuzzy match that silently
recategorised an expense would be worse than leaving it alone.
"""

import re
from dataclasses import dataclass, replace

from .categories import Category1, Category2, Category3, is_allowed_pair

# Recipients that differ only in case or spacing. The spelling kept is the one
# used most often elsewhere in the sheet, so the totals per party add up.
RECIPIENT_ALIASES: dict[str, str] = {
    "ikea": "IKEA",
    "tujuh gagak cv": "Tujuh Gagak CV",
    "dnid tonx rudxxxxx": "DNID Tonx Rudxxxxx",
}

# A recipient nobody recorded. Left empty rather than carried as punctuation,
# which otherwise reads as a party in its own right in any grouping.
UNKNOWN_RECIPIENTS = {"?", "??", "???", "-", "n/a"}


@dataclass(frozen=True)
class Fix:
    """What a row should say instead, and why."""

    category_1: str | None = None
    category_2: str | None = None
    category_3: str | None = None
    documentation: str | None = None
    why: str = ""


# Keyed on the pair as it stands. These are the plain renamings, where the
# intended category is not in doubt.
BY_PAIR: dict[tuple[str, str], Fix] = {
    ("Construction", "Salary"): Fix(
        category_2=Category2.CONSTRUCTION_LABOUR.value, why="builders and site workers"
    ),
    ("Construction", "Payroll / Salary"): Fix(
        category_2=Category2.CONSTRUCTION_LABOUR.value, why="builders and site workers"
    ),
    ("Construction", "Construction Works 1st Week"): Fix(
        category_2=Category2.CONSTRUCTION_LABOUR.value, why="a week of site work"
    ),
    ("Operations", "Salary"): Fix(category_2=Category2.STAFF_SALARY.value, why="our own staff"),
    ("Construction", "Equipment"): Fix(category_2=Category2.TOOLS_EQUIPMENT.value),
    ("Construction", "Tools"): Fix(category_2=Category2.TOOLS_EQUIPMENT.value),
    ("Construction", "Construction Tools"): Fix(category_2=Category2.TOOLS_EQUIPMENT.value),
    ("Construction", "Construction Materials and Tools"): Fix(
        category_2=Category2.CONSTRUCTION_MATERIALS.value,
        why="materials and tools together, filed under materials",
    ),
    ("Construction", "Electricity"): Fix(
        category_2=Category2.UTILITIES_SERVICES.value, why="a utility bill"
    ),
    ("Operations", "Utilities & services"): Fix(category_2=Category2.UTILITIES_SERVICES.value),
    ("Construction", "Construction Waste"): Fix(category_2=Category2.WASTE_DISPOSAL.value),
    ("Construction", "Roof material"): Fix(
        category_2=Category2.CONSTRUCTION_MATERIALS.value, category_3=Category3.ROOFING.value
    ),
    ("Construction", "Kitchen Fit Out"): Fix(category_2=Category2.BAR_KITCHEN_FIT_OUT.value),
    ("Construction", "Space FIt Out"): Fix(category_2=Category2.SPACE_FIT_OUT.value),
    ("Construction", "Construction"): Fix(
        category_2=Category2.UNCATEGORISED.value, why="the category only repeated the first level"
    ),
    ("Operations", "Food"): Fix(
        category_2=Category2.SUPPLIES.value, category_3=Category3.KITCHEN_FOOD.value
    ),
    ("Operations", "IT Tools/Services"): Fix(category_2=Category2.IT_SERVICES.value),
    ("Marketing", "Tech"): Fix(category_2=Category2.IT_SERVICES.value, why="a domain renewal"),
    ("Operations", "admin/office supplies"): Fix(category_2=Category2.OFFICE_ADMIN.value),
    ("Operations", "Direct Event Costs"): Fix(category_2=Category2.EVENTS.value),
    ("Marketing", "Content Creation"): Fix(
        category_2=Category2.SOCIAL_MEDIA.value, why="photography for content"
    ),
}

# Where the same bad pair means different things, told apart by what the
# documentation column says. "??" was used for anything at all.
BY_PAIR_AND_DOCUMENTATION: dict[tuple[str, str, str], Fix] = {
    ("Construction", "??", "ro filter"): Fix(
        category_2=Category2.TOOLS_EQUIPMENT.value, why="a reverse-osmosis water filter"
    ),
    ("Construction", "??", "banner"): Fix(
        category_1=Category1.MARKETING.value,
        category_2=Category2.MARKETING_MATERIALS.value,
        why="a banner is marketing, not construction",
    ),
}

# The one row where a description was typed into the category column. Matched
# on its opening words, which no real category begins with.
DESCRIPTION_IN_CATEGORY = "Domain www.harilari.com"


def fix_for(category_1: str, category_2: str, documentation: str) -> Fix | None:
    """The correction for a row, or None when it already reads correctly."""
    if category_2.startswith(DESCRIPTION_IN_CATEGORY):
        return Fix(
            category_2=Category2.IT_SERVICES.value,
            documentation="Domain www.harilari.com for two years",
            why="the description had been typed into the category column",
        )
    detailed = BY_PAIR_AND_DOCUMENTATION.get(
        (category_1, category_2, documentation.strip().lower())
    )
    if detailed is not None:
        return detailed
    by_pair = BY_PAIR.get((category_1, category_2))
    if by_pair is not None:
        return by_pair
    if category_2 == "??":
        return Fix(
            category_2=Category2.UNCATEGORISED.value, why="the category was left as a question mark"
        )
    return None


# Amounts in euro were noted in passing while the build was being paid for in
# two currencies. The sheet totals rupiah, so the aside is noise that invites a
# reader to compare two numbers that were never meant to agree.
_CURRENCY_ASIDE = re.compile(r"\s*\((?:[^()]*(?:EUR|\u20ac|USD|\$)[^()]*)\)", re.IGNORECASE)


def strip_currency_aside(text: str) -> str:
    """Drop a parenthetical giving the amount in another currency."""
    return _CURRENCY_ASIDE.sub("", text).strip()


def clean_recipient(name: str) -> str:
    """One spelling per party, so grouping by recipient adds up."""
    collapsed = re.sub(r"\s+", " ", name).strip()
    if collapsed.lower() in UNKNOWN_RECIPIENTS:
        return ""
    return RECIPIENT_ALIASES.get(collapsed.lower(), collapsed)


def recognised(category_1: str, category_2: str) -> bool:
    """Whether a pair is one the schema would accept."""
    try:
        return is_allowed_pair(Category1(category_1), Category2(category_2))
    except ValueError:
        return False


@dataclass(frozen=True)
class Change:
    """One cell that should change, named by its column header."""

    column: str
    was: str
    now: str


@dataclass(frozen=True)
class CleanedRow:
    row_number: int
    values: dict[str, str]
    changes: list[Change]

    @property
    def was_changed(self) -> bool:
        return bool(self.changes)

    @property
    def why(self) -> str:
        reasons = [change.column for change in self.changes]
        return ", ".join(reasons)


def clean_row(row_number: int, values: dict[str, str], *, reason: str = "") -> CleanedRow:
    """A row with its corrections applied, and a record of each one."""
    updated = dict(values)
    changes: list[Change] = []

    def set_cell(column: str, now: str) -> None:
        was = values.get(column, "")
        if was == now:
            return
        updated[column] = now
        changes.append(Change(column=column, was=was, now=now))

    fix = fix_for(
        values.get("Expense Category1", "").strip(),
        values.get("Expense Category2", "").strip(),
        values.get("Expense Documentation", ""),
    )
    if fix is not None:
        fix = _without_impossible_pair(fix, values)
        if fix.category_1:
            set_cell("Expense Category1", fix.category_1)
        if fix.category_2:
            set_cell("Expense Category2", fix.category_2)
        if fix.category_3:
            set_cell("Expense Category3", fix.category_3)
        if fix.documentation:
            set_cell("Expense Documentation", fix.documentation)

    set_cell("Recipient", clean_recipient(values.get("Recipient", "")))
    set_cell("Reimbursed to", clean_recipient(values.get("Reimbursed to", "")))
    set_cell(
        "Expense Documentation",
        strip_currency_aside(updated.get("Expense Documentation", "")),
    )

    return CleanedRow(row_number=row_number, values=updated, changes=changes)


def _without_impossible_pair(fix: Fix, values: dict[str, str]) -> Fix:
    """Guard against a mapping that would leave the row unacceptable.

    A correction that produced a pair the schema rejects would simply move the
    problem, so it is dropped to Uncategorised instead, which is at least true.
    """
    category_1 = fix.category_1 or values.get("Expense Category1", "").strip()
    category_2 = fix.category_2 or values.get("Expense Category2", "").strip()
    if recognised(category_1, category_2):
        return fix
    return replace(fix, category_2=Category2.UNCATEGORISED.value)


def clean_all(headers: list[str], rows: list[list[str]]) -> list[CleanedRow]:
    """Every row, cleaned, in sheet order starting at row 2."""
    cleaned = []
    for offset, values in enumerate(rows, start=2):
        as_dict = {
            header: (values[index].strip() if index < len(values) else "")
            for index, header in enumerate(headers)
        }
        cleaned.append(clean_row(offset, as_dict))
    return cleaned
