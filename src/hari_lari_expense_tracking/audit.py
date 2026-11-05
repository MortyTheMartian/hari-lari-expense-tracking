"""Checking the books for the mistakes matching is known to make.

Matching decides one photo at a time, with only what it knows then. This reads
the finished rows instead, where a pair that was filed twice is plain to see,
and it does not have to be right about anything: it raises suspicions for a
person to settle, so a false alarm costs a glance.

It exists because of 5 November 2026. A till receipt and the transfer paying it
back were filed as two expenses, and so were a gardener's nota and the transfer
settling it. Both pairs agreed to the rupiah. Nothing in the books said so, and
only reading the log found them. The matching that let them through is fixed,
but the fix is a rule about dates and amounts, and the next way round it will be
something else. A standing check on the books themselves does not depend on
having guessed how it will go wrong.
"""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from enum import StrEnum

from .schema import ExpenseRecord, is_a_share

# Two halves of one expense are rarely filed more than a month apart: the bill
# is photographed when the goods arrive and the transfer when someone pays. Past
# that, the same amount twice is likelier to be two purchases.
PAIRING_REACH = timedelta(days=30)


class Suspicion(StrEnum):
    COUNTED_TWICE = "possibly counted twice"
    REPEATED_AMOUNT = "the same purchase more than once"
    NO_EVIDENCE = "no photo behind it"
    UNPAID = "a bill with no transfer against it"


@dataclass(frozen=True)
class Finding:
    suspicion: Suspicion
    rows: tuple[ExpenseRecord, ...]
    why: str

    @property
    def amount_k_idr(self) -> int:
        """What the books carry for this, which is what is at stake."""
        return sum(row.amount_k_idr for row in self.rows)

    @property
    def at_stake_k_idr(self) -> int:
        """What would come off the total if the suspicion is right."""
        if self.suspicion is Suspicion.COUNTED_TWICE:
            return self.amount_k_idr - max(row.amount_k_idr for row in self.rows)
        return 0


def _near(left: date | None, right: date | None, reach: timedelta) -> bool:
    if left is None or right is None:
        return True
    return abs(left - right) <= reach


def _halves_of_one_expense(rows: Sequence[ExpenseRecord]) -> list[Finding]:
    """A bill and a transfer of the same amount, each filed as its own expense.

    The shape of a double count: one row holding a bill and no transfer, another
    holding a transfer and no bill, for the same money and around the same time.
    Said the other way round, one of these two expenses was never paid for and
    the other was never bought.
    """
    bills = [row for row in rows if row.has_bill and not row.has_transfer]
    transfers = [row for row in rows if row.has_transfer and not row.has_bill]

    findings = []
    for bill in bills:
        for transfer in transfers:
            if bill.amount_k_idr != transfer.amount_k_idr:
                continue
            if not _near(bill.expense_date, transfer.expense_date, PAIRING_REACH):
                continue
            findings.append(
                Finding(
                    Suspicion.COUNTED_TWICE,
                    (bill, transfer),
                    f"{bill.expense_id} is a bill for {bill.amount_k_idr} k with no transfer "
                    f"against it, and {transfer.expense_id} is a transfer for the same amount "
                    f"with no bill behind it, so this may be one expense entered twice",
                )
            )
    return findings


def _the_same_purchase_twice(rows: Sequence[ExpenseRecord]) -> list[Finding]:
    """The same amount, the same party and the same day: one photo filed twice.

    It has to be all three. A cafe reorders the same thing at the same price
    constantly, and the 434 rows kept by hand hold 640 k of coffee beans from
    I Made Fictional most weeks, 474 k of milk every fortnight and a weekly
    salary of 3,980 k. Flagging a repeated amount on its own raised 27 of those
    and not one real duplicate, which is worse than raising nothing: a check
    that cries wolf every week is a check nobody reads.
    """
    by_purchase: dict[tuple[int, str, date | None], list[ExpenseRecord]] = defaultdict(list)
    for row in rows:
        by_purchase[(row.amount_k_idr, row.vendor.casefold(), row.expense_date)].append(row)

    findings = []
    for (amount, _, when), group in by_purchase.items():
        if len(group) < 2:
            continue
        if _shares_of_one_payment(group):
            continue
        findings.append(
            Finding(
                Suspicion.REPEATED_AMOUNT,
                tuple(group),
                f"{', '.join(row.expense_id for row in group)} are all for {amount} k to "
                f"{group[0].vendor} on {when}, which is either one purchase filed "
                f"{len(group)} times or that many identical ones in a day",
            )
        )
    return findings


def _shares_of_one_payment(group: Sequence[ExpenseRecord]) -> bool:
    """Parts of one divided payment, which are not copies of each other.

    An even split -- half the wages to the cook, half to the builder -- gives
    two rows with the same amount, payee and day, which is also what filing
    one receipt twice gives. The rows say which they are, so this reads what
    they say. Both conditions are required: the comment alone could be carried
    by a copied row, and the transaction id alone is shared by a true
    duplicate too.
    """
    return all(is_a_share(row.comment) for row in group) and (
        len({row.transfer_txn_id for row in group}) == 1 and bool(group[0].transfer_txn_id)
    )


def _ours(row: ExpenseRecord) -> bool:
    """Whether this bot wrote the row.

    The hundreds of rows kept by hand before any of this existed have no
    Expense ID, no photo links and often only one side of the paperwork. They
    are not mistakes, they are history, and holding them to what the bot
    promises would bury every real finding.
    """
    return row.expense_id.startswith("exp_")


def _without_evidence(rows: Sequence[ExpenseRecord]) -> list[Finding]:
    """A row of ours with no photo behind it at all.

    Every row this bot writes links to the message it came from, so one without
    a link was written by a version of this that was wrong, and nobody can
    check it.
    """
    return [
        Finding(
            Suspicion.NO_EVIDENCE,
            (row,),
            f"{row.expense_id} has neither a bill nor a transfer photo, so there is nothing "
            "to check it against",
        )
        for row in rows
        if _ours(row) and not row.bill_photo_url and not row.transfer_photo_url
    ]


def _still_unpaid(rows: Sequence[ExpenseRecord], as_of: date) -> list[Finding]:
    """A bill with no transfer long after it arrived.

    Mostly these are real: someone bought something and has not been paid back
    yet, which is worth knowing on its own. But it is also what one half of a
    double count looks like once its partner has been settled, so they are
    listed rather than assumed.
    """
    stale = as_of - PAIRING_REACH
    return [
        Finding(
            Suspicion.UNPAID,
            (row,),
            f"{row.expense_id} is a bill for {row.amount_k_idr} k from "
            f"{row.expense_date} with no transfer against it",
        )
        for row in rows
        if _ours(row)
        and row.has_bill
        and not row.has_transfer
        and row.expense_date is not None
        and row.expense_date < stale
    ]


def audit(rows: Iterable[ExpenseRecord], as_of: date | None = None) -> list[Finding]:
    """Everything about the books worth a person's attention, worst first."""
    rows = list(rows)
    as_of = as_of or date.today()
    findings = (
        _halves_of_one_expense(rows)
        + _the_same_purchase_twice(rows)
        + _without_evidence(rows)
        + _still_unpaid(rows, as_of)
    )
    return sorted(findings, key=lambda f: (-f.at_stake_k_idr, f.suspicion.value))


def summarise(findings: Sequence[Finding], rows: Sequence[ExpenseRecord]) -> str:
    """What to print, or to send in a weekly message."""
    total = sum(row.amount_k_idr for row in rows)
    if not findings:
        return f"{len(rows)} rows, {total:,} k IDR. Nothing looks wrong."

    at_stake = sum(finding.at_stake_k_idr for finding in findings)
    lines = [f"{len(rows)} rows, {total:,} k IDR. {len(findings)} to look at."]
    if at_stake:
        lines.append(f"Up to {at_stake:,} k IDR of that may be counted twice.")

    for suspicion in Suspicion:
        of_a_kind = [finding for finding in findings if finding.suspicion is suspicion]
        if not of_a_kind:
            continue
        lines.append(f"\n{suspicion.value} ({len(of_a_kind)}):")
        lines.extend(f"  {finding.why}" for finding in of_a_kind)
    return "\n".join(lines)
