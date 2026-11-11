"""Deciding whether two recipient names are the same person.

Bank transfer screenshots cut names off after about 24 characters, which is why
the existing sheet holds `Recipient Two Example Aaa` and `Recipient One Example
Aa`, both exactly 24, and the same man once as `Recipient One Example Ab`.
So names are compared on a normalised prefix rather than for equality, and the
variants a prefix cannot reconcile are listed in `config/recipient_aliases.csv`.
"""

import csv
import logging
import re
from pathlib import Path

log = logging.getLogger(__name__)

UNKNOWN = "Unknown"

# Long enough that two different people are unlikely to share it: "Ni Wayan" is
# eight characters and shared by many, so a prefix must be longer than a
# Balinese given name to count on its own.
MIN_PREFIX = 12

_PUNCTUATION = re.compile(r"[^\w\s]+", re.UNICODE)


def normalise(name: str | None) -> str:
    """Case, spacing and punctuation removed, so only the letters matter."""
    if not name:
        return ""
    collapsed = " ".join(_PUNCTUATION.sub(" ", name).split())
    return collapsed.casefold()


class RecipientBook:
    """Canonical names, and whether two names refer to one person."""

    def __init__(self, aliases: dict[str, str] | None = None) -> None:
        self._aliases = {normalise(raw): canonical for raw, canonical in (aliases or {}).items()}

    @classmethod
    def from_csv(cls, path: Path) -> "RecipientBook":
        if not path.exists():
            # In production, a missing alias file breaks reconciliation, so this must
            # be a warning rather than an informational message.
            log.warning("no recipient alias file at %s; names are used as printed", path)
            return cls()
        aliases: dict[str, str] = {}
        with path.open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                raw = (row.get("raw_name") or "").strip()
                canonical = (row.get("canonical_name") or "").strip()
                if raw and canonical:
                    aliases[raw] = canonical
        return cls(aliases)

    def canonical(self, name: str | None) -> str:
        """The agreed spelling of a name, or Unknown when there is none."""
        if not name or name.strip() in {"", "?", "-"}:
            return UNKNOWN
        return self._aliases.get(normalise(name), name.strip())

    def same(self, left: str | None, right: str | None) -> bool:
        """Whether two names are the same person.

        Unknown never matches anything, including another Unknown: two payments
        with no recorded recipient are not evidence of being the same payment.
        """
        first, second = self.canonical(left), self.canonical(right)
        if UNKNOWN in (first, second):
            return False
        a, b = normalise(first), normalise(second)
        if not a or not b:
            return False
        if a == b:
            return True
        shorter, longer = sorted((a, b), key=len)
        return len(shorter) >= MIN_PREFIX and longer.startswith(shorter)
