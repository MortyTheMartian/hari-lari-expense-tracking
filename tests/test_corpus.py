"""Every recorded conversation in corpus/, replayed offline and held to its expectations.

The corpus is real receipts and captions, so it is kept out of the repository
(see `scripts/build_corpus.py`, which rebuilds it from the staging snapshots).
Where it is absent, as in CI, these tests are skipped rather than failing.

A case announced as failing (`known_failing`) is expected to fail and says which
task will fix it. If it starts passing, that is reported as a failure so the
announcement is removed rather than left to hide the next regression.
"""

from pathlib import Path

import pytest

from hari_lari_expense_tracking import replay

CORPUS = Path(__file__).resolve().parent.parent / "corpus"
CASES = sorted(CORPUS.glob("*.json")) if CORPUS.is_dir() else []


@pytest.mark.parametrize("path", CASES, ids=[path.stem for path in CASES])
async def test_the_case_comes_to_what_it_expects(path):
    case = replay.load_case(path)

    result = await replay.run_case(case)
    problems = replay.check(result)

    if case.known_failing:
        if not problems:
            pytest.fail(f"passes now; remove known_failing ({case.known_failing})")
        pytest.xfail(case.known_failing)
    assert not problems, replay.report(result, problems)
