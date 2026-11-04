"""What happens when the model's answer cannot be used.

A creased, sideways invoice sent the model deep into reasoning, and reasoning
tokens come out of the same budget as the answer, so the JSON arrived cut off
at `"total appears to be Rp `. The SDK validates as it parses, so that surfaced
as an exception from inside the call and the message was dropped: no row, no
question, nothing in the log.
"""

from pydantic import ValidationError

from hari_lari_expense_tracking.classifier import OpenAIClassifier
from hari_lari_expense_tracking.schema import Classification, DocumentType, MessageKind

from .conftest import make_expense

TRUNCATED = "truncated JSON"


class FakeResponses:
    """Fails for the first `failures` calls, then answers properly."""

    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.budgets: list[int] = []

    async def parse(self, **kwargs):
        self.budgets.append(kwargs["max_output_tokens"])
        if self.failures > 0:
            self.failures -= 1
            raise ValidationError.from_exception_data(TRUNCATED, [])
        return FakeResponse()


class FakeResponse:
    status = "completed"
    usage = None

    @property
    def output_parsed(self) -> Classification:
        return Classification(
            kind=MessageKind.EXPENSE,
            document_type=DocumentType.BILL,
            confidence=0.9,
            note="A legible bill.",
            expense=make_expense(transfer_txn_id=None),
        )


class FakeClient:
    def __init__(self, failures: int) -> None:
        self.responses = FakeResponses(failures)


def classifier(failures: int) -> tuple[OpenAIClassifier, FakeClient]:
    client = FakeClient(failures)
    return (
        OpenAIClassifier(
            api_key="unused", model="gpt-6-luna", max_output_tokens=4000, client=client
        ),
        client,
    )


async def test_a_truncated_answer_is_retried_with_more_room():
    subject, client = classifier(failures=1)

    result = await subject(image=b"jpeg", caption="")

    assert result.classification.kind is MessageKind.EXPENSE
    assert client.responses.budgets == [4000, 8000], "the retry buys room, not a new question"


async def test_a_photo_that_fails_twice_becomes_a_question_not_a_crash():
    """The whole point: a lost message leaves no trace, a question does."""
    subject, _ = classifier(failures=2)

    result = await subject(image=b"jpeg", caption="")

    assert result.classification.kind is MessageKind.INCONCLUSIVE
    assert result.classification.expense is None
    assert result.classification.confidence == 0.0


async def test_the_uncounted_cost_is_admitted_in_the_note():
    subject, _ = classifier(failures=2)

    result = await subject(image=b"jpeg", caption="")

    assert "not counted" in result.classification.note
    assert result.usage.cost_usd == 0.0


async def test_a_good_answer_is_not_retried():
    subject, client = classifier(failures=0)

    await subject(image=b"jpeg", caption="")

    assert client.responses.budgets == [4000]
