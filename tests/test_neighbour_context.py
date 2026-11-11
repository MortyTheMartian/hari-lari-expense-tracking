"""The classifier is shown what was filed just before the photo it is reading.

The real case: a gardening transfer and the gardening bill sent straight after
it came out as Operations / Property Management on one and Construction / Space
Fit Out on the other, because each photo was read alone. The context makes the
two readings agree and nothing more. Pairing stays in `find_match`, and the
amount, the date and the transaction id still come from the document alone: a
nota that gives only a month must come back with no date, whatever the row
beside it says.
"""

import base64
from datetime import date

from hari_lari_expense_tracking.categories import Category1, Category2
from hari_lari_expense_tracking.classifier import OpenAIClassifier
from hari_lari_expense_tracking.matching import (
    ADJACENT_MESSAGES,
    NEIGHBOURS_SHOWN,
    recent_neighbours,
)
from hari_lari_expense_tracking.prompt import neighbour_context
from hari_lari_expense_tracking.schema import Action, DocumentType, ExpenseRecord

from .conftest import GROUP_CHAT_ID, FakeClassifier, make_expense, make_result
from .test_classifier_failures import FakeResponse
from .test_splitting import build, send

TXN = "20261029CENAIDA51049221325"


def row(message: int, *, bill: bool = False, **fields) -> ExpenseRecord:
    """A filed row whose only evidence is the photo at that message number."""
    url = f"https://t.me/c/{abs(GROUP_CHAT_ID)}/{message}"
    defaults = {
        "expense_id": f"exp_20261029_{message:06d}",
        "expense_date": date(2026, 10, 29),
        "category_1": Category1.OPERATIONS,
        "category_2": Category2.PROPERTY_MANAGEMENT,
        "description": "gardening work",
        "vendor": "KETUT SAMPLER",
        "bill_sent": bill,
        "transfer_sent": not bill,
        "amount_k_idr": 830,
        "transfer_txn_id": None if bill else TXN,
        "bill_photo_url": url if bill else None,
        "transfer_photo_url": None if bill else url,
    }
    return ExpenseRecord(**(defaults | fields))


# --- the text -------------------------------------------------------------- #


def test_the_context_names_what_the_twin_needs_to_be_read_the_same_way():
    text = neighbour_context([row(69)])

    assert "message 69" in text
    assert "transfer receipt" in text
    assert "830 k IDR" in text
    assert "Operations / Property Management" in text
    assert '"gardening work"' in text
    assert "KETUT SAMPLER" in text
    assert "give it the same category_1, category_2, category_3 and description" in text


def test_a_bill_is_called_a_bill_and_an_unknown_payee_is_left_out():
    text = neighbour_context([row(59, bill=True, vendor="Unknown")])

    assert "message 59, bill" in text
    assert "paid to" not in text


def test_a_third_category_level_is_shown_when_the_row_has_one():
    from hari_lari_expense_tracking.categories import Category3

    text = neighbour_context(
        [row(59, bill=True, category_2=Category2.SUPPLIES, category_3=Category3.KITCHEN_FOOD)]
    )

    assert "Operations / Supplies / Kitchen/Food" in text


def test_there_is_no_context_when_nothing_is_waiting():
    """What is sent must then be identical to what was always sent."""
    assert neighbour_context([]) == ""


def test_the_model_is_told_not_to_decide_the_match():
    flat = " ".join(neighbour_context([row(69)]).split())

    assert "Do not decide whether it matches" in flat


def test_the_amount_date_and_transaction_id_are_never_to_be_copied():
    flat = " ".join(neighbour_context([row(69)]).split())

    assert "The amount, date and transaction id come from this document only" in flat
    assert "never from these rows" in flat


def test_the_neighbours_transaction_id_is_not_in_the_text_at_all():
    """A reference copied from the row would make two different payments look alike."""
    assert TXN not in neighbour_context([row(69)])


def test_the_neighbours_date_is_only_ever_given_as_information_about_the_row():
    """It sits inside the row's own line, never in the rule the model is to follow."""
    text = neighbour_context([row(69)])
    [listed] = [line for line in text.splitlines() if line.startswith("- ")]
    rule = text.split("\n\n", 1)[1]

    assert "2026-10-29" in listed
    assert "2026-10-29" not in rule
    assert "document_date" not in rule, "no instruction to fill the date in at all"


def test_a_long_description_cannot_swamp_the_prompt():
    text = neighbour_context([row(69, description="plants\nand more " * 40)])

    [listed] = [line for line in text.splitlines() if line.startswith("- ")]
    assert "\n" not in listed
    assert len(listed) < 300


# --- which rows ------------------------------------------------------------ #


def test_only_rows_from_the_last_few_messages_are_neighbours():
    near = row(100 - ADJACENT_MESSAGES)
    far = row(100 - ADJACENT_MESSAGES - 1, expense_id="exp_20261029_far")

    assert recent_neighbours([near, far], 100) == [near]


def test_a_row_that_already_has_both_halves_is_not_waiting():
    complete = row(99, bill=True, transfer_sent=True)

    assert recent_neighbours([complete], 100) == []


def test_rows_written_by_hand_are_not_neighbours():
    assert recent_neighbours([row(99, expense_id="hist_0001")], 100) == []


def test_one_share_of_a_divided_payment_is_not_a_neighbour():
    from hari_lari_expense_tracking.schema import SHARE_OF_A_PAYMENT

    assert recent_neighbours([row(99, comment=SHARE_OF_A_PAYMENT)], 100) == []


def test_a_photo_is_not_its_own_neighbour():
    assert recent_neighbours([row(100)], 100) == []


def test_at_most_three_are_shown_and_the_nearest_come_first():
    rows = [row(number) for number in (95, 99, 97, 98, 96)]

    shown = recent_neighbours(rows, 100)

    assert len(shown) == NEIGHBOURS_SHOWN == 3
    assert [r.transfer_photo_url.rsplit("/", 1)[-1] for r in shown] == ["99", "98", "97"]


# --- what is sent ---------------------------------------------------------- #


class RecordingResponses:
    def __init__(self) -> None:
        self.requests: list[dict] = []

    async def parse(self, **kwargs):
        self.requests.append(kwargs)
        return FakeResponse()


class RecordingClient:
    def __init__(self) -> None:
        self.responses = RecordingResponses()


def recorded() -> tuple[OpenAIClassifier, RecordingResponses]:
    client = RecordingClient()
    subject = OpenAIClassifier(api_key="unused", model="gpt-6-luna", client=client)
    return subject, client.responses


def kinds(request: dict) -> list[str]:
    return [part["type"] for part in request["input"][0]["content"]]


async def test_the_context_goes_after_the_image_in_the_user_message():
    """Ahead of the photo it moved a month-only date to a day in most runs."""
    subject, responses = recorded()
    context = neighbour_context([row(69)])

    await subject(b"\xff\xd8\xff", "Gardening invoice", context)

    [request] = responses.requests
    assert kinds(request) == ["input_text", "input_image", "input_text"]
    first, _, last = request["input"][0]["content"]
    assert first["text"] == "The sender wrote: Gardening invoice", "the caption is untouched"
    assert last["text"] == context


async def test_the_instructions_do_not_change_when_there_are_neighbours():
    """So OpenAI's cache on the system prompt still applies."""
    subject, responses = recorded()

    await subject(b"\xff\xd8\xff", "Gardening invoice")
    await subject(b"\xff\xd8\xff", "Gardening invoice", neighbour_context([row(69)]))

    plain, with_neighbours = responses.requests
    assert plain["instructions"] == with_neighbours["instructions"]
    assert "Photos filed just before" not in with_neighbours["instructions"]


async def test_a_photo_with_no_neighbour_sends_exactly_what_it_always_did():
    subject, responses = recorded()
    image = b"\xff\xd8\xff"

    await subject(image, "Gardening invoice")

    [request] = responses.requests
    assert request["input"] == [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "The sender wrote: Gardening invoice"},
                {
                    "type": "input_image",
                    "image_url": "data:image/jpeg;base64," + base64.b64encode(image).decode(),
                    "detail": "high",
                },
            ],
        }
    ]


async def test_a_retry_after_a_truncated_answer_still_carries_the_context():
    from pydantic import ValidationError

    subject, responses = recorded()
    original = responses.parse
    failed = []

    async def fail_once(**kwargs):
        if not failed:
            failed.append(True)
            responses.requests.append(kwargs)
            raise ValidationError.from_exception_data("truncated JSON", [])
        return await original(**kwargs)

    responses.parse = fail_once

    await subject(b"\xff\xd8\xff", "", neighbour_context([row(69)]))

    assert len(responses.requests) == 2
    assert all(kinds(request)[-1] == "input_text" for request in responses.requests)
    assert all(len(kinds(request)) == 3 for request in responses.requests)


# --- the pipeline ---------------------------------------------------------- #


def transfer_reading():
    return make_result(
        document_type=DocumentType.TRANSFER_RECEIPT,
        expense=make_expense(
            amount=830_000.0, recipient="KETUT SAMPLER", description="gardening work"
        ),
    )


def bill_reading():
    return make_result(
        document_type=DocumentType.BILL,
        expense=make_expense(
            amount=830_000.0,
            recipient="Kebun Lari Lari",
            description="gardening work",
            document_date=None,
            transfer_txn_id=None,
        ),
    )


async def test_the_second_photo_is_read_with_the_first_as_its_neighbour(telegram, settings, stores):
    classifier = FakeClassifier(transfer_reading())
    pipeline = build(telegram, settings, stores, classifier)

    await send(pipeline, message_id=69, with_photo=True, caption="Gardening")
    classifier.result = bill_reading()
    outcome = await send(pipeline, message_id=70, with_photo=True, caption="Gardening invoice")

    assert outcome.action is Action.ENRICHED_EXPENSE, "pairing is still matching's call"
    assert classifier.neighbours[0] == "", "nothing was waiting before the first"
    assert "message 69, transfer receipt" in classifier.neighbours[1]
    assert classifier.calls[1][1] == "Gardening invoice", "the caption is the sender's own"


async def test_the_first_photo_is_read_with_no_context(telegram, settings, stores):
    classifier = FakeClassifier(transfer_reading())
    pipeline = build(telegram, settings, stores, classifier)

    await send(pipeline, message_id=69, with_photo=True, caption="Gardening")

    assert classifier.neighbours == [""]


async def test_context_never_decides_the_match(telegram, settings, stores):
    """A different amount is a different expense, however alike the words."""
    classifier = FakeClassifier(transfer_reading())
    pipeline = build(telegram, settings, stores, classifier)
    await send(pipeline, message_id=69, with_photo=True)
    classifier.result = make_result(
        document_type=DocumentType.BILL,
        expense=make_expense(amount=61_000.0, document_date=None, transfer_txn_id=None),
    )

    outcome = await send(pipeline, message_id=70, with_photo=True)

    assert "message 69" in classifier.neighbours[1], "it was shown the neighbour"
    assert outcome.action is Action.CREATED_EXPENSE, "and still was not paired with it"


async def test_a_photo_far_from_the_last_filing_is_read_with_no_context(telegram, settings, stores):
    classifier = FakeClassifier(transfer_reading())
    pipeline = build(telegram, settings, stores, classifier)
    await send(pipeline, message_id=69, with_photo=True)

    await send(pipeline, message_id=69 + ADJACENT_MESSAGES + 1, with_photo=True)

    assert classifier.neighbours == ["", ""]
