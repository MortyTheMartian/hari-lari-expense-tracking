"""The classifier is told what the sender said to expect, and always answers with a list.

Stage B of the message-understanding overhaul. The Brief says how many documents
the sender claims and what each came to; the classifier is shown that after the
photo, as it is shown the neighbours, so the photo is read first and on its own
terms. Whether the reading agrees is not decided here (that is reconcile's), and
nor is a payment covering two kinds of expense: the flag is recorded, and no
longer a reason to ask.
"""

import pytest
from pydantic import ValidationError

from hari_lari_expense_tracking.brief import Role, SpeechAct
from hari_lari_expense_tracking.classifier import OpenAIClassifier
from hari_lari_expense_tracking.prompt import build_instructions, expected_documents
from hari_lari_expense_tracking.schema import (
    Action,
    Classification,
    DocumentType,
    MessageKind,
)

from .conftest import (
    GROUP_CHAT_ID,
    TODAY,
    FakeClassifier,
    FakeUnderstander,
    item,
    make_brief,
    make_expense,
    make_result,
)
from .test_classifier_failures import FakeResponse
from .test_splitting import build, send

FOUR_BILLS = make_brief(
    speech_act=SpeechAct.NEW_DOCUMENTS,
    intent=None,
    declared_count=4,
    items=[
        item(286_000, "building materials", role=Role.BILL),
        item(30_000, "building materials", role=Role.BILL),
        item(56_000, "building materials", role=Role.BILL),
        item(59_200, "laundry", role=Role.BILL, vendor="Laundry"),
    ],
    stated_date="2026-11-15",
)


# --- what the classifier is told ------------------------------------------- #


def test_a_count_and_figures_are_said_in_order():
    text = expected_documents(FOUR_BILLS)

    assert "Number of documents: 4." in text
    figures = [line for line in text.splitlines() if line.startswith("   ")]
    assert [line.split(" IDR")[0] for line in figures] == [
        "   1. 286,000",
        "   2. 30,000",
        "   3. 56,000",
        "   4. 59,200",
    ]
    assert "shop or payee: Laundry" in figures[3]
    assert "for: laundry" in figures[3]
    assert "Date: 2026-11-15." in text
    assert "`documents` has 4 entries" in text


def test_the_classifier_is_told_to_return_what_it_sees_not_what_was_claimed():
    text = expected_documents(FOUR_BILLS)

    assert "if you can see a different number, return that number" in text
    assert "`caption_note`" in text


def test_a_transfer_is_one_document_whatever_bills_the_caption_lists():
    brief = make_brief(
        speech_act=SpeechAct.NEW_DOCUMENTS,
        intent=None,
        items=[
            item(372_000, "building materials", role=Role.BILL, count=3),
            item(59_200, "laundry", role=Role.BILL),
        ],
    )

    text = expected_documents(brief)

    assert "Number of documents" not in text, "bills a transfer paid are not its documents"
    assert "the total of 3 bills" in text
    assert "a transfer is one document" in text


def test_a_figure_for_the_rest_is_not_printed_as_a_number():
    brief = make_brief(
        speech_act=SpeechAct.NEW_DOCUMENTS,
        intent=None,
        items=[item(1_500_000, "guard"), item(None, "wages", the_rest=True)],
    )

    assert "the rest of the total" in expected_documents(brief)


def test_a_stated_date_alone_is_worth_saying():
    brief = make_brief(speech_act=SpeechAct.NEW_DOCUMENTS, intent=None, stated_date="2026-11-15")

    text = expected_documents(brief)

    assert "Date: 2026-11-15." in text
    assert "Number of documents" not in text


def test_nothing_is_said_when_the_sender_claimed_nothing():
    brief = make_brief(speech_act=SpeechAct.NEW_DOCUMENTS, intent=None)

    assert expected_documents(brief) == ""


@pytest.mark.parametrize("speech_act", [SpeechAct.ANSWER, SpeechAct.CORRECTION, SpeechAct.CHATTER])
def test_figures_in_an_answer_are_not_claims_about_this_photo(speech_act):
    """A caption that answers a question talks about the other receipt."""
    brief = make_brief(
        speech_act=speech_act, items=[item(260_000, "knife", role=Role.BILL)], declared_count=2
    )

    assert expected_documents(brief) == ""


# --- what is sent to the model --------------------------------------------- #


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
    return OpenAIClassifier(api_key="unused", model="gpt-6-luna", client=client), client.responses


def texts(request: dict) -> list[str]:
    return [part.get("text", "<image>") for part in request["input"][0]["content"]]


async def test_the_expectation_goes_after_the_image_and_the_neighbours():
    subject, responses = recorded()
    expected = expected_documents(FOUR_BILLS)

    await subject(b"\xff\xd8\xff", "Four bills", "neighbours here", expected)

    [request] = responses.requests
    assert texts(request) == [
        "The sender wrote: Four bills",
        "<image>",
        "neighbours here",
        expected,
    ]


async def test_the_caption_still_goes_through_as_the_sender_wrote_it():
    subject, responses = recorded()

    await subject(b"\xff\xd8\xff", "Four bills", expected=expected_documents(FOUR_BILLS))

    [request] = responses.requests
    assert texts(request)[0] == "The sender wrote: Four bills"


async def test_the_instructions_are_the_same_with_or_without_an_expectation():
    """So OpenAI's cache on the system prompt still applies."""
    subject, responses = recorded()

    await subject(b"\xff\xd8\xff", "Four bills")
    await subject(b"\xff\xd8\xff", "Four bills", expected=expected_documents(FOUR_BILLS))

    plain, informed = responses.requests
    assert plain["instructions"] == informed["instructions"]
    assert "Number of documents" not in informed["instructions"]


async def test_a_photo_with_nothing_expected_sends_exactly_what_it_always_did():
    subject, responses = recorded()

    await subject(b"\xff\xd8\xff", "Gardening")

    [request] = responses.requests
    assert texts(request) == ["The sender wrote: Gardening", "<image>"]


async def test_a_retry_after_a_truncated_answer_still_carries_the_expectation():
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
    expected = expected_documents(FOUR_BILLS)

    await subject(b"\xff\xd8\xff", "Four bills", expected=expected)

    assert len(responses.requests) == 2
    assert all(texts(request)[-1] == expected for request in responses.requests)


# --- the pipeline ---------------------------------------------------------- #


async def test_a_caption_that_states_figures_reaches_the_classifier_as_an_expectation(
    telegram, settings, stores
):
    classifier = FakeClassifier()
    pipeline = build(
        telegram, settings, stores, classifier, FakeUnderstander(captions=[FOUR_BILLS])
    )

    await send(pipeline, message_id=1, with_photo=True, caption="Four bills: 286k, 30k, 56k, 59.2k")

    assert classifier.expected == [expected_documents(FOUR_BILLS)]
    assert classifier.calls[0][1] == "Four bills: 286k, 30k, 56k, 59.2k"


async def test_a_bare_photo_is_read_with_nothing_expected(telegram, settings, stores):
    classifier = FakeClassifier()
    pipeline = build(telegram, settings, stores, classifier)

    await send(pipeline, message_id=1, with_photo=True)

    assert classifier.expected == [""]


async def test_a_caption_claiming_nothing_is_read_with_nothing_expected(telegram, settings, stores):
    classifier = FakeClassifier()
    pipeline = build(telegram, settings, stores, classifier)

    await send(pipeline, message_id=1, with_photo=True, caption="Gardening")

    assert classifier.expected == [""]


# --- always a list --------------------------------------------------------- #


def test_a_reading_is_a_list_of_documents():
    one = make_result().classification
    assert [d.amount for d in one.documents] == [102_500.0]

    several = Classification(
        kind=MessageKind.EXPENSE,
        document_type=DocumentType.BILL,
        confidence=0.9,
        note="Two bills.",
        documents=[make_expense(amount=1.0), make_expense(amount=2.0)],
    )
    assert [d.amount for d in several.documents] == [1.0, 2.0]
    assert several.expense is several.documents[0]
    assert several.more_expenses == several.documents[1:]


def test_a_reading_that_is_not_an_expense_has_an_empty_list():
    nothing = make_result(kind=MessageKind.NOT_EXPENSE).classification

    assert nothing.documents == []
    assert nothing.expense is None


def test_an_expense_with_no_document_is_refused():
    with pytest.raises(ValidationError, match="no document was extracted"):
        Classification(
            kind=MessageKind.EXPENSE,
            document_type=DocumentType.BILL,
            confidence=0.9,
            note="x",
            documents=[],
        )


def test_a_reading_stored_as_first_and_the_rest_still_loads():
    """The message log holds readings written before the list existed."""
    current = make_result().classification
    first = current.documents[0].model_dump(mode="json")
    second = make_expense(amount=5.0, recipient="Other").model_dump(mode="json")
    old = {
        "kind": "expense",
        "document_type": "bill",
        "confidence": 0.9,
        "note": "old",
        "expense": first,
        "covers_several": False,
        "more_expenses": [second],
        "amount_in_doubt": False,
    }

    loaded = Classification.model_validate(old)

    assert [d.amount for d in loaded.documents] == [102_500.0, 5.0]
    assert "expense" not in loaded.model_dump(), "written back in the one shape"


def test_the_schema_given_to_the_model_has_the_list_and_not_the_old_pair():
    schema = Classification.model_json_schema()

    assert "documents" in schema["required"]
    assert "expense" not in schema["properties"]
    assert "more_expenses" not in schema["properties"]


def test_the_instructions_speak_of_documents_and_not_of_a_first_and_the_rest():
    text = build_instructions(TODAY)

    assert "more_expenses" not in text
    assert "`documents`" in text


def test_a_list_of_several_is_refused_for_anything_but_bills():
    with pytest.raises(ValidationError, match="only a bill"):
        Classification(
            kind=MessageKind.EXPENSE,
            document_type=DocumentType.TRANSFER_RECEIPT,
            confidence=0.9,
            note="x",
            documents=[make_expense(), make_expense()],
        )


# --- covers_several is no longer a reason to ask --------------------------- #


async def test_a_confident_reading_flagged_as_several_kinds_is_filed_without_a_question(
    telegram, settings, stores
):
    classifier = FakeClassifier(make_result(covers_several=True, confidence=0.95))
    pipeline = build(telegram, settings, stores, classifier)

    outcome = await send(pipeline, message_id=1, with_photo=True)

    assert outcome.action is Action.CREATED_EXPENSE
    assert telegram.texts_to(GROUP_CHAT_ID) == []
