"""The decision trace: why the pipeline did what it did, kept beside the outcome."""

import json
import logging

from hari_lari_expense_tracking import trace
from hari_lari_expense_tracking.pipeline import ExpensePipeline
from hari_lari_expense_tracking.schema import MessageKind
from hari_lari_expense_tracking.store import JsonlExpenseStore, JsonlMessageLog
from hari_lari_expense_tracking.telegram import Update

from .conftest import FakeClassifier, make_result, make_update


def build(telegram, settings, classifier):
    return ExpensePipeline(
        telegram=telegram,
        message_log=JsonlMessageLog(settings.message_log_path),
        settings=settings,
        classifier=classifier,
        expenses=JsonlExpenseStore(settings.expenses_path),
    )


async def handle(pipeline, **kwargs):
    return await pipeline.handle(Update.model_validate(make_update(**kwargs)))


def rows(settings) -> list[dict]:
    lines = settings.message_log_path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def steps(row: dict) -> dict[str, str]:
    return {entry["step"]: entry["result"] for entry in row["trace"]["steps"]}


async def test_a_low_confidence_photo_records_the_check_that_stopped_it(settings, telegram):
    classifier = FakeClassifier(make_result(confidence=0.55))
    pipeline = build(telegram, settings, classifier)

    await handle(pipeline, with_photo=True, message_id=335, caption="four bills")

    (row,) = [r for r in rows(settings) if r["action"] == "asked human"]
    assert row["trace"]["route"] == "photo"
    assert steps(row)["reconcile"] == "conflict"
    [finding] = row["trace"]["reconcile"]["findings"]
    assert finding["kind"] == "unsure"
    assert "confidence 0.55 is below 0.75" in finding["said"]
    assert row["trace"]["outcome"]["action"] == "asked human"
    # The caption is read even with no model to read it, and says so.
    assert row["trace"]["brief"]["read_by"] == "fallback"
    assert row["trace"]["brief"]["speech_act"] == "new_documents"
    # Reserved for the stage that will fill it, so the shape is stable.
    assert row["trace"]["plan"] is None


async def test_a_photo_without_a_caption_has_no_brief(settings, telegram):
    pipeline = build(telegram, settings, FakeClassifier(make_result()))

    await handle(pipeline, with_photo=True, message_id=13)

    (row,) = rows(settings)
    assert row["trace"]["brief"] is None


async def test_a_filed_expense_records_the_match_and_the_row(settings, telegram):
    pipeline = build(telegram, settings, FakeClassifier(make_result()))

    await handle(pipeline, with_photo=True, message_id=10)

    (row,) = [r for r in rows(settings) if r["action"] == "created expense"]
    recorded = steps(row)
    assert recorded["classifier"] == "expense"
    assert recorded["reconcile"] == "complies"
    assert row["trace"]["reconcile"]["standing"] == "complies"
    assert recorded["match"] == "new"
    assert recorded["file"] == "new row"


async def test_plain_chatter_is_traced_as_chatter_and_costs_nothing(settings, telegram):
    pipeline = build(telegram, settings, FakeClassifier())

    await handle(pipeline, text="lunch anyone?", message_id=11)

    (row,) = rows(settings)
    assert row["action"] == "ignored"
    assert row["trace"]["route"] == "chatter"
    assert row["trace"]["brief"]["read_by"] == "prefilter"
    assert row["cost_usd"] == 0


async def test_a_bot_said_line_has_no_trace(settings, telegram):
    classifier = FakeClassifier(
        make_result(kind=MessageKind.INCONCLUSIVE, note="unreadable", expense=None)
    )
    pipeline = build(telegram, settings, classifier)

    await handle(pipeline, with_photo=True, message_id=12)

    (said,) = [r for r in rows(settings) if r["action"] == "bot_said"]
    assert said["trace"] is None


async def test_the_trace_does_not_leak_into_the_next_message(settings, telegram):
    pipeline = build(telegram, settings, FakeClassifier(make_result()))

    await handle(pipeline, with_photo=True, message_id=20)
    assert trace.current() is None
    await handle(pipeline, text="thanks", message_id=21)

    second = [r for r in rows(settings) if r["message_id"] == 21][0]
    assert second["trace"]["message_id"] == 21
    assert "classifier" not in steps(second)


async def test_each_message_logs_a_one_line_summary(settings, telegram, caplog):
    pipeline = build(telegram, settings, FakeClassifier(make_result(confidence=0.4)))

    with caplog.at_level(logging.INFO, logger="hari_lari_expense_tracking.pipeline"):
        await handle(pipeline, with_photo=True, message_id=30)

    (line,) = [r.getMessage() for r in caplog.records if "message 30" in r.getMessage()]
    assert "route=photo" in line
    assert "reconcile=conflict" in line
    assert line.endswith("outcome=asked human")


def test_noting_outside_a_trace_does_nothing():
    trace.note("anything", "at all")  # must not raise
    trace.route("photo")


def test_an_overlong_trace_keeps_its_ends_and_fits_a_cell():
    with trace.tracing(1, 2) as decisions:
        for index in range(500):
            trace.note(f"step{index}", "ok", blob="x" * 1000)
        snapshot = decisions.snapshot("ignored", "y" * 5000)

    text = json.dumps(snapshot, ensure_ascii=False)
    assert len(text) <= trace.MAX_TRACE_CHARS
    names = [entry["step"] for entry in snapshot["steps"]]
    assert names[0] == "step0"
    assert names[-1] == "step499"
    assert len(snapshot["outcome"]["detail"]) <= trace.MAX_DETAIL_CHARS


def test_snapshotting_does_not_alter_the_trace_itself():
    with trace.tracing(1, 2) as decisions:
        for index in range(300):
            trace.note(f"step{index}", "ok", blob="x" * 1000)
        decisions.snapshot("ignored", "")
        assert len(decisions.steps) == 300
