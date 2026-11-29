"""Commands for setting the bot up and for watching it work locally.

`poll` exists because Telegram will only deliver to a public HTTPS URL, which a
laptop does not have. Polling runs the same pipeline over the same updates with
no tunnel, so development needs no deployment. Production uses the webhook.
Never both at once: Telegram refuses to poll while a webhook is set.
"""

import argparse
import asyncio
import json
import logging
import re
import sys
from collections.abc import Sequence
from pathlib import Path

from .audit import audit, summarise
from .classifier import build_classifier
from .config import Settings, get_settings
from .pipeline import ExpensePipeline
from .pricing import MODEL_RATES
from .promotion import PromotionRefused, apply_promotion, plan_promotion
from .review import clean_spreadsheet
from .sheets import (
    EXPENSE_COLUMNS,
    EXPENSES_TAB,
    MESSAGE_LOG_TAB,
    SheetsWorkbook,
    build_stores,
    service_account_email,
)
from .telegram import Message, TelegramClient, Update, supports_permalinks
from .understand import build_understander


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s  %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    # httpx logs every request URL, and the bot token is part of the Telegram URL.
    logging.getLogger("httpx").setLevel(logging.WARNING)


async def _whoami(settings: Settings) -> int:
    async with TelegramClient(settings.telegram_bot_token) as telegram:
        me = await telegram.get_me()
        reads_all = me.get("can_read_all_group_messages", False)
        print(f"bot          : @{me.get('username')} ({me.get('first_name')})")
        print(f"id           : {me.get('id')}")
        print(f"reads groups : {reads_all}")
        if not reads_all:
            print()
            print("Privacy mode is still on, so the bot will not see photos in the group.")
            print("In @BotFather: /setprivacy -> pick the bot -> Disable.")
            print("Then remove the bot from the group and add it again: the setting is")
            print("only applied when the bot joins.")
            return 1
        info = await telegram.get_webhook_info()
        print(f"webhook      : {info.get('url') or '(none, polling is available)'}")
        if info.get("last_error_message"):
            print(f"last error   : {info['last_error_message']}")
    return 0


def _describe_chat(message: Message | None) -> str:
    """The id plus the title, because the id alone is how you pick the wrong group."""
    if message is None:
        return "?"
    title = message.chat.title or message.chat.type
    return f"chat {message.chat.id} ({title})" if title else f"chat {message.chat.id}"


async def _poll(settings: Settings, local: bool) -> int:
    """Long-poll for updates and run each one through the pipeline."""
    async with TelegramClient(settings.telegram_bot_token) as telegram:
        info = await telegram.get_webhook_info()
        if info.get("url"):
            print(f"A webhook is set ({info['url']}), so polling would conflict with it.")
            print("Run `expense-bot delete-webhook` first.")
            return 1

        message_log, expenses = build_stores(settings, local=local)
        pipeline = ExpensePipeline(
            telegram,
            message_log,
            settings,
            classifier=build_classifier(settings),
            expenses=expenses,
            understander=build_understander(settings),
        )
        watching = settings.telegram_group_chat_id or "every chat (no group id set yet)"
        kept = f"go to {settings.photo_dir}/" if settings.keep_photos else "are not kept on disk"
        print(f"Polling. Watching: {watching}. Photos {kept}.")
        # Said before the first message rather than after, because by then a
        # row is already in the spreadsheet.
        if local or not settings.has_sheet:
            print(f"Expenses go to {settings.expenses_path}. The spreadsheet is untouched.")
        else:
            print(f"Expenses go to the SPREADSHEET, tab {EXPENSES_TAB}. Use --local to test.")
        print("Send something to the group; Ctrl-C to stop.")

        offset: int | None = None
        announced: set[int] = set()
        while True:
            for update in await _updates_despite_the_network(telegram, offset):
                offset = update.update_id + 1
                message = update.effective_message
                where = _describe_chat(message)
                who = message.sender.label if message and message.sender else "?"
                try:
                    outcome = await pipeline.handle(update)
                except Exception as exc:  # noqa: BLE001 - keep polling through failures
                    print(f"  {where} from {who}: FAILED {exc}")
                    continue
                print(f"  {where} from {who}: {outcome}")
                if message is not None:
                    _announce_chat(settings, message, announced)
            # What the scheduler does for the webhook: a quiet group still has
            # its questions chased.
            try:
                await pipeline.tick()
            except Exception as exc:  # noqa: BLE001 - keep polling through failures
                print(f"  chasing the open questions failed: {exc}")


async def _updates_despite_the_network(
    telegram: TelegramClient, offset: int | None, waits: Sequence[float] = (1, 2, 5, 10, 30)
) -> list[Update]:
    """Whatever is waiting, once the network agrees to say.

    A dropped long poll used to end the run. The loop caught failures from
    handling a message but not from the call that fetches them, which is the
    one call that reaches the network on every pass, so an hour of watching
    could be ended by a few seconds of bad wifi -- and the bot looked to the
    group exactly as it looks when there is simply nothing to do.

    Waits a little longer after each failure, then keeps trying at that
    interval. Giving up is not better than waiting: Telegram holds an
    unconsumed update for a day, so the receipt sent during the outage is
    still there whenever the connection comes back.
    """
    attempt = 0
    while True:
        try:
            return await telegram.get_updates(offset=offset)
        except Exception as exc:  # noqa: BLE001 - the network is not a reason to stop
            wait = waits[min(attempt, len(waits) - 1)]
            print(f"  cannot reach Telegram ({type(exc).__name__}), trying again in {wait:g}s")
            attempt += 1
            await asyncio.sleep(wait)


def _announce_chat(settings: Settings, message: Message, announced: set[int]) -> None:
    """Spell out the .env line for a chat id that is not configured yet.

    Both ids can only be learned by receiving a message, so the moment one
    arrives is the moment to say what to do with it.
    """
    # A migration announces two chats at once, and this chat is the one being
    # abandoned half the time. Only the replacement is worth pasting anywhere.
    migration = message.migration
    chat_id = migration[1] if migration else message.chat.id
    if chat_id in announced:
        return
    announced.add(chat_id)
    if migration:
        announced.add(migration[0])
    if message.chat.type == "private":
        if settings.telegram_owner_chat_id is None:
            print(f"      -> put TELEGRAM_OWNER_CHAT_ID={chat_id} in .env")
    elif settings.telegram_group_chat_id is None:
        title = message.chat.title or "this group"
        print(f"      -> {title}: put TELEGRAM_GROUP_CHAT_ID={chat_id} in .env")


async def _classify(settings: Settings, paths: list[str], caption: str, model: str | None) -> int:
    """Run image files through the classifier without involving Telegram.

    This is how a real bill becomes a test case: the verdict and its cost are
    printed side by side, so accuracy and price can be judged together.
    """
    if model:
        settings = settings.model_copy(update={"openai_model": model})
    classifier = build_classifier(settings)
    if classifier is None:
        print("Set OPENAI_API_KEY in .env first.")
        return 1

    print(f"model: {settings.openai_model}  reasoning: {settings.openai_reasoning_effort}")
    total = 0.0
    failures = 0
    for raw in paths:
        path = Path(raw)
        print(f"\n{'=' * 70}\n{path.name}")
        try:
            result = await classifier(path.read_bytes(), caption)
        except Exception as exc:  # noqa: BLE001 - report and move to the next file
            print(f"  FAILED: {exc}")
            failures += 1
            continue
        verdict = result.classification
        total += result.usage.cost_usd
        print(f"  verdict    : {verdict.kind.value} ({verdict.document_type.value})")
        print(f"  confidence : {verdict.confidence:.2f}")
        print(f"  note       : {verdict.note}")
        if verdict.expense is not None:
            expense = verdict.expense
            print(f"  date       : {expense.document_date}")
            print(f"  amount     : {expense.amount:,.0f} {expense.currency.value}")
            if expense.amount_idr is not None:
                from .schema import round_up_to_k_idr

                print(f"  k IDR      : {round_up_to_k_idr(expense.amount_idr)}")
            print(f"  paid to    : {expense.recipient}")
            print(f"  category   : {expense.category_1.value} / {expense.category_2.value}")
            print(f"  for        : {expense.description}")
            print(f"  txn id     : {expense.transfer_txn_id}")
        print(f"  cost       : {result.usage.summary()}")

    if len(paths) > 1:
        print(f"\n{'=' * 70}")
        print(f"{len(paths)} images, {failures} failed, ${total:.5f} total")
        print(f"${total / len(paths):.5f} per image, so ${total / len(paths) * 2:.5f} per")
        print("expense if each one arrives as a bill and a transfer receipt.")
    return 1 if failures else 0


def _costs(settings: Settings) -> int:
    """Add up what the message log says we have spent."""
    path = settings.message_log_path
    if not path.exists():
        print(f"No message log at {path} yet.")
        return 0

    by_action: dict[str, int] = {}
    by_model: dict[str, list[float]] = {}
    total = 0.0
    classified = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        by_action[row["action"]] = by_action.get(row["action"], 0) + 1
        cost = row.get("cost_usd") or 0.0
        total += cost
        if row.get("model"):
            by_model.setdefault(row["model"], []).append(cost)
            classified += 1

    print(f"messages : {sum(by_action.values())}")
    for action, count in sorted(by_action.items(), key=lambda item: -item[1]):
        print(f"  {count:5d}  {action}")
    print(f"\nclassified : {classified}")
    for model, costs in by_model.items():
        rated = "" if model in MODEL_RATES else "  (no published rate, counted as $0)"
        print(f"  {model}: {len(costs)} calls, ${sum(costs):.5f}{rated}")
    if classified:
        print(f"\ntotal ${total:.5f}, ${total / classified:.5f} per classified message")
        print(f"about ${total / classified * 2:.5f} per expense at two photos each")
    return 0


def _config(settings: Settings) -> int:
    """Say what is configured, what is missing, and what to do about it.

    A blank value in .env and a value that is simply absent look identical from
    the outside, and both silently degrade rather than fail, so there has to be
    one place that reports the truth.
    """

    def show(label: str, value: object, missing_hint: str = "") -> bool:
        if value in (None, "", 0):
            print(f"  {label:<20} MISSING    {missing_hint}")
            return False
        print(f"  {label:<20} {value}")
        return True

    print("Telegram")
    token = settings.telegram_bot_token
    show("bot token", f"set, {len(token)} chars" if token else "", "from @BotFather")
    show(
        "webhook secret",
        "set" if settings.telegram_webhook_secret else "",
        "only needed once deployed",
    )
    group = settings.telegram_group_chat_id
    show("group chat id", group, "run `poll` and send a message; the id is printed")
    if group is not None and not supports_permalinks(group):
        print(
            f"  {'':<20} ^ a basic group, so expenses get no link back to their\n"
            f"  {'':<20}   photo. Converting it to a supergroup creates those\n"
            f"  {'':<20}   links, and changes this id, so do it before expenses\n"
            f"  {'':<20}   pile up."
        )
    show(
        "owner chat id",
        settings.telegram_owner_chat_id,
        "send the bot /start in a private chat, then `poll` prints it",
    )

    print("\nClassifier")
    has_key = show(
        "api key",
        "set" if settings.openai_api_key else "",
        "photos are stored but not read",
    )
    rates = MODEL_RATES.get(settings.openai_model)
    priced = f"${rates.input:g}/M in, ${rates.output:g}/M out" if rates else "no published rate"
    print(f"  {'model':<20} {settings.openai_model}  ({priced})")
    print(f"  {'reasoning effort':<20} {settings.openai_reasoning_effort}")
    print(f"  {'confidence threshold':<20} {settings.confidence_threshold}")

    print("\nSpreadsheet")
    show("sheet id", settings.google_sheet_id, "from the spreadsheet URL")
    if settings.google_service_account_json:
        print(f"  {'credentials':<20} set from GOOGLE_SERVICE_ACCOUNT_JSON")
    else:
        show(
            "credentials",
            (
                str(settings.google_service_account_file)
                if settings.google_service_account_file.exists()
                else ""
            ),
            f"no file at {settings.google_service_account_file} (the .env line is a path)",
        )
    email = service_account_email(settings)
    if email:
        print(f"  {'share sheet with':<20} {email}")

    print()
    if settings.has_sheet:
        print(f"Expenses go to the spreadsheet, tabs {EXPENSES_TAB} and {MESSAGE_LOG_TAB}.")
    else:
        print(f"Expenses go to {settings.expenses_path} until the spreadsheet is reachable.")
    if not has_key:
        print("Photos are stored but not classified until OPENAI_API_KEY is set.")
    return 0


async def _label_history(settings: Settings, apply: bool) -> int:
    """Name the rows kept by hand, so no blank cell has to mean anything.

    Writes nothing but the Expense ID column, and nothing where it is already
    filled, so a run is safe to repeat and safe to interrupt.
    """
    if not settings.has_sheet:
        print("No spreadsheet is configured, so there is no history to label.")
        return 1

    workbook = SheetsWorkbook.open(settings)
    labelled = await asyncio.to_thread(workbook.label_history, not apply)
    if not labelled:
        print(f"Every row in {EXPENSES_TAB} already has an id.")
        return 0

    print(f"{'Labelled' if apply else 'Would label'} {len(labelled)} rows in {EXPENSES_TAB}:")
    for row, identifier in labelled[:3]:
        print(f"  row {row}: {identifier}")
    if len(labelled) > 6:
        print("  ...")
    for row, identifier in labelled[-3:]:
        print(f"  row {row}: {identifier}")
    if not apply:
        print("\nNothing was written. Run with --apply to write the ids.")
    return 0


async def _promote(settings: Settings, source_id: str, target_id: str, apply: bool) -> int:
    """Copy the bot's rows and the whole message log from one sheet to another.

    Both sheets are named on the command line rather than taken from .env,
    because the one in .env is whichever the bot is pointed at today, and
    getting the direction of this wrong writes into the wrong books.
    """
    if source_id.strip() == target_id.strip():
        print("The source and the target are the same spreadsheet.")
        return 1
    email = service_account_email(settings)
    if email is None:
        print(f"No usable credentials. Expected {settings.google_service_account_file}")
        print("or GOOGLE_SERVICE_ACCOUNT_JSON in the environment.")
        return 1

    try:
        source = await asyncio.to_thread(SheetsWorkbook.open, settings, source_id)
        target = await asyncio.to_thread(SheetsWorkbook.open, settings, target_id)
        source_title = await asyncio.to_thread(lambda: source.title)
        target_title = await asyncio.to_thread(lambda: target.title)
    except Exception as exc:
        print(f"Could not open both spreadsheets: {type(exc).__name__}: {exc}")
        print(f"Each must be shared with {email} as an Editor.")
        return 1
    print(f"from : {source_title}  ({source_id})")
    print(f"into : {target_title}  ({target_id})\n")

    try:
        promotion = await asyncio.to_thread(plan_promotion, source, target)
    except PromotionRefused as refusal:
        print(f"Refusing to promote: {refusal}")
        print("\nNothing was written.")
        return 1

    expenses = promotion.expenses
    total = sum(expense.amount_k_idr for expense in expenses)
    if expenses:
        end = promotion.expense_start + len(expenses) - 1
        print(
            f"{EXPENSES_TAB}: {len(expenses)} rows dated {promotion.first_date} to "
            f"{promotion.last_date}, {total:,} k IDR, to rows {promotion.expense_start}-{end}"
        )
    else:
        print(f"{EXPENSES_TAB}: no rows of the bot's in the source")
    if promotion.left_behind:
        print(f"  {promotion.left_behind} source rows not written by the bot stay where they are")
    if promotion.log_values:
        end = promotion.log_start + len(promotion.log_values) - 1
        print(
            f"{MESSAGE_LOG_TAB}: {len(promotion.log_values)} rows about {promotion.messages} "
            f"messages, to rows {promotion.log_start}-{end}"
        )
        # Anything the bot logs in the source after this is not in the copy.
        print(f"  latest logged in the source: {promotion.latest_received}")

    print()
    for expense in expenses:
        print(
            f"  {expense.expense_id}  {str(expense.expense_date or 'undated'):<10} "
            f"{expense.amount_k_idr:>7,} k  {expense.vendor[:28]:<28}  {expense.description[:40]}"
        )

    if promotion.overlapping:
        print(
            f"\nWARNING: the target already has {len(promotion.overlapping)} rows dated on or "
            f"after {promotion.first_date}. Check none is the same spending as a row above:"
        )
        for row, identifier, when, amount, recipient in promotion.overlapping:
            print(f"  row {row}: {identifier or '(no id)'}  {when}  {amount} k  {recipient}")

    if not apply:
        print("\nNothing was written. Run with --apply to back up the target and write these.")
        return 0
    if not expenses and not promotion.log_values:
        print("\nNothing to write.")
        return 0

    label = re.sub(r"[^a-z0-9]+", "-", target_title.casefold()).strip("-") or "target"
    try:
        promoted = await asyncio.to_thread(
            apply_promotion, target, promotion, settings.data_dir / "backups", label
        )
    except PromotionRefused as refusal:
        print(f"\nStopped: {refusal}")
        return 1
    print(f"\nbackup : {promoted.backup_path}")
    if promoted.expense_rows:
        first, last = promoted.expense_rows
        print(f"wrote  : {EXPENSES_TAB} rows {first}-{last}, ids read back and matching")
    if promoted.log_rows:
        first, last = promoted.log_rows
        print(f"wrote  : {MESSAGE_LOG_TAB} rows {first}-{last}")
    print("\nNext: run `expense-bot audit` against the target.")
    return 0


async def _audit(settings: Settings, local: bool) -> int:
    """Read the finished books and say what looks wrong.

    Matching decides one photo at a time, with only what it knows then. This
    looks at the rows together, where an expense entered twice is plain, and it
    does not need to be right: it raises suspicions for a person to settle.
    """
    if local or not settings.has_sheet:
        _, expenses = build_stores(settings, local=True)
        rows = await expenses.load_expenses()
        where = str(settings.expenses_path)
    else:
        # Straight off the workbook rather than through the store, because the
        # store hides the hand-kept history from matching on purpose and this
        # wants to see it.
        workbook = SheetsWorkbook.open(settings)
        rows = await asyncio.to_thread(workbook.read_all_expenses)
        where = f"tab {EXPENSES_TAB}"

    print(f"Read {len(rows)} rows from {where}.\n")
    print(summarise(audit(rows), rows))
    return 0


async def _replay(
    targets: list[str], live: bool, quiet: bool, corpus: str, live_briefs: bool = False
) -> int:
    """Play recorded conversations through the pipeline offline and check them.

    Nothing is written and nothing is sent: the books and the log are in
    memory and Telegram is a stand-in. Exits 1 if any case fails that was not
    announced as failing, so it can gate a change.
    """
    from . import replay

    try:
        paths = replay.find_cases(targets, Path(corpus))
    except FileNotFoundError as error:
        print(error)
        return 1
    if not paths:
        print(f"No cases in {corpus}/. See the top of replay.py for the file format.")
        return 1

    live_settings = get_settings() if live or live_briefs else None
    tally: dict[str, int] = {}
    cost = 0.0
    for path in paths:
        try:
            case = replay.load_case(path)
        except Exception as error:  # noqa: BLE001 - one broken file must not hide the rest
            print(f"{path}: cannot read the case: {error}")
            tally["FAIL"] = tally.get("FAIL", 0) + 1
            continue
        result = await replay.run_case(
            case, live_settings=live_settings, live_briefs=live_briefs and not live
        )
        problems = replay.check(result)
        status = replay.verdict(case, problems)
        tally[status] = tally.get(status, 0) + 1
        cost += result.cost_usd
        print(replay.report(result, problems, verbose=not quiet))
        note = f"  (expected to fail until {case.known_failing})" if case.known_failing else ""
        print(f"=> {status}{note}\n")

    print(", ".join(f"{count} {name}" for name, count in sorted(tally.items())))
    if live or live_briefs:
        print(f"model cost ${cost:.5f}")
    if tally.get("XPASS"):
        print("XPASS: a case announced as failing now passes; remove its known_failing.")
    return 1 if tally.get("FAIL") else 0


def _clean(settings: Settings, apply: bool) -> int:
    """Tidy the categories and recipients the history was kept with.

    Reads the spreadsheet as it stands now, writes those values to a backup
    file, and produces a workbook with every change marked. The spreadsheet
    itself is only touched with --apply, so the usual run is safe to repeat
    after the sheet has been edited by hand.
    """
    if not settings.has_sheet:
        print(f"No spreadsheet to clean: {settings.missing_for_sheet}")
        return 1

    try:
        workbook = SheetsWorkbook.open(settings)
        report, written = clean_spreadsheet(workbook.expense_tab, settings.data_dir, apply=apply)
    except Exception as exc:
        print(f"Could not clean the spreadsheet: {exc}")
        return 1

    print(f"rows read       : {len(report.rows)}")
    print(f"rows to change  : {len(report.changed)}")
    print(f"cells to change : {report.cells_changed}")
    print(f"backup          : {report.backup_path}")
    print(f"review copy     : {report.workbook_path}")

    if report.unresolved:
        print(f"\nstill not in the vocabulary ({len(report.unresolved)} rows, marked in orange):")
        for row in report.unresolved[:10]:
            print(
                f"  row {row.row_number}: {row.values.get('Expense Category1')}"
                f" / {row.values.get('Expense Category2')}"
            )

    if apply:
        print(f"\nWrote {written} cells back to the spreadsheet.")
    else:
        print("\nThe spreadsheet was not touched. Re-run with --apply to write these back.")
    return 0


def _init_sheet(settings: Settings) -> int:
    """Check the expense headers, create the message log, name the account.

    The expense tab was being kept by hand, so its columns are checked rather
    than created: a renamed header should stop the bot before it writes a row
    into the wrong place.
    """
    email = service_account_email(settings)
    print(f"service account : {email or 'could not read the credentials'}")
    if not settings.google_sheet_id:
        print("\nGOOGLE_SHEET_ID is not set. Take it from the spreadsheet URL:")
        print("  docs.google.com/spreadsheets/d/<this part>/edit")
        return 1
    if email is None:
        print(f"\nNo usable credentials. Expected {settings.google_service_account_file}")
        print("or GOOGLE_SERVICE_ACCOUNT_JSON in the environment.")
        return 1

    try:
        workbook = SheetsWorkbook.open(settings)
        created = workbook.ensure_tabs()
    except Exception as exc:
        print(f"\nCould not open the spreadsheet: {exc}")
        print(f"\nShare it with {email} as an Editor, then try again.")
        return 1

    print(f"expense tab     : {EXPENSES_TAB}, all {len(EXPENSE_COLUMNS)} columns present")
    if created:
        print(f"created tabs    : {', '.join(created)}")
    else:
        print(f"message log     : {MESSAGE_LOG_TAB} was already there")
    expenses = workbook._read_expenses()
    print(f"expenses on file: {len(expenses)}")
    print("\nThe existing tabs were not touched.")
    return 0


async def _set_webhook(settings: Settings, url: str) -> int:
    if not settings.telegram_webhook_secret:
        print("Refusing to set a webhook without TELEGRAM_WEBHOOK_SECRET.")
        print("Without it, anyone who finds the URL can post expenses into the sheet.")
        return 1
    async with TelegramClient(settings.telegram_bot_token) as telegram:
        await telegram.set_webhook(url, settings.telegram_webhook_secret)
        print(f"Webhook set to {url}")
    return 0


async def _delete_webhook(settings: Settings) -> int:
    async with TelegramClient(settings.telegram_bot_token) as telegram:
        await telegram.delete_webhook()
        print("Webhook deleted; polling is available again.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="expense-bot", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("whoami", help="check the token, privacy mode and webhook")
    poll = commands.add_parser("poll", help="watch the group locally, without a public URL")
    poll.add_argument(
        "--local",
        action="store_true",
        help="write expenses to data/ and leave the spreadsheet alone",
    )

    classify = commands.add_parser("classify", help="classify image files from disk")
    classify.add_argument("paths", nargs="+", help="image files, e.g. data/photos/*.jpg")
    classify.add_argument("--caption", default="", help="pretend the sender wrote this")
    classify.add_argument("--model", default=None, help="override OPENAI_MODEL for this run")

    commands.add_parser("costs", help="add up what the message log says we have spent")
    commands.add_parser("config", help="what is configured and what is missing")
    commands.add_parser("init-sheet", help="create the Expenses and MessageLog tabs")

    audit_books = commands.add_parser("audit", help="check the books for expenses entered twice")
    audit_books.add_argument(
        "--local", action="store_true", help="read data/expenses.jsonl instead of the spreadsheet"
    )

    label = commands.add_parser(
        "label-history", help="give the hand-kept rows expense ids of their own"
    )
    label.add_argument(
        "--apply",
        action="store_true",
        help="write the ids; without this, only says what it would do",
    )

    promote = commands.add_parser(
        "promote", help="copy the bot's rows and the message log from one sheet into another"
    )
    promote.add_argument("--source", required=True, help="the sheet id to copy from")
    promote.add_argument("--target", required=True, help="the sheet id to append to")
    promote.add_argument(
        "--apply",
        action="store_true",
        help="back up the target and write; without this, only says what it would do",
    )

    clean = commands.add_parser("clean", help="tidy the hand-kept categories and recipients")
    clean.add_argument(
        "--apply",
        action="store_true",
        help="write the corrections back; without it only the review copy is made",
    )

    replay_cases = commands.add_parser(
        "replay", help="run recorded conversations through the pipeline offline and check them"
    )
    replay_cases.add_argument(
        "cases", nargs="*", help="case files, directories, or names in corpus/ (default: all)"
    )
    replay_cases.add_argument(
        "--live",
        action="store_true",
        help="have the real model read the real photos (costs money), not the recorded readings",
    )
    replay_cases.add_argument(
        "--live-briefs",
        action="store_true",
        help="have the real model read the captions and answers; photos keep their readings",
    )
    replay_cases.add_argument("--quiet", "-q", action="store_true", help="results only")
    replay_cases.add_argument(
        "--corpus", default="corpus", help="where bare case names are looked up"
    )

    set_webhook = commands.add_parser("set-webhook", help="point Telegram at a deployed URL")
    set_webhook.add_argument("url", help="https://<host>/telegram/webhook")
    commands.add_parser("delete-webhook", help="stop webhook delivery, re-enable polling")

    args = parser.parse_args(argv)
    _configure_logging(args.verbose)
    if args.command == "replay":
        if not args.verbose:
            # The pipeline logs every decision, and a replay prints its own report;
            # a case that fails on purpose would otherwise bury it in tracebacks.
            logging.disable(logging.CRITICAL)
        try:
            return asyncio.run(
                _replay(args.cases, args.live, args.quiet, args.corpus, args.live_briefs)
            )
        except KeyboardInterrupt:
            print("\nStopped.")
            return 0
        finally:
            logging.disable(logging.NOTSET)
    settings = get_settings()

    if args.command == "costs":
        return _costs(settings)
    if args.command == "config":
        return _config(settings)
    if args.command == "init-sheet":
        return _init_sheet(settings)
    if args.command == "clean":
        return _clean(settings, args.apply)

    handlers = {
        "whoami": lambda: _whoami(settings),
        "poll": lambda: _poll(settings, args.local),
        "classify": lambda: _classify(settings, args.paths, args.caption, args.model),
        "set-webhook": lambda: _set_webhook(settings, args.url),
        "delete-webhook": lambda: _delete_webhook(settings),
        "audit": lambda: _audit(settings, args.local),
        "label-history": lambda: _label_history(settings, args.apply),
        "promote": lambda: _promote(settings, args.source, args.target, args.apply),
    }
    try:
        return asyncio.run(handlers[args.command]())
    except KeyboardInterrupt:
        print("\nStopped.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
