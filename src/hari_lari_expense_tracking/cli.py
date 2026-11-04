"""Commands for setting the bot up and for watching it work locally.

`poll` exists because Telegram will only deliver to a public HTTPS URL, which a
laptop does not have. Polling runs the same pipeline over the same updates with
no tunnel, so development needs no deployment. Production uses the webhook.
Never both at once: Telegram refuses to poll while a webhook is set.
"""

import argparse
import asyncio
import logging
import sys

from .config import Settings, get_settings
from .pipeline import ExpensePipeline
from .store import JsonlMessageLog
from .telegram import TelegramClient


def _configure_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s  %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )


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


async def _poll(settings: Settings) -> int:
    """Long-poll for updates and run each one through the pipeline."""
    async with TelegramClient(settings.telegram_bot_token) as telegram:
        info = await telegram.get_webhook_info()
        if info.get("url"):
            print(f"A webhook is set ({info['url']}), so polling would conflict with it.")
            print("Run `expense-bot delete-webhook` first.")
            return 1

        message_log = JsonlMessageLog(settings.message_log_path)
        pipeline = ExpensePipeline(telegram, message_log, settings)
        watching = settings.telegram_group_chat_id or "every chat (no group id set yet)"
        print(f"Polling. Watching: {watching}. Photos go to {settings.photo_dir}/")
        print("Send something to the group; Ctrl-C to stop.")

        offset: int | None = None
        while True:
            for update in await telegram.get_updates(offset=offset):
                offset = update.update_id + 1
                message = update.effective_message
                where = f"chat {message.chat.id}" if message else "?"
                who = message.sender.label if message and message.sender else "?"
                try:
                    outcome = await pipeline.handle(update)
                except Exception as exc:  # noqa: BLE001 - keep polling through failures
                    print(f"  {where} from {who}: FAILED {exc}")
                    continue
                print(f"  {where} from {who}: {outcome}")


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
    commands.add_parser("poll", help="watch the group locally, without a public URL")
    set_webhook = commands.add_parser("set-webhook", help="point Telegram at a deployed URL")
    set_webhook.add_argument("url", help="https://<host>/telegram/webhook")
    commands.add_parser("delete-webhook", help="stop webhook delivery, re-enable polling")

    args = parser.parse_args(argv)
    _configure_logging(args.verbose)
    settings = get_settings()

    handlers = {
        "whoami": lambda: _whoami(settings),
        "poll": lambda: _poll(settings),
        "set-webhook": lambda: _set_webhook(settings, args.url),
        "delete-webhook": lambda: _delete_webhook(settings),
    }
    try:
        return asyncio.run(handlers[args.command]())
    except KeyboardInterrupt:
        print("\nStopped.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
