# Hari Lari expense tracking

Expenses at Hari Lari get documented the way they actually happen: someone in the team
photographs a bill or a bank transfer receipt and drops it into our Telegram group. This
service watches that group, decides whether a message documents an expense, reads the
fields off the photo, and writes one row per expense into our Google Sheet.

The design question that shapes everything here is that **a bill and its transfer receipt
are two documents describing one expense**. They arrive as separate messages, sometimes
days apart, and their amounts do not always agree: one transfer can settle two bills, one
bill can be paid in instalments, and amounts get rounded. So the row is the expense and the
photos are its evidence. A second photo for an expense we already know about enriches the
existing row instead of creating a competing one.

## How a message travels

1. A message arrives in the Telegram group and Telegram posts it to our webhook.
2. We reject anything whose secret-token header does not match, then record the Telegram
   `message_id` in the message log. **A `message_id` we have already seen stops here**,
   which makes Telegram's webhook retries harmless.
3. Messages without a photo stop here too, unless they start with `/expense`. Ordinary
   chatter therefore costs nothing.
4. The photo and caption go to the classifier, which answers in a strict JSON schema:
   is this an expense, is it a bill or a transfer receipt, and what are the fields.
5. We look for an existing expense this document belongs to. A transfer receipt matches on
   its transaction id; a bill matches on date, amount and recipient.
6. We either create a row, enrich a row, or ask a human. Every outcome is written to the
   message log with the tokens it consumed.

Anything the classifier is unsure about, and any possible duplicate it cannot settle,
becomes a direct message asking for a decision rather than a guess written to the sheet.

## Status

Messages arrive, get triaged, and get classified: a photo is read, the fields come back in
a schema the code can trust, and anything uncertain becomes a direct message asking for a
decision. The Sheets writer and the bill-to-transfer matching are not written yet, so a
confident expense currently ends at `awaiting sheet` with its fields in the message log.

## Setup

You need [uv](https://docs.astral.sh/uv/). It installs Python 3.13 and all dependencies:

```bash
uv sync
cp .env.example .env   # then fill in the bot token
```

### The Telegram setting that decides whether any of this works

Telegram bots run with **privacy mode on by default**, and in that mode a bot in a group
receives only commands addressed to it, replies to its own messages, and service messages.
Ordinary photos are never delivered, so the bot would see nothing at all.

In [@BotFather](https://t.me/botfather), send `/setprivacy`, pick the bot, and choose
**Disable**. Do this *before* adding the bot to the group: the setting is applied when the
bot joins, so a group it is already in keeps the old behaviour until you remove and re-add
it. Confirm with `getMe`, where `can_read_all_group_messages` must be `true`:

```bash
curl -s "https://api.telegram.org/bot$TELEGRAM_BOT_TOKEN/getMe"
```

The bot also cannot start a conversation with you. Send it `/start` in a private chat once,
so it is allowed to message you about expenses it is unsure about.

## Running it

Telegram only delivers to a public HTTPS URL, which a laptop does not have. Rather than
run a tunnel, development uses long polling over the same pipeline and the same updates:

```bash
uv run expense-bot whoami   # token, privacy mode and webhook state
uv run expense-bot poll     # watch the group, no public URL needed
```

With `TELEGRAM_GROUP_CHAT_ID` still blank, `poll` watches every chat and prints the chat id
of whatever arrives, which is how you find the group's id. Fill it in afterwards so other
chats are ignored. Every photo is saved to `data/photos/` and every message, expense or
not, is appended to `data/message_log.jsonl`.

Once deployed, point Telegram at the service and polling stops being available — Telegram
will not do both:

```bash
uv run expense-bot set-webhook https://<your-cloud-run-host>/telegram/webhook
uv run expense-bot delete-webhook   # to go back to polling
```

To work on the classifier, run it straight against image files, with no Telegram involved.
This prints the verdict and what the call cost side by side, which is the only honest way
to weigh accuracy against price:

```bash
uv run expense-bot classify data/photos/*.jpg
uv run expense-bot classify a-bill.jpg --model gpt-6.1-terra --caption "semen"
uv run expense-bot costs    # what the message log says we have spent so far
```

## The classifier

The reply comes back through OpenAI structured outputs, so the schema in `schema.py`
constrains what the model may answer rather than politely asking it to: a reply that is not
a valid `Classification` cannot come back, and a sub-category that does not belong under
its top-level category is rejected before it reaches the sheet.

Three rules in `prompt.py` exist because of specific ways this goes wrong on Indonesian
documents, and each has a test pinning it down:

- **Thousands separators are dots.** `Rp 102.500` is a hundred and two thousand five
  hundred rupiah, not a hundred and two. Misreading it is a thousand-fold error, which
  makes it the most expensive mistake available. The local shorthand `10j` for ten million
  is covered too.
- **Dates are day-first.** `04/11/2026` is 4 November, and month names may be Indonesian.
- **A transfer receipt names both parties.** `Penerima` is the payee and `Pengirim` is us,
  so the labels decide who goes in `recipient`. Names truncated by the bank app are copied
  as printed rather than completed, because that is what the sheet already holds.

When the model cannot tell, it is told to answer `inconclusive` rather than guess, and
anything below `CONFIDENCE_THRESHOLD` becomes a question instead of a row. A person
glancing at a photo is cheap; a wrong expense in the books is not.

### Model and cost

The default is `gpt-6-luna` at $0.10 per million input tokens and $0.50 per million output,
which makes a photo cost well under a tenth of a cent and leaves room to raise
`OPENAI_REASONING_EFFORT` if accuracy needs it. `OPENAI_MODEL` switches models and
`pricing.py` holds the rates, so `expense-bot costs` reports real money rather than an
estimate. Note that `gpt-5-mini` is deprecated and retires on 2026-12-11.

Reasoning tokens are the thing to watch: they bill at the output rate and never appear in
the answer, so a model left at a high reasoning effort can cost many times what the visible
output suggests. Every call's token counts land in the message log for exactly this reason.

## The sheet

One row per expense in `Expenses`:

| Column               | Type                                            | Written by                           |
| -------------------- | ----------------------------------------------- | ------------------------------------ |
| `expense_id`         | text                                            | us, the key the evidence hangs off   |
| `expense_date`       | date                                            | classifier, from the document        |
| `category_1`         | Construction, Operations, Marketing, Rent, Other | classifier                          |
| `category_2`         | controlled vocabulary, see `categories.py`      | classifier                           |
| `description`        | text                                            | classifier                           |
| `recipient`          | text, canonicalised                             | classifier plus `recipient_aliases`  |
| `amount_k_idr`       | integer, rounded up                             | us, from the exact rupiah            |
| `amount_idr_exact`   | integer                                         | classifier, as printed               |
| `currency`           | IDR, EUR, USD                                   | classifier                           |
| `original_amount`    | number, only when not IDR                       | classifier                           |
| `payment_method`     | Bank Transfer, Cash, Card, E-Wallet, Unknown     | classifier                          |
| `doc_status`         | bill only, transfer only, bill and transfer     | us                                   |
| `transfer_txn_id`    | text                                            | classifier, the duplicate key        |
| `bill_photo_url`     | Drive link                                      | us                                   |
| `transfer_photo_url` | Drive link                                      | us                                   |
| `review_status`      | auto confirmed, needs review, human confirmed, rejected | us                           |
| `comment`            | text                                            | whoever needs to say something       |

`amount_k_idr` keeps the unit the sheet has always used, and always rounds **up** to the
next thousand, so 102,500 IDR becomes 103. The classifier reads the exact rupiah off the
document and `round_up_to_k_idr` does the division, because asking a language model to do
arithmetic is a needless source of error. `amount_idr_exact` keeps the real figure so the
rounding stays auditable.

Totals are in IDR only. There is no currency conversion anywhere in this service: a
document in another currency, like the GoDaddy invoice in the existing history, is recorded
with what it says and sent for review, because inventing an exchange rate would quietly
move the totals.

A second sheet, `MessageLog`, holds one row per message received, including the ones judged
not to be expenses: the Telegram ids, the sender, the verdict, the confidence, which expense
it was matched to, what we did, and the tokens and cost the call consumed. It is the audit
trail, it is what makes retries idempotent, and it is the only way to replay history against
an improved prompt instead of guessing whether a change helped.

The existing `Injections` and `Uncertainties` sheets are left alone.

### Categories

The first 437 rows used 41 free-text sub-categories, with real synonyms (`Salary`,
`Staff Salary` and `Payroll / Salary`), typos (`Space FIt Out`), placeholders (`??`), and
descriptions that leaked into the category column (`Domain www.harilari.com for two years
(37.38 EUR)`). `categories.py` consolidates these into a controlled vocabulary, constrains
which sub-category may appear under which top-level category, and maps every old value onto
a current one so the history can be migrated and the classifier scored against it.

### Recipients

Bank transfer screenshots truncate recipient names at 24 characters, which is why the sheet
holds `Recipient Two Example Aaa` and `Recipient One Example Aa` — both exactly 24 — and the
same person once as `Recipient One Example Ab`. Recipients are therefore matched on a
normalised prefix rather than on equality, with `config/recipient_aliases.csv` mapping
variants onto one canonical name.

## Cost

At five to ten expenses a day, with about two photos each, this is a few dollars a month.
The input side is naturally capped because every call is one image and a fixed prompt, and
the output side is capped because the response must fit the JSON schema.

The one real cost risk is that GPT-5 is a reasoning model and reasoning tokens bill as
output. Left at default effort a single call can emit thousands of them and cost more than
the entire budget, so `reasoning_effort` is pinned low and every call's token count is
written to `MessageLog` to be checked against our ceiling of $0.02 per expense.

## Development

```bash
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

## License

[MIT](LICENSE)
