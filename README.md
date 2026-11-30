# Hari Lari expense tracking

**Turn photos of bills and bank transfers, posted in a Telegram group, into clean,
de-duplicated rows in a Google Sheet. No forms, no app to learn, and no data entry.**

## Summary

Small businesses rarely have an expense system. They have a chat group where staff post a
photo of every bill and every bank transfer, and someone re-types it all into a
spreadsheet at month end. That is slow, and it goes wrong in one predictable way: the same
expense gets counted twice, once from the bill and once from the payment that settled it.

This service closes that gap. It watches the group, reads each photo with a vision model,
and keeps the books up to date as the messages arrive:

- **Zero change for the team.** People keep doing what they already do: post a photo.
- **One row per expense, not per photo.** A bill and its transfer receipt, which arrive as
  separate messages and often days apart, are matched and merged into one row. One transfer
  that settles five bills is matched to those five rows rather than filed as a sixth
  expense for the full total.
- **It asks instead of guessing.** Anything uncertain (a low-confidence read, a possible
  duplicate, a payment that could belong to two bills) becomes a question in the group,
  answered in plain language such as "ok", "260k" or "half and half". Nothing doubtful
  is written to the books.
- **Auditable.** Every message, decision and model call is logged, including its token
  cost, so you can see why a row exists and what each expense cost to process. The model
  is a few dollars a month at five to ten expenses a day.
- **Runs on Cloud Run** as a small FastAPI service, or locally over Telegram long polling
  for development. It is Python 3.13, with no database beyond the Google Sheet itself.

**Scope.** This is a working production system built around one business: its sheet
layout, its expense categories and its Indonesian bank and receipt formats. The matching,
dialogue and safety machinery is general. Reusing it for another business means changing
`categories.py`, `prompt.py` and the column headers, not the pipeline.

## Contents

- [How it fits together](#how-it-fits-together) and [a worked example](#a-worked-example)
- [How a message travels](#how-a-message-travels), then [Matching a document to an expense](#matching-a-document-to-an-expense) and [Answering a question](#answering-a-question)
- [Setup](#setup), [Running it](#running-it) and [Deploying to Cloud Run](#deploying-to-cloud-run)
- [The sheet](#the-sheet), [Checking the books](#checking-the-books) and [Cost](#cost)
- [Development](#development)

## How it fits together

```mermaid
flowchart LR
    G["Telegram group<br/>photos and replies"] -->|webhook| W["FastAPI service<br/>(Cloud Run)"]
    W -->|enqueue by update id| Q["Cloud Tasks<br/>one at a time"]
    Q -->|/telegram/process| P["Pipeline"]
    P --> C["Vision model<br/>structured JSON"]
    C --> M["Matcher<br/>bill vs transfer"]
    M -->|new / enrich| S[("Google Sheet<br/>Expenses + MessageLog")]
    M -->|unsure| A["Question in the group"]
    A -->|answer| G
    T["Cloud Scheduler<br/>/tick"] -.->|reminders| P
```

| Piece | What it is | Where it lives |
| --- | --- | --- |
| Intake | Webhook, secret check, de-duplication by Telegram `message_id` | `app.py`, `intake.py` |
| Reading | Vision model returning a strict JSON schema | `classifier.py`, `prompt.py`, `schema.py` |
| Matching | Pairs a bill with its transfer, by transaction id, amount and date | `matching.py` |
| Dialogue | Asks, reads free-text answers, splits one payment into parts | `dialogue.py`, `answers.py`, `splitting.py` |
| Storage | Google Sheet as the database, plus an audit log tab | `sheets.py`, `store.py` |
| Safety nets | Audit command, promote command, chasing of unanswered questions | `audit.py`, `promotion.py`, `chasing.py` |

## A worked example

On Monday a staff member posts a photo of a fruit bill for 269,000 rupiah. The service
reads it and files a row with the bill attached and no payment yet. On Wednesday the owner
posts the bank transfer receipt that reimbursed that staff member. It names a person, not
the fruit shop, so names cannot be used to pair them. The service matches on **identical
amount, within three days** and **completes the existing row**. The result is one expense
with two photos behind it, not two rows. If two unpaid bills had the same amount and date,
it would not pick one: it would ask in the group which one the transfer settles.

## Glossary

Terms used below for readers coming from BI, software or automation:

- **Webhook / long polling**: two ways to receive Telegram messages. A webhook is Telegram
  calling your public URL. Long polling is your process asking Telegram repeatedly, which
  needs no public address and is what development uses.
- **Idempotent**: handling the same message twice has the same effect as handling it once.
  Telegram redelivers, so this is required.
- **Structured outputs**: the model is constrained to a JSON schema, so an invalid
  reply cannot come back at all.
- **Classifier**: here, the one model call that reads a photo and says whether it is an
  expense, whether it is a bill or a transfer, and what the fields are.
- **k IDR**: thousands of Indonesian rupiah, the unit the sheet has always used.
  102,500 IDR is `103`, always rounded up.
- **Cloud Run / Cloud Tasks / Cloud Scheduler**: Google Cloud's serverless container host,
  work queue, and cron.

## The core idea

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
3. A message without a photo is read as a possible answer to a question that is waiting.
   Ordinary chatter costs nothing beyond that reading, and a message *with* a photo is
   never an answer: a photograph is a new document whatever its caption says.
4. The photo and caption go to the classifier, which answers in a strict JSON schema:
   is this an expense, is it a bill or a transfer receipt, and what are the fields. When
   photos filed in the last few messages are still waiting for their other half, they are
   shown to it too, after the image, so that a bill and its transfer are categorised and
   described alike. That only makes the two readings agree; the amount, date and
   transaction id still come from this document alone, and whether the two belong together
   is decided in the next step.
5. We look for an existing expense this document belongs to. A transfer receipt matches on
   its transaction id; otherwise documents are matched on amount and date.
6. We either create a row, enrich a row, or ask a human. Every outcome is written to the
   message log with the tokens it consumed.

Anything the classifier is unsure about, and any possible duplicate it cannot settle,
becomes a direct message asking for a decision rather than a guess written to the sheet.

Telegram's `message_id` is what holds all of this together, and three are tracked. The
photo's own id keys the message log, makes a redelivery harmless, and is what the
spreadsheet row links back to. The id of the bot's question is recorded with it, so a reply
resolves to the receipt it was about — looked up against every question ever asked, not
just the ones still open, because a question put again supersedes the bubble a person may
still be replying to. And the answer's own id is logged with the question it settled, so
the chain from a row to the message that decided it can be read back as a field rather
than inferred.

Messages are handled strictly one at a time. Polling delivers them in order anyway, but
Cloud Run hands concurrent webhook deliveries to the same process, and every decision
starts by reading the rows and the open questions. Two running together would both read
the state before either wrote it and both conclude they were first, which is two rows for
one expense or the same question asked twice. A batch of photos arrives within seconds, so
this is the normal case rather than a rare race. The lock reaches only as far as its own
process, so the service must also be deployed with `--max-instances=1`.

Waiting its turn is slow, and Telegram does not wait long: handled inside the webhook call,
a batch kept requests open for over a minute and Telegram delivered nine of them again.
Deployed, the webhook therefore only puts each update on a Cloud Tasks queue and answers at
once, and the queue posts it back to `/telegram/process` one at a time. Each task is named
after its update, so a repeated delivery is refused by the queue before it costs a Sheets
read, and an instance that dies mid-update is retried by the queue instead of losing it.

## Status

In production. End to end: a photo arrives, is read, is matched against the expenses
already on file, and becomes a new row, a completed row, or a question. Questions are
answered by typing in the group, and the answer is read by the model; there are no tap
buttons. Everything for Cloud Run is in the repo: the `Dockerfile`, the CI workflow, and
the `set-webhook` command below.

## Setup

You need [uv](https://docs.astral.sh/uv/). It installs Python 3.13 and all dependencies:

```bash
uv sync
cp .env.example .env   # then fill in the bot token
cp config/recipient_aliases.example.csv config/recipient_aliases.csv   # your own name variants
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

### Reaching the spreadsheet

In a Google Cloud project, enable the **Google Sheets API**, then create a service account
under **IAM & Admin → Service Accounts**. It needs no project roles at all: its only
permission comes from the spreadsheet itself. Add a **JSON key** and save it as
`service-account.json` in the repo, which is git-ignored.

Then share the spreadsheet with the service account's email address, which looks like
`expense-bot@your-project.iam.gserviceaccount.com`, as an **Editor**, and put the
spreadsheet id from its URL in `GOOGLE_SHEET_ID`. Finally:

```bash
uv run expense-bot init-sheet
```

That prints the address to share with, checks the expense headers, creates `MessageLog` with
their headers, and leaves every existing tab alone. Until `GOOGLE_SHEET_ID` and the key are
both in place, the bot writes to `data/expenses.jsonl` and `data/message_log.jsonl` instead
of failing, so the Telegram side can be worked on first.

Receipt images are **not** copied into Google Drive. A service account has no Drive storage
quota of its own, so uploads into a personal Drive fail in a confusing way. Instead each row
links to the original Telegram message, which costs nothing, needs no second API, and opens
the photo in its own thread with its caption, which is better provenance than a detached
file. Locally the images are also kept in `data/photos/`; set `KEEP_PHOTOS=false` to skip
that (the Docker image does, since Cloud Run's disk is memory). The log keeps Telegram's
`file_id` either way, which is what a later correction re-downloads.

## Running it

Telegram only delivers to a public HTTPS URL, which a laptop does not have. Rather than
run a tunnel, development uses long polling over the same pipeline and the same updates:

```bash
uv run expense-bot whoami   # token, privacy mode and webhook state
uv run expense-bot poll     # watch the group, no public URL needed
```

With `TELEGRAM_GROUP_CHAT_ID` still blank, `poll` watches every chat and prints the chat id
of whatever arrives, which is how you find the group's id. Fill it in afterwards so other
chats are ignored. Every photo is saved to `data/photos/` (unless `KEEP_PHOTOS=false`) and
every message, expense or not, is appended to `data/message_log.jsonl`.

To work on the classifier, run it straight against image files, with no Telegram involved.
This prints the verdict and what the call cost side by side, which is the only honest way
to weigh accuracy against price:

```bash
uv run expense-bot classify data/photos/*.jpg
uv run expense-bot classify a-bill.jpg --model gpt-6.1-terra --caption "semen"
uv run expense-bot costs    # what the message log says we have spent so far
```

## Deploying to Cloud Run

Build the image from `Dockerfile` and deploy it. Three flags are load-bearing, not tuning:
`--max-instances=1`, because the lock that serialises messages only reaches as far as its
own process; `--allow-unauthenticated`, because Telegram must be able to reach the URL and
the secret header does the authenticating; and `--timeout=300`, to match the queue's
dispatch deadline. Credentials go in as secrets (Secret Manager) rather than plain
environment variables. Check liveness at `/health`, not `/healthz`, which Cloud Run's front
end intercepts.

```bash
gcloud run deploy <service> --image <region>-docker.pkg.dev/<project>/<repo>/<image>:<tag> \
  --region=<region> --max-instances=1 --allow-unauthenticated --timeout=300 \
  --set-secrets=TELEGRAM_BOT_TOKEN=<secret>:latest,OPENAI_API_KEY=<secret>:latest,TELEGRAM_WEBHOOK_SECRET=<secret>:latest,GOOGLE_SERVICE_ACCOUNT_JSON=<secret>:latest \
  --set-env-vars=GOOGLE_SHEET_ID=<sheet id>,TELEGRAM_GROUP_CHAT_ID=<group id>,TELEGRAM_OWNER_CHAT_ID=<owner id>
```

The service refuses to start when `TELEGRAM_WEBHOOK_SECRET` is unset, or when a sheet is
configured but unreachable, rather than quietly falling back to a local file that Cloud Run
would lose.

Then point Telegram at it. Once a webhook is set, polling stops being available, because
Telegram will not do both:

```bash
uv run expense-bot set-webhook https://<your-cloud-run-host>/telegram/webhook
uv run expense-bot delete-webhook   # to go back to polling
```

Give the webhook its queue. One dispatch at a time is what keeps updates in order and off
each other's lock; the runtime service account needs to create tasks, and the service is
told the queue and its own address:

```bash
gcloud tasks queues create telegram-updates --location=<region> \
  --max-concurrent-dispatches=1 --max-attempts=5 --min-backoff=10s --max-backoff=300s
gcloud tasks queues add-iam-policy-binding telegram-updates --location=<region> \
  --member=serviceAccount:<runtime-account> --role=roles/cloudtasks.enqueuer
gcloud run services update <service> --region=<region> --update-env-vars \
  CLOUD_TASKS_QUEUE=projects/<project>/locations/<region>/queues/telegram-updates,PUBLIC_URL=https://<your-cloud-run-host>
```

Without `CLOUD_TASKS_QUEUE` the webhook handles each update itself, as it did before, and
it falls back to that whenever the queue refuses a task, logging an error.

A question nobody answers is chased rather than forgotten: one reminder after 30 minutes,
then at 08:00 Bali the next morning the owner is told and the receipt is parked (a reply to
it or to its question still reopens it). Every message checks for this on its way out, and
so does each pass of `poll`. With the webhook, a quiet group needs a schedule as well, so
have Cloud Scheduler call `/tick` with the webhook secret:

```bash
gcloud scheduler jobs create http expense-bot-tick --location=<region> \
  --schedule="*/15 * * * *" --http-method=POST \
  --uri=https://<your-cloud-run-host>/tick \
  --headers="X-Tick-Secret=$TELEGRAM_WEBHOOK_SECRET"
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
  so the labels decide who the document is reporting. Names truncated by the bank app are
  copied as printed rather than completed, because that is what the sheet already holds.
- **The payee is often not the vendor.** A transfer frequently reimburses a member of staff
  who paid a shop out of their own pocket, which is why `vendor` and `reimbursed_to` are
  separate columns and neither document has to overwrite the other.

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

## Matching a document to an expense

This is the part the service exists for, and it is a matching problem rather than a
duplicate check, which is why there are four possible answers instead of two.

A **transaction reference** on a transfer receipt identifies the payment itself, so it
settles the question outright: the same reference means the same payment, whatever the
amount, date and recipient say. This is the case the spreadsheet's `Uncertainties` tab
already records being resolved by hand — _"One 10j payment was sent twice, same screenshot,
exactly the same transaction-id, I only put it once"_. The rule is deliberately strict:
references are compared without punctuation or case, but label words are not stripped and
two references that differ at all are two payments. It only applies to documents that
actually evidence a payment, because a reference read off a bill is a misreading, and this
rule overrides everything else.

Failing that, a document is matched on **amount and date**. The names are deliberately not
required to agree, because in a reimbursement they cannot: the bill names the shop that sold
the goods and the transfer names the member of staff who was paid back for buying them. A
fruit bill from `TRIGUNA BUAH` and a 269,000 transfer to `NI WAYAN EXAMPLE` are one expense.

So a name is corroboration rather than a gate, and it decides how far apart the dates may
be: **a week** when the names agree, **three days** when the match rests on the amount
alone. Names are compared on a normalised prefix, because bank apps truncate them. A receipt
that matches a bill with no payment yet **completes** it; a bill that matches a payment with
no bill yet does the same in reverse.

A transfer that matches no single bill is tried against **combinations** of the unpaid ones,
because one reimbursement often covers a batch: five bills photographed separately become
five rows, and the payment settling them matches none of them alone. Left unhandled that
files a sixth row for the full total, which is the one mistake that overstates a month.
Coincidental sums are likelier than coincidental single amounts, so nothing is settled
unless exactly one combination fits, and the rows that were settled together say so in
their comment.

Everything else is a **question**, and that is the point rather than a shortcoming:

- Two unpaid bills with the same amount and date, so which one a receipt settles is
  not knowable.
- A second receipt for an expense that already has one, which is either an instalment or
  the same payment documented twice.
- The same bill again, which cannot be told from two identical purchases on one day — and
  construction materials do get bought twice in a day.
- An amount within 2 k IDR of an expense on file but not equal to it.
- A transfer that exactly equals an unpaid bill, but is dated weeks away from it. Close
  together the two merge by themselves; further off, whether they are two halves of one
  expense or two expenses is not something to decide alone. Answering "ok" to that
  question performs the merge, rather than filing the row the question was asked about.
- A document in a currency the sheet does not total.
- A transfer that is the total of two different possible sets of unpaid bills.

Nothing is written while a question is open, and the question carries the figures and the
rows already on file, so it can be answered from a phone.

## Answering a question

The question is asked in the group, as a reply to the photo, because that is where the
photos are: a direct message would mean scrolling back to the group to see what it was
about. Anyone may answer, since whoever bought the thing knows what it cost, and the
owner is told afterwards what was said and by whom.

There is no vocabulary to learn. The unmistakable answers are read here for nothing — "ok"
files what was read, "no" keeps it out of the books, "alone" files a transfer as its own
expense, and a bare total like `260k` or `Rp 260.000` corrects the amount — but anything
else goes to the model, which is given every waiting question as it was put to the group
and infers what was meant and which question it was about. "They belong to the same
expense", "sama", "that one was paid directly" and "it was 2.5jt" all land, and none of
them is a keyword. Reading an answer costs well under a hundredth of a cent.

A figure is always taken as a bill's, however it arrives: a transfer's total is
machine-printed on a bank screenshot and is never the thing in doubt, so an amount typed
under a transfer corrects the bill missing from its batch.

The model is told what the question asked, which is what tells a yes/no apart from a
correction — "are these two halves of one expense?" cannot be answered by re-reading a
bank screenshot, and trying got the same question asked twice. Only an answer that says
more than a figure sends the photo back to the model. "The Restoware bill is 260k for a
kitchen knife" corrects the shop and what was bought as well as the total, and the reading
that prompted the question is usually wrong about all three. Re-reading also keeps the date
and the payment reference nobody would type out, and lets the model object: if the answer
says 260k and the total plainly reads 2,600,000, it says so and asks again rather than
filing either figure. A re-reading costs about $0.001.

Below 0.75 confidence nothing is filed and the question is asked again, because one more
message is cheaper than a wrong figure in the books. The exception is a message the model
judges was not addressed to the bot at all: the group is a working chat, "who paid for this
one?" is people talking to each other, and the bot stays out of it rather than replying to
everything while a question is open.

## One payment, two kinds of expense

The cafe is also a building site, so a single transfer sometimes pays a kitchen worker and
a builder at once. Filed whole it has to go under one heading, which puts a builder's
wages under Operations and leaves the construction budget understated by millions, with
nothing in the books to say so.

A payment like that is asked about rather than attributed wrongly. Reply with the parts
however you'd say them out loud — "4jt for the kitchen worker, the rest for the builder",
"2 juta tukang, sisanya dapur" — and one row is filed per part, each categorised against
the photo on its own, which is how the builder's share reaches Construction Labour and the
cook's reaches Staff Salary. One part may be left as the rest, since working out a
remainder is easier for a computer than for someone on a phone. Parts can be shares of the
whole as well — "half half", "bagi dua", "60/40", "a third for the cook, the rest for the
builder" — and the same goes for a caption that says so up front, which is then divided
without asking. A share is only taken as one when the message has words for it; "Half
price coffee beans 640k" stays one 640k expense. Since the books hold whole thousands, every
share is rounded down to one except the rest (or, without one, the last share), which takes
the odd rupiah, so the parts still add up exactly. Replying "ok" files it whole: dividing is offered, not imposed.

The shares must still add up to the receipt. A split is the only correction that can
change what the books say was spent, so the arithmetic is checked before anything is
written, and parts that fall short are refused with the gap named rather than filed: half
a payment in the books is worse than none of it, because nothing points at the missing
half. This is not about a bill with many items on it — a grocery receipt with thirty lines
is one expense under one category.

An answer is never dropped in silence. If nothing is waiting — because the question was
already settled, or because the photo it was about never reached the books — the bot says
so and asks for the photo again. Silence there cannot be told apart from agreement, which
is how an answer comes to look acted on when it never was. Reading an answer costs about
$0.00005 and is charged to the message that was answered, so it shows up in the cost per
expense rather than hiding.

## Checking the books

`expense-bot audit` reads the finished rows and says what looks wrong. Matching decides
one photo at a time with only what it knows then; this looks at the rows together, where
an expense entered twice is plain to see. It does not have to be right about anything:
it raises suspicions for a person to settle, so a false alarm costs a glance.

It exists because the matching that let two double counts through was fixed by a rule
about dates and amounts, and the next way round will be something else. A standing check
on the books does not depend on having guessed how it will go wrong.

What it looks for, and what it deliberately does not: a row holding a bill and no
transfer beside a row holding a transfer and no bill, for the same money within a month
— which is to say one expense that was never paid for next to one that was never bought.
The same amount to the same party on the same day. A row of ours with no photo behind it.
A bill of ours still unpaid after a month.

Calibration matters more than coverage. Flagging a repeated amount on its own raised 27
findings against the 434 rows kept by hand and not one real duplicate, because a cafe
reorders the same thing at the same price constantly: 640 k of coffee beans most weeks,
474 k of milk every fortnight. A check that cries wolf every week is a check nobody
reads, so that one was narrowed until the history went quiet. The hand-kept rows are also
exempt from anything only the bot promises, since they carry no Expense ID and no photos
by design: they are history, not mistakes.

## Moving rows between sheets

`expense-bot promote --source <sheet id> --target <sheet id>` copies every row the bot
wrote (`exp_` ids) and the whole `MessageLog` from one spreadsheet to the end of another,
ids unchanged. The log goes too because it is what stops a resent receipt being filed
twice and what lets an old question still be answered. Both ids are given on the command
line rather than read from `.env`, which names whichever sheet the bot uses today.

Without `--apply` it only says what it would copy and where. It refuses, writing nothing,
when the headers of either tab differ between the two sheets, when an id or a message is
already in the target, or when a source row cannot be read back as an expense. With
`--apply` the target is backed up to `data/backups/` first, checked again for rows added
since it was read, written in one block per tab, and the ids read back. Rows already in
the target dated inside the promoted range are listed as a warning, since they may be the
same spending entered by hand.

## The sheet

Rows go into `ExpensesByLineItem`, the tab that was being kept by hand, so there is one
place to look rather than two and the existing pivot keeps working. The column headers are
the sheet's own, read at startup rather than written, and `init-sheet` refuses to run if any
of them has been renamed — better to stop than to write a row into the wrong column.

| Column                      | Type                                             | Written by                           |
| --------------------------- | ------------------------------------------------ | ------------------------------------ |
| `Expense ID`                | text                                             | us, the key the evidence hangs off   |
| `Expense Date`              | date the money left the account                  | the transfer receipt, else the message date |
| `Expense Category1`         | Construction, Operations, Marketing, Rent, Other | classifier                           |
| `Expense Category2`         | controlled vocabulary, see `categories.py`       | classifier                           |
| `Expense Category3`         | optional detail, empty unless the document says  | classifier                           |
| `Expense Documentation`     | text, what was bought                            | classifier                           |
| `Recipient`                 | the vendor, canonicalised                        | classifier plus `recipient_aliases`  |
| `Reimbursed to`             | empty unless a reimbursement                     | the transfer, once it matches a bill |
| `Bill/Screenshot was sent`  | boolean                                          | us                                   |
| `Transfer Receipt was sent` | boolean                                          | us                                   |
| `Expense Amount (in k IDR)` | integer, rounded up                              | us, from the exact rupiah            |
| `Comment`                   | text                                             | whoever needs to say something       |
| `Transfer Reference`        | text                                             | classifier, the duplicate key        |
| `Bill Photo`                | Telegram permalink                               | us                                   |
| `Transfer Photo`            | Telegram permalink                               | us                                   |

Only rows carrying an `Expense ID` take part in matching. The 437 rows entered by hand are
closed history, and treating one of them as still awaiting a receipt would let a new
transfer attach itself to an expense from months ago.

`Expense Amount (in k IDR)` keeps the unit the sheet has always used, and always rounds
**up** to the next thousand, so 102,500 IDR becomes 103. The classifier reads the exact
rupiah off the document and `round_up_to_k_idr` does the division, because asking a
language model to do arithmetic is a needless source of error.

The two booleans are what make matching possible, and they also make a gap visible: a row
with a bill and no transfer receipt is an expense nobody has paid yet, which is something
you can filter for rather than something you have to notice.

Totals are in IDR only. There is no currency conversion anywhere in this service: a
document in another currency, like the GoDaddy invoice in the existing history, goes
straight to a question, because inventing an exchange rate would quietly move the totals.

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

Bank transfer screenshots truncate recipient names at about 24 characters, so the same
person can appear as `Recipient Two Example Aaa` in one place and `Recipient Two Example
Aaa Bbbb` in another. Recipients are therefore matched on a normalised prefix (at least 12
characters, with case and punctuation ignored) rather than on equality. A prefix cannot
reconcile a plain typo, such as `Recipient One Example Aa` against `Recipient One Example
Ab`, which differ in one letter; those variants are listed in
`config/recipient_aliases.csv`, which maps each onto one canonical name.

That file holds real names, so it is not tracked. Copy
`config/recipient_aliases.example.csv` to `config/recipient_aliases.csv` and fill in your
own. The Docker build copies `config/` from the working tree, so build the image from a
checkout that has the real file; an image built in CI would otherwise run with no aliases
and log a warning at startup.

## Cost

At five to ten expenses a day, with about two photos each, this is a few dollars a month.
The input side is naturally capped because every call is one image and a fixed prompt, and
the output side is capped because the response must fit the JSON schema.

The one real cost risk is that the model is a reasoning model and reasoning tokens bill as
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
