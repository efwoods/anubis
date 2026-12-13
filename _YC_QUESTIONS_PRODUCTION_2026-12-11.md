# Interview questions and answers from the production database

Measured 2026-12-11 from the production Postgres database on the EC2 instance (records 2026-12-05 to
2026-12-11). The administrator account is excluded from every user count. Revenue answers use the live
Stripe account, because the production database holds no payment records. "Not in production data" marks a
question the production database cannot answer.

## Interview questions (`_YC_QUESTIONS.md`)

### 1. What are you building? Be specific.

AI avatars of specific people. Production holds 6 avatars: Marshall (a user's personal avatar), Evan
(personal, public), Aristotle (public), Mom, Elon Musk, and the system avatar Anubis.

### 2. Pick one customer. Walk us through how the customer uses the product.

Marshall (`6ab6daff`), active 2026-12-07 to 2026-12-10: 442 events across 8 threads. The events were 19
messages, 18 spoken replies, 273 webcam or screen descriptions, and 132 ambient decisions.

### 3. What does the product actually do for them?

For Marshall, 405 of 442 events were the avatar looking at what Marshall shared, and 18 of Marshall's 19
messages got a spoken reply. Why the avatar matters to Marshall is not in production data.

### 4. Are people using the product yet?

Yes, a few: 5 outside users, 461 outside events, and 41 threads across 6 accounts since 2026-12-05.

### 5. How much are they paying?

$0 (live Stripe). 0 charges, and all 9 subscriptions are canceled. 0 of 9 trials converted, and none of
the 9 trials had a card on file.

### 6. We see this idea a lot. Why will you be the one to crack it?

Not in production data.

### 7. Aren't you just building custom software for every customer?

No. All 6 avatars on production run on the same deployment and differ only in the data of each avatar.

### 8. What will you get done by demo day?

Not in production data.

### 9. Who does what on the team?

Not in production data. The only administrator account is Evan's.

### 10. How many customers have you spoken to?

Not in production data.

### 11. How are you selling?

Production records no signup source. Through Afterlife (Grok), 12 Grok clients registered and 4 Afterlife
connections were made, 1 of the 4 connections bound to an avatar.

### 12. What's actually built? Show us.

Running on production: chat (112 messages), spoken replies (39), webcam and screen vision (273
descriptions), deep research (2 runs), media upload with diarization (4), and Afterlife connections (4).

### 13. Will your first customers actually use the product?

Of the 5 outside users, 2 came back on more than one day: Marshall on 2 days and `8bdc8f9d` on 3 days.
The other 3 users were active on one day only: `245c0ffc` (7 messages), `6a64d2b3` (4 messages), and
`51fb9c0c` (1 message).

### 14. Where do they need the product most?

Production usage points to live vision and voice. Outside users generated 273 webcam or screen
descriptions and 18 spoken replies, against 38 chat messages.

## Application Development – Requirements and Questions

### How much data can you store?

Each tier has a storage limit per avatar: 50 MiB on Free, 1 GiB on Pro, and 5 GiB on Premium, plus $2
add-on packs of 1 GiB. The whole production database is 149 MB.

### How much does it cost per token?

$0.027 per million tokens on the chat model (gpt-6-luna), which comes to $0.00097 per message at 42,490
tokens per message. Speech costs $40 per million characters (Cartesia), about $0.0022 per spoken reply.
Diarization and deep research costs are not recorded on production.

### How much does it cost to acquire a user?

Not in production data. Nothing has been spent on acquisition, and no signup source is recorded.

### How many users can use the application simultaneously?

Not measured: no load test has been run. Production is one t3.medium server (2 vCPU, 4 GiB). The busiest
day had 6 accounts active.

### How many total users can you support?

Not measured, for the same reason.

### How will users know about this application?

Production has no signup-source data. The only measured channel is Afterlife (Grok): 12 clients registered
and 4 connections made.

### What do users want from this application?

From production behaviour: to be seen and to hear the avatar speak. 405 of Marshall's 442 events were
vision, and 18 of Marshall's 19 messages got a spoken reply.

### What pain point does this application solve?

Not in production data. No user has stated a pain point.

### How do you moderate content so that bot topics don't get criminalized?

Every message and upload is screened, first by OpenAI moderation and then by a policy judge. A confirmed
violation bans the account. Moderation is on in production, and production has 0 bans.

### How do you share authors?

By making an avatar public, or by giving out the avatar's own Afterlife (Grok) address. 2 of the 6
avatars on production are public: Evan and Aristotle.

### How many total users would potentially use this?

Not in production data.

### How much would a user pay to use this?

Not shown yet: no user has paid (live Stripe, $0). List prices are $20 a month for Pro and $50 a month
for Premium.

### What is the user experience flow?

On production: sign up, then build an avatar, either by naming a subject (deep research took about 16
minutes per avatar) or by uploading media (diarization took about 4 minutes). Then talk by text, voice,
webcam, or screen, on the web or through Grok.

### How many users are available?

5 outside users and 6 accounts in total on production.

### How many users are immediately obtainable?

The 5 active outside users. Production holds no list beyond the 5 active outside users.
