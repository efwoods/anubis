---
feature: social_integration
title: Prove a social account by signing in, then let each new post drive the avatar's identity
status: tabled
tabled_on: 2026-12-09
decided_by: Evan Woods
first_platform: x
scope: personal_avatar_only
offerings: [easy_personality_creation, high_quality_responses]
authenticity_levers: [amount_of_data, quality_of_data]
supersedes: features/login_and_pull_data_and_subscribe_from_social_media.md
code_verified_on: 2026-12-07
code_verified_at_commit: 5a031de
---

# Social integration

## Summary

The creator of a personal avatar signs in to a social platform to prove ownership of the
account, from the web application or from a Grok bot through Afterlife. Every later post on
the platform arrives as an event. The post text is stored as a verbatim quote of the avatar,
and each attached image is described in text and kept as context for the quote.

## Decisions

| id | date | decision |
|---|---|---|
| DEC-1 | 2026-12-07 | Delivery is a subscribable webhook: a post by the owner triggers a downstream event in Afterlife. |
| DEC-2 | 2026-12-07 | RSS is the fallback idea: where a platform offers only a feed, the feed drives the same events. |
| DEC-3 | 2026-12-07 | Afterlife tools for connecting and inspecting a social account act only on the personal avatar (one per account, the avatar of the actual creator). |
| DEC-4 | 2026-12-07 | The web application sign-in popup keeps working; a Grok bot may alternatively sign in with computer use. |
| DEC-5 | 2026-12-09 | The build is tabled; this document is the record. |

## Existing

Read from the code on 2026-12-07; no test was run.

| id | area | what exists | location |
|---|---|---|---|
| HAVE-1 | ownership | Single gate `is_owned_by_personal_avatar`; states `proven` / `unproven`; four proof methods | `src/anubis/utils/connected_accounts/ownership.py` |
| HAVE-2 | sign-in | X OAuth 2.0 with PKCE; a completed sign-in ends `proven` | `connected_accounts/oauth_providers.py`, `oauth_flow.py` |
| HAVE-3 | sign-in | Hosted-browser and own-browser session sign-in | `connected_accounts/browser_login.py`, `desktop_login.py` |
| HAVE-4 | routes | `/connect_account/oauth/start`, `/connect_account/oauth/callback`, `/connect_account/browser/*`, `/social_subscriptions`, `.../verify`, `.../pull_more`, `/social_webhook/{provider}` | `src/api/webapp.py` |
| HAVE-5 | transports | WebSub (YouTube, feeds with a hub), EventSub (Twitch), Meta webhook, email notification (X, LinkedIn, TikTok) | `src/anubis/utils/subscriptions/transports.py` |
| HAVE-6 | intake | Dedupe on content id, ownership check, metered hand-off to `start_identity_media_job_from_chat` | `subscriptions/intake.py` |
| HAVE-7 | crawl | Breadth-first initial pull with pruning | `subscriptions/crawl.py` |
| HAVE-8 | Afterlife | `list_avatars`, `message_avatar`, `get_avatar_profile`, `upload_media`, `get_upload_status` over loopback | `src/anubis/utils/avatar_mcp/server.py` |

## Gaps

| id | area | gap | location |
|---|---|---|---|
| GAP-1 | ownership | The browser-session sign-in can never prove X: `_HANDLE_PATTERNS` has no `twitter` entry. The browser-session sign-in is also the silent fallback when `X_OAUTH_CLIENT_ID` is empty. | `ownership.py:328` |
| GAP-2 | ownership | Only the lowercased handle is stored; the numeric X user id is not kept, so a handle change breaks matching. | `oauth_providers.py:51` |
| GAP-3 | delivery | X has no webhook transport; `_topic_for` returns nothing for X. Delivery depends on X emailing the owner, which nothing confirms X does. | `transports.py:176`, `providers.py:796` |
| GAP-4 | delivery | A feed with no WebSub hub is `not_subscribable`; no feed is ever read on a timer. | `transports.py:251` |
| GAP-5 | delivery | The feed parser keeps only id, link, title and date; entry text and image enclosures are dropped. | `subscriptions/payloads.py:24` |
| GAP-6 | ingestion | An x.com status address is read as a generic page (a JavaScript shell); nothing isolates the post text, author or media. | `URLDocumentLoaderClass.py:534` |
| GAP-7 | ingestion | The `quote` namespace depends on a classifier; `quotes_per_line` does not force the `quote` namespace. | `helper_functions.py:1486` |
| GAP-8 | ingestion | Images attached to a post are never described; a described image cannot be tied to the post's quote. | `process_media_graph/utils/nodes.py:1537` |
| GAP-9 | Afterlife | No tool connects, lists or verifies a social account. | `avatar_mcp/server.py` |
| GAP-10 | correctness | Email dedupe keys on the address, not the post id; `twitter.com` links fail `url_belongs_to_account`. | `email_notifications.py:164` |
| GAP-11 | correctness | Free-text `published_at` from the email notice goes straight into a `TIMESTAMPTZ` column. | `email_notifications.py:207` |
| GAP-12 | correctness | Intake does not check whether the insert won; two concurrent deliveries can both ingest. | `intake.py:78` |
| GAP-13 | correctness | The second `except Exception` in the lifespan renewal block is unreachable. | `webapp.py:3284` |
| GAP-14 | correctness | `_build_quote_documents_per_line` loses line order (`set()`) and copies `raw_html` into every quote document. | `helper_functions.py:287` |
| GAP-15 | tests | `_x_identity` and the Basic-auth + PKCE token exchange for X are untested; the webhook and subscription routes are untested. | `tests/unit_tests/` |

## Work items

| id | title | closes | depends_on | change |
|---|---|---|---|---|
| WORK-1 | Store the numeric X user id | GAP-2 | | `_x_identity` returns the numeric X user id; `complete_oauth` stores `record["transport"]["x_user_id"]`. |
| WORK-2 | Prove X from a browser session | GAP-1 | | Add a `twitter` entry to `_HANDLE_PATTERNS`; verify the pattern against a real signed-in page. |
| WORK-3 | X Activity webhook transport | GAP-3 | WORK-1, PREREQ-1, PREREQ-2, OPEN-1 | New transport `X_ACTIVITY`; register the application webhook once; create a `post.create` subscription per `x_user_id`; answer the CRC challenge on `GET /social_webhook/twitter`; verify `x-twitter-webhooks-signature` over the raw body on `POST`; `parse_x_activity` in `payloads.py`; delete the subscription on disconnect. |
| WORK-4 | One content id per X post | GAP-10, GAP-11, GAP-12 | | Dedupe id `x:post:<post id>` on every transport; accept `twitter.com`; parse `published_at` to a datetime or `None`; ingest only when the insert won. |
| WORK-5 | Fetch the post itself | GAP-6 | WORK-1 | New `subscriptions/published_posts.py`: `PublishedPost` record and `fetch_x_post` (`GET /2/tweets/{id}` with the owner's token, `note_tweet`, media expansions). Refuse a post whose author is not the proven `x_user_id`; skip a pure repost. |
| WORK-6 | Verbatim quote with image context | GAP-7, GAP-8, GAP-14 | WORK-5 | `ingest_published_post` in `intake.py`; `published_posts` argument on `start_identity_media_job_from_chat` (same tier gate, estimate, allotment, rate limit, Stripe meter; never `bootstrap`); a `verbatim_quote` item in `process_text_to_document` yields one `quote` document with the post text unaltered; each image described with `ImageDescriptionClass().describe` into `metadata["quote_context"]`; an image-only post becomes one `identity` document; `load_consciousness` renders `quote_context` beside the quote. |
| WORK-7 | Read feeds that have no hub | GAP-4, GAP-5 | WORK-6 | New transport `FEED`; `subscriptions/feed_reader.py` does a conditional `GET` (`ETag` / `Last-Modified`) on a timer from one lifespan task; the parser returns entry text and image enclosures; a titled entry is ingested as an address, an untitled short entry (Mastodon, Bluesky) through `ingest_published_post`. |
| WORK-8 | Afterlife social tools | GAP-9 | | `connect_social_account(provider)`, `list_social_accounts`, `verify_social_account(account_key)` on `/afterlife/mcp`, wrapping existing routes over loopback; no `assistant_id` argument; the caller's one personal avatar is resolved server-side; the OAuth result page reads sensibly when opened as a plain link. |
| WORK-9 | Housekeeping | GAP-13, GAP-15 | | Fix the unreachable `except`; add the missing tests; remove the duplicated `X_OAUTH_CLIENT_*` block in `.env.example`; update the "Content subscriptions" and "Avatar MCP server" sections of `CLAUDE.md`. |

## Environment variables

| id | name | status | purpose |
|---|---|---|---|
| ENV-1 | `X_OAUTH_CLIENT_ID` | exists | X OAuth 2.0 client |
| ENV-2 | `X_OAUTH_CLIENT_SECRET` | exists | Paired secret; also the expected key for the webhook HMAC (confirm under OPEN-1) |
| ENV-3 | `CONNECT_OAUTH_REDIRECT_BASE_URL` | exists | Base of the OAuth callback address |
| ENV-4 | `SOCIAL_WEBHOOK_CALLBACK_BASE_URL` | exists | Public https base of `/social_webhook/{provider}` |
| ENV-5 | `X_APP_BEARER_TOKEN` | new | Application-only token for webhook registration |
| ENV-6 | `X_ACTIVITY_SUBSCRIPTION_ENABLED` | new | Switch for the X webhook transport |
| ENV-7 | `SOCIAL_FEED_READ_ENABLED` | new | Switch for the timed feed reader |
| ENV-8 | `SOCIAL_FEED_READ_INTERVAL_SECONDS` | new | Interval of the timed feed reader |

Every new variable goes in `.env`, `.env.dev`, `.env.example` (no value), `GlobalContext`, and the production `anubis/.env`.

## Prerequisites

| id | owner | prerequisite |
|---|---|---|
| PREREQ-1 | Evan | An X developer application with the X Activity API enabled: client id, client secret, application bearer token, callback `{CONNECT_OAUTH_REDIRECT_BASE_URL}/connect_account/oauth/callback`. |
| PREREQ-2 | Evan | A public https `SOCIAL_WEBHOOK_CALLBACK_BASE_URL`. |

Without PREREQ-1 and PREREQ-2, WORK-3 cannot run live; every other work item can be built and unit-tested, and X delivery stays on the email notice.

## Open questions

| id | question | how to settle |
|---|---|---|
| OPEN-1 | Exact X Activity API endpoint paths, `post.create` payload shape, HMAC key, CRC response deadline, and price per delivered event. Third-party sources disagree (about $0.005 per `post.create`; CRC deadline 3 or 10 seconds). | Read docs.x.com before coding WORK-3. |
| OPEN-2 | Whether X emails the owner about the owner's own posts. | Post from a test account with a connected mailbox. |
| OPEN-3 | Whether replies and quote posts are stored as quotes, and whether the referenced post is kept as context. | Evan decides. |
| OPEN-4 | Whether the Grok bot interface can open a sign-in link returned by a tool. | Test with a Grok bot custom connector. |
| OPEN-5 | The rule "event-driven, never polled" in `CLAUDE.md` changes to "pushed wherever the platform can push; a feed is read on a timer only when the feed is the sole signal" (follows from DEC-2). | Confirm wording when WORK-7 is built. |

## Verification

| id | covers | check |
|---|---|---|
| TEST-1 | WORK-3 | `test_x_activity_webhook.py`: CRC answer, signature over the raw body, tampered body refused, unknown user refused, duplicate delivery ingests once. |
| TEST-2 | WORK-5, WORK-6 | `test_published_posts.py`: foreign author refused, repost skipped, one verbatim quote document, images in `quote_context`, image-only post. |
| TEST-3 | WORK-7 | `test_feed_reader.py`: conditional `GET`, hub-less feed subscribed, article versus short entry. |
| TEST-4 | WORK-1, WORK-2, WORK-4, WORK-8 | Extended `test_oauth_flow.py`, `test_social_ownership.py`, `test_publication_notifications.py`, `test_avatar_mcp_server.py`. |
| TEST-5 | all | Full suite compared against a clean `git archive HEAD` export. |
| TEST-6 | all, needs PREREQ-1 and PREREQ-2 | Live on the development stack: sign in to X from the popup and from the Afterlife link; `GET /social_subscriptions` shows `proven` and an active subscription; post on X with an image; a `content_events` row `x:post:<id>`, a finished media job, the post text in the `quote` namespace with the image description as context. |

## Sources

| id | title | address |
|---|---|---|
| SRC-1 | V2 Webhooks API (X) | https://docs.x.com/x-api/webhooks/introduction |
| SRC-2 | Account Activity API: Enterprise (X) | https://docs.x.com/x-api/enterprise-gnip-2.0/fundamentals/account-activity |
| SRC-3 | X Account Activity API ends January 1, 2027 (DEV Community) | https://dev.to/instatunnel/x-account-activity-api-ends-january-1-2027-how-to-move-your-webhook-consumer-to-the-x-activity-api-1p6b |
| SRC-4 | X Activity API webhooks (opentweet.io) | https://opentweet.io/how-to/x-activity-api-webhooks |
| SRC-5 | Twitter webhook API in 2026 (tweetstream.io) | https://tweetstream.io/blog/twitter-webhook-api |
| SRC-6 | X API pricing 2026 (sorsa.io) | https://api.sorsa.io/blog/twitter-api-pricing-2026 |
