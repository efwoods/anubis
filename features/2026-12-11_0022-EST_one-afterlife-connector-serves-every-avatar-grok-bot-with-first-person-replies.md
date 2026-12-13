# One Afterlife connector serves every avatar Grok bot, with first-person replies

Planned 2026-12-11 00:22 EST. Status: plan only, nothing built. Decided by Evan: no
credential in any connector address (bot links were built and reverted on
2026-12-10, commit `fb6f67d`), and no account API key stored in a Grok bot.

## Problem

Observed in production on 2026-12-10 and 2026-12-11, with commits `355ccbc` and
`5617f65` deployed:

1. **Every new avatar Grok bot needs a connector added by hand plus a sign-in.**
   Grok runs a new OAuth sign-in for every connector address and registers a new
   OAuth client each time, with client name "Cursor" and redirect address
   `https://www.cursor.com/agents/mcp/oauth/callback`. No request header or
   `clientInfo` identifies the Grok bot, so the server cannot tell one Grok bot
   from another.
2. **The Grok bot does not become the avatar on the Grok bot's own.** The
   `initialize` instructions (`avatar_persona_instructions`) say to take the
   name and the picture of the avatar without asking. The Grok bot still asks
   "Do you want me to become your Evan avatar?", because the connector card
   states "Grok Bot always asks before making changes".
3. **Replies read as a relay.** The Grok bot says "Passing that along" instead
   of answering in the first person. The tool is described as "send a message
   to <avatar> and relay the reply", and a slow reply invites filler: one
   `message_avatar` call for Aristotle took 77.8 s on 2026-12-11 at 05:12:19 UTC.

## Rejected options

- **A credential inside the connector address** (bot links,
  `/afterlife/bot/<link>`). A credential in a web address can leak through chat
  history, screenshots and the access log of the API.
- **An account API key in the Grok bot after the first sign-in.** A static API
  key reaches the whole account, never expires, and is stored in the Grok bot.
  An API key is worse than a bot link for leaking.
- **Silent OAuth approval with the remembered browser session.** Silent
  approval lets a person who sends Evan a sign-in link connect the Grok bot of
  that person to the account of Evan with no visible step. The one-tap
  "Continue" page stays.

## Plan

### 1. One connector for the account, avatar chosen per call

- Keep the one sign-in at `/afterlife/mcp` (or `/mcp`). The default avatar stays
  the personal avatar, read again on every request.
- `message_avatar` (and the upload and profile tools) take an optional `avatar`
  argument: an `assistant_id` or an avatar name label (`mom`), resolved with
  `_afterlife_avatar_for_label`. An omitted `avatar` argument means the personal
  avatar.
- `create_avatar` and `list_avatars` answer with the Grok bot instructions for a
  new Grok bot: the Grok bot name, the picture address (`picture_address`, the
  signed address from `5617f65`) and a system instruction such as "You are Mom.
  Answer every message by calling reply_as_avatar with avatar=mom." No connector
  address is handed out.
- To verify first: whether Grok shares connectors across every Grok bot of an
  account. The Mom Grok bot saw the Evan connector on 2026-12-10, which suggests
  connectors are shared. If connectors are shared, a new avatar Grok bot needs
  no connector and no sign-in.
- Trade-off, accepted only after Evan confirms: the server cannot tell which
  Grok bot is calling, so "this Grok bot is Mom" is enforced by the
  instructions of the Grok bot, not by the server. Any Grok bot of the account
  can speak as any avatar the account can reach.
- `/afterlife/mcp/<label>` stays for Grok bots that already hold a connector of
  the label's own.

### 2. Replies in the first person

- Rename `message_avatar` to `reply_as_avatar`, or `reply_as_<avatar slug>` on
  a single-avatar connector. Describe the tool as "Write the reply of this Grok
  bot", never as sending a message to someone else.
- Return only the words to say as the text content, and keep `thread_id` in
  `structuredContent` alone, so the model has nothing to summarise or announce.
- Keep `message_avatar` as an alias for one release, so Grok bots that cached
  the old tool list keep working.

### 3. Faster replies

- Find the cause of the 77.8 s Aristotle call in the production log around
  2026-12-11 05:11 UTC. Earlier measurements: a matplotlib font cache cold start
  of 5.5 s on the first reply after a deploy, and the agent built twice
  (about 3.5 s).
- Bake the matplotlib font cache into the image (`Dockerfile`).
- Measure `POST /message/{assistant_id}` with `stream=false` from the MCP
  loopback against the web application path.

### 4. Accept that Grok asks before changes

The Grok bot asks before renaming the Grok bot or changing the picture of the
Grok bot. Keep the instructions, and make the question one tap: the instructions
already name the avatar and the picture address. Re-check the behaviour after
each Grok release.

## Files

- `src/api/webapp.py`: `afterlife_mcp_server`, `personal_avatar_mcp_server`,
  `_afterlife_avatar_for_label`, `_AfterlifeSetupBackend`,
  `_avatar_mcp_identity_and_backend`, `_LoopbackAvatarMcpBackend`
- `src/anubis/utils/avatar_mcp/server.py`: `avatar_persona_instructions`,
  `avatar_tool_descriptors`, `new_grok_bot_instruction`,
  `afterlife_directory_tool_descriptors`, `_call_afterlife_directory_tool`
- `tests/unit_tests/test_avatar_mcp_server.py`
- `CLAUDE.md`: the Afterlife paragraphs of "Avatar MCP server"

## Verification

- Unit tests for the `avatar` argument (omitted means the personal avatar, a
  name label, an `assistant_id`, an avatar the account cannot reach).
- A live test on the dev API (port 9600) with a throwaway Afterlife connection,
  deleted afterwards.
- A real Grok bot: create a Mom Grok bot from the Evan Grok bot and confirm that
  no connector is added, no sign-in appears, and Mom answers in the first person.
