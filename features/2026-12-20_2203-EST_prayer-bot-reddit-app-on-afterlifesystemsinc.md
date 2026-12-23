# Prayer Bot posts through a registered Reddit app owned by u/AfterlifeSystemsInc

Planned 2026-12-20 22:03 EST. Status: instructions only, nothing built. The app is
not registered yet, and the prayer-reply job has not been located or changed.

## Background

- Prayer Bot posted daily prayer replies as **u/NeuralNexusDotSite**.
- Reddit put a "Verify you're human" check on u/NeuralNexusDotSite. The Reddit notice gave until
  about 2026-12-23 to pass the check or register as an app, or lose posting,
  commenting and voting.
- Nothing was posted after 2026-12-15.
- As of 2026-12-20, **u/NeuralNexusDotSite is deleted**.
- Prayer Bot will continue from the human account **u/AfterlifeSystemsInc**
  (https://www.reddit.com/user/AfterlifeSystemsInc/) through a registered **script** app.

## Before starting: who deleted u/NeuralNexusDotSite?

- **We deleted u/NeuralNexusDotSite:** go ahead.
- **Reddit suspended or removed u/NeuralNexusDotSite:** running the same bot from another account can
  count as ban evasion and put u/AfterlifeSystemsInc at risk. Read Reddit's
  notice or email first, and appeal at https://reddithelp.com before moving the bot.

## 1. Register the app (a person registers the app, logged in as u/AfterlifeSystemsInc)

A person must register the app: registering the app accepts Reddit's Developer Terms and Data API Terms
for the account.

1. Go to https://www.reddit.com/prefs/apps
2. Click **"are you a developer? create an app…"** and fill in:

   | Field        | Value |
   |--------------|-------|
   | name         | `Prayer Bot` |
   | type         | **script** |
   | description  | `Automated replies to prayer requests, run by u/AfterlifeSystemsInc.` |
   | about url    | a neuralnexus.site page about the bot (optional) |
   | redirect uri | `http://localhost:8080` (see below) |
   | developers   | u/AfterlifeSystemsInc (added automatically) |

3. Accept the terms and create the app.
4. If Reddit shows the Reddit **Data API access request form** instead of creating the
   app, fill in the request form plainly: what the bot replies to, how often, and which
   subreddits the bot posts in.
5. Copy the **client ID** (the short string under the app name) and the
   **secret**. Store the client ID and the secret only in the job's env file on anubis-prod. Never put
   the client ID or the secret in chat, commits or `.env.example`.

### Why the redirect URI is localhost

Reddit requires a redirect URI for every app type. Web apps use the redirect URI: after a user
approves "Log in with Reddit", Reddit sends the browser of the user back to the redirect URI with
a one-time code. A **script** app logs in directly with the client ID, the secret
and the account's username and password, so Reddit never redirects anywhere and
the value goes unused. `http://localhost:8080` is the usual placeholder because
`localhost` points only at your own machine. `https://neuralnexus.site` would work the same.

## 2. Point the prayer-reply job at the new app

The job is probably on anubis-prod (the job was not found on the local machine). Once
the job is found, give the job:

| Env var (suggested name)  | Value |
|---------------------------|-------|
| `REDDIT_CLIENT_ID`        | client ID from step 1 |
| `REDDIT_CLIENT_SECRET`    | secret from step 1 |
| `REDDIT_USERNAME`         | `AfterlifeSystemsInc` |
| `REDDIT_PASSWORD`         | the account password |
| `REDDIT_USER_AGENT`       | `platform:prayer-bot:v1.0 (by /u/AfterlifeSystemsInc)` |

- Log in with OAuth's password grant against `https://www.reddit.com/api/v1/access_token`
  and post through `https://oauth.reddit.com`. Don't drive a browser or a scripted
  web session.
- **2FA:** a script login on a 2FA account needs `password:123456`, with the
  current code joined to the password, which breaks on unattended runs. Choose one
  before going live: turn 2FA off on u/AfterlifeSystemsInc, or post from a dedicated
  account instead.

## 3. Change how the bot posts so the check doesn't come back

The same pattern got u/NeuralNexusDotSite flagged. Before re-enabling:

- Vary the reply text instead of posting identical messages.
- Rate-limit replies to a small daily cap with spacing between posts.
- Reply only where a reply is wanted, in subreddits whose rules allow bots.
- Say the replies are automated, in the reply text or on u/AfterlifeSystemsInc's
  profile. The replies now show up as the human account.

## Checklist

- [ ] Find out why u/NeuralNexusDotSite was deleted (we deleted the account, or Reddit enforcement)
- [ ] Register the `Prayer Bot` script app as u/AfterlifeSystemsInc
- [ ] Decide on 2FA for u/AfterlifeSystemsInc
- [ ] Find the prayer-reply job on anubis-prod and keep the job paused
- [ ] Put the credentials into the job's env file
- [ ] Add rate limit, varied replies, subreddit allowlist and bot disclosure
- [ ] Re-enable and confirm the first reply posts
