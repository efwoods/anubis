# YouTube refuses the production server (found while building the NAVI avatar)

**Date:** 2026-12-12, 19:23 UTC. **Avatar:** NAVI (`b4d09ecc-812a-4b2a-a46e-ff0a0e2ded2d`). **Video:** `Ib5QwG4ScFI`.

## What happened

The YouTube video was added to the NAVI avatar on production to supply audio. `yt_dlp` failed with "Sign in to confirm you're not a bot", no audio was downloaded, and nothing was indexed. The upload job ended as an error whose text was the raw `yt_dlp` message ("Use --cookies-from-browser or --cookies ...").

## Cause

Production moved to an EC2 instance on 2026-12-10. YouTube applies a bot check to data-centre addresses. No `yt_dlp` call of the API could send cookies or use a proxy, so every YouTube address fails on production. The NAVI avatar was the first YouTube upload after the move.

## Fix

- `src/anubis/utils/media_download_access.py`: one function builds the access options (`MEDIA_DOWNLOAD_COOKIES_FILE`, `MEDIA_DOWNLOAD_PROXY_URL`, JavaScript runtimes) and all eight `yt_dlp` calls merge the options.
- The refusal is reported as one plain sentence that tells the person to upload the file directly.
- A failed fetch no longer pays for a `ContentSituationClassification` call of the placeholder text.
- `DEPLOY.md` section 7 describes the cookies file and the proxy.

## Still open

- The cookies file (or a proxy) must be placed on the EC2 instance by hand; without one of the two, YouTube still refuses.
- The image has no JavaScript runtime (`DEPLOY.md` section 7).
- `zeldawiki.wiki/wiki/Navi` answered the server with 403 thirty seconds later (the same kind of refusal, on a web page fetch). The proxy setting does not cover web page fetches.

## Workaround

Download the audio on another machine and upload the audio file to the avatar.
