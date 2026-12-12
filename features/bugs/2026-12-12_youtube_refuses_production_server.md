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

## Second cause found while testing the fix: ffmpeg could not start in production

`ffmpeg`, `ffprobe` and `chromium` in the production image failed with "GLIBC_2.44 not found". The image built on the EC2 instance on 2026-12-10 installed the newest `apk` builds, which need glibc 2.44; the pinned base image carries glibc 2.43. Every conversion that runs the `ffmpeg` program (the MP3 conversion of a YouTube download among them) and the Playwright browser tools were broken in production. `Dockerfile.anubis.base` now pins the four `apk` packages to the versions of the working local image and fails the build when a native program cannot start.

## What a signed-in download needs

Measured on the EC2 instance: the cookies file alone changes the refusal to "The page needs to be reloaded". The audio is served only with the cookies file, Deno with `yt-dlp-ejs`, and `yt-dlp` 2026.12.6 (the pinned 2026.8.19 cannot solve the current player script). The table is in `DEPLOY.md` section 7.

## Still open

- The exported cookies expire, and sooner when the same Chrome profile keeps using YouTube. The refusal then returns and the cookies file must be exported again (`DEPLOY.md` section 7).
- `zeldawiki.wiki/wiki/Navi` answered the server with 403 thirty seconds later (the same kind of refusal, on a web page fetch). The proxy setting does not cover web page fetches.
- A published transcript is looked up only after the audio download, so a refused download discards a transcript that was available.

## Workaround

Download the audio on another machine and upload the audio file to the avatar.
