"""How every ``yt_dlp`` download of the API reaches a media host.

YouTube answers a request from a data-centre address (the production EC2
instance) with "Sign in to confirm you're not a bot" and serves no media. On
2026-12-12 that refusal stopped the audio of a YouTube video from reaching the
NAVI avatar, and stops every YouTube address submitted to the production API.

Two settings get a download past the refusal, and every ``yt_dlp`` call of
the API merges the same settings from ``media_download_access_options``:

* a cookies file of a signed-in account (``MEDIA_DOWNLOAD_COOKIES_FILE``),
* a proxy with a residential address (``MEDIA_DOWNLOAD_PROXY_URL``).

Every call also names the JavaScript runtimes ``yt_dlp`` may use for the
challenge script of YouTube. A signed-in download is served no audio or video
format until the challenge script is solved (measured on the EC2 instance on
2026-12-12: cookies alone changed the refusal to "The page needs to be
reloaded"), so the image carries Deno and the ``yt-dlp-ejs`` package
(``Dockerfile.anubis.base``).

``describe_media_download_refusal`` turns the refusal text of a media host into
one sentence a person can act on.
"""

import atexit
import logging
import os
import shutil
import tempfile
from typing import Any, Dict

from src.anubis.utils.context import GlobalContext

logger = logging.getLogger(__name__)

# ``yt_dlp`` enables only Deno by default. Both Deno and Node.js are enabled, so
# ``yt_dlp`` uses whichever runtime a machine has installed and a runtime added
# to the image later needs no code change.
MEDIA_DOWNLOAD_JAVASCRIPT_RUNTIMES: Dict[str, Dict[str, Any]] = {"deno": {}, "node": {}}

# Text a media host (or ``yt_dlp`` on behalf of the media host) writes when the
# media host refuses the address of the server, paired with the sentence shown
# to the person. The first matching entry decides.
_MEDIA_DOWNLOAD_REFUSAL_SENTENCES = (
    (
        "sign in to confirm you",
        "YouTube refused to serve this video to the Neural Nexus server "
        "(YouTube asked the server to prove the server is not a bot). "
        "Upload the audio or video file directly instead.",
    ),
    (
        "http error 429",
        "The media host refused the download because the media host received "
        "too many requests from the Neural Nexus server. Try again later, or "
        "upload the audio or video file directly instead.",
    ),
    (
        "http error 403",
        "The media host refused to serve this address to the Neural Nexus "
        "server. Upload the audio or video file directly instead.",
    ),
)

_temporary_cookies_directories: list[str] = []


def _remove_temporary_cookies_directories() -> None:
    for temporary_cookies_directory in _temporary_cookies_directories:
        shutil.rmtree(temporary_cookies_directory, ignore_errors=True)


atexit.register(_remove_temporary_cookies_directories)


def _private_copy_of_cookies_file(configured_cookies_file: str) -> str | None:
    """Copy the configured cookies file and return the path of the copy.

    ``yt_dlp`` rewrites the cookies file when a download ends. Concurrent
    downloads sharing one cookies file would overwrite one another, and a
    half-written cookies file signs the account out, so each call downloads
    with a private copy and the configured cookies file is never written.
    """
    if not os.path.isfile(configured_cookies_file):
        logger.warning(
            "MEDIA_DOWNLOAD_COOKIES_FILE names %s, and no file exists at that "
            "path; downloading without cookies.",
            configured_cookies_file,
        )
        return None
    try:
        temporary_cookies_directory = tempfile.mkdtemp(prefix="media_download_cookies_")
        _temporary_cookies_directories.append(temporary_cookies_directory)
        cookies_file_copy = os.path.join(temporary_cookies_directory, "cookies.txt")
        shutil.copyfile(configured_cookies_file, cookies_file_copy)
    except OSError as copy_error:
        logger.warning(
            "The cookies file %s could not be copied (%s); downloading without "
            "cookies.",
            configured_cookies_file,
            copy_error,
        )
        return None
    return cookies_file_copy


def media_download_access_options(
    context: GlobalContext | None = None,
) -> Dict[str, Any]:
    """Build the ``yt_dlp`` options every download of the API merges in.

    Always names the JavaScript runtimes. Adds ``cookiefile`` when
    ``MEDIA_DOWNLOAD_COOKIES_FILE`` names an existing file, and ``proxy`` when
    ``MEDIA_DOWNLOAD_PROXY_URL`` is set. With neither setting, a download
    behaves as before the settings existed.
    """
    context = context or GlobalContext()
    access_options: Dict[str, Any] = {
        "js_runtimes": {
            runtime_name: dict(runtime_configuration)
            for runtime_name, runtime_configuration in MEDIA_DOWNLOAD_JAVASCRIPT_RUNTIMES.items()
        }
    }

    configured_cookies_file = str(context.media_download_cookies_file or "").strip()
    if configured_cookies_file:
        cookies_file_copy = _private_copy_of_cookies_file(configured_cookies_file)
        if cookies_file_copy:
            access_options["cookiefile"] = cookies_file_copy

    proxy_url = str(context.media_download_proxy_url or "").strip()
    if proxy_url:
        access_options["proxy"] = proxy_url

    return access_options


def describe_media_download_refusal(error_text: object) -> str | None:
    """One plain sentence for a refusal by a media host, or None.

    Returns None for an error that is not a known refusal, so the caller keeps
    the original error text.
    """
    lowered_error_text = str(error_text or "").lower().replace("’", "'")
    for refusal_marker, refusal_sentence in _MEDIA_DOWNLOAD_REFUSAL_SENTENCES:
        if refusal_marker in lowered_error_text:
            return refusal_sentence
    return None
