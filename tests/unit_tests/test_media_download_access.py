"""The settings every ``yt_dlp`` download merges in, and the refusal sentence.

Regression for 2026-12-12: YouTube refused the production EC2 instance with
"Sign in to confirm you're not a bot" while the audio of a video was added to
the NAVI avatar, no ``yt_dlp`` call could send cookies or use a proxy, and the
failed fetch still paid for one classification call.
"""

import asyncio
from types import SimpleNamespace

from src.anubis.utils import media_download_access
from src.anubis.utils.media_download_access import (
    describe_media_download_refusal,
    media_download_access_options,
)

PRODUCTION_YOUTUBE_REFUSAL = (
    "ERROR: [youtube] Ib5QwG4ScFI: Sign in to confirm you’re not a bot. "
    "Use --cookies-from-browser or --cookies for the authentication. See  "
    "https://github.com/yt-dlp/yt-dlp/wiki/FAQ#how-do-i-pass-cookies-to-yt-dlp  "
    "for how to manually pass cookies."
)


def _context(cookies_file=None, proxy_url=None):
    return SimpleNamespace(
        media_download_cookies_file=cookies_file,
        media_download_proxy_url=proxy_url,
    )


def test_no_setting_adds_only_the_javascript_runtimes():
    access_options = media_download_access_options(_context())
    assert access_options == {"js_runtimes": {"deno": {}, "node": {}}}


def test_cookies_are_sent_from_a_private_copy(tmp_path):
    configured_cookies_file = tmp_path / "youtube_cookies.txt"
    configured_cookies_file.write_text("# Netscape HTTP Cookie File\n")

    first_options = media_download_access_options(
        _context(cookies_file=str(configured_cookies_file))
    )
    second_options = media_download_access_options(
        _context(cookies_file=str(configured_cookies_file))
    )

    first_copy = first_options["cookiefile"]
    assert first_copy != str(configured_cookies_file)
    assert first_copy != second_options["cookiefile"]
    with open(first_copy, encoding="utf-8") as cookies_file_copy:
        assert cookies_file_copy.read() == "# Netscape HTTP Cookie File\n"


def test_a_missing_cookies_file_downloads_without_cookies(tmp_path):
    access_options = media_download_access_options(
        _context(cookies_file=str(tmp_path / "absent.txt"))
    )
    assert "cookiefile" not in access_options


def test_the_proxy_address_is_passed_through():
    access_options = media_download_access_options(
        _context(proxy_url=" http://user:password@proxy.example:8080 ")
    )
    assert access_options["proxy"] == "http://user:password@proxy.example:8080"


def test_each_call_gets_separate_runtime_configuration():
    first_options = media_download_access_options(_context())
    first_options["js_runtimes"]["node"]["path"] = "/changed"
    assert media_download_access.MEDIA_DOWNLOAD_JAVASCRIPT_RUNTIMES["node"] == {}


def test_the_production_youtube_refusal_reads_as_one_plain_sentence():
    refusal_sentence = describe_media_download_refusal(PRODUCTION_YOUTUBE_REFUSAL)
    assert refusal_sentence is not None
    assert "YouTube refused" in refusal_sentence
    assert "--cookies" not in refusal_sentence


def test_an_unrelated_error_keeps_the_original_text():
    assert describe_media_download_refusal("ffmpeg exited with code 1") is None
    assert describe_media_download_refusal(None) is None


def test_a_failed_fetch_is_reported_without_reading_the_placeholder(monkeypatch):
    from src.subgraphs.process_media_graph.utils import nodes

    class FailingLoader:
        async def load(self, url, user_id, assistant_id):
            return [
                {
                    "type": "text",
                    "content": f"[URL fetch failed: {url}]",
                    "metadata": {
                        "filename": url,
                        "status": "error",
                        "error": describe_media_download_refusal(
                            PRODUCTION_YOUTUBE_REFUSAL
                        ),
                    },
                }
            ]

    async def refuse_to_process(*arguments, **keyword_arguments):
        raise AssertionError("a failed fetch must never be processed as content")

    monkeypatch.setattr(nodes, "URLDocumentLoaderClass", FailingLoader)
    monkeypatch.setattr(nodes, "process_media_item_task", refuse_to_process)

    video_url = "https://www.youtube.com/watch?v=Ib5QwG4ScFI"
    documents = asyncio.run(
        nodes._expand_url_media_item(
            {"type": "url", "metadata": {}},
            None,
            {},
            None,
            url=video_url,
            filename=video_url,
            namespace_filename="namespace-of-the-video",
            user_id="user",
            assistant_id="assistant",
        )
    )

    assert len(documents) == 1
    assert documents[0].metadata["status"] == "error"
    assert "YouTube refused" in documents[0].metadata["error"]
    assert documents[0].metadata["filename"] == video_url
