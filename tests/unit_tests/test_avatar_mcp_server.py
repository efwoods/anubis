"""Unit tests for the avatar MCP server (``POST /mcp/avatar/{assistant_id}``).

Covers the JSON-RPC surface a Grok bot custom connector talks to:

- ``initialize`` names the server after the avatar and carries the reference
  image of the avatar as ``serverInfo.icons``, scaled to a small square PNG;
- the upload tools are offered to the creator of the avatar only, and a caller
  who is not the creator cannot call an upload tool by name;
- ``message_avatar`` returns the reply and the ``thread_id`` of the backend;
- ``upload_media`` decodes base64 files, forwards web addresses, and refuses
  files past the inline limit;
- a backend refusal is a tool result flagged ``isError``, not a JSON-RPC error;
- a notification gets no response body.
"""

import base64
import io

import pytest
from PIL import Image

from src.anubis.utils.avatar_mcp.server import (
    TOOL_GET_AVATAR_PROFILE,
    TOOL_GET_UPLOAD_STATUS,
    TOOL_MESSAGE_AVATAR,
    TOOL_UPLOAD_MEDIA,
    AvatarMcpBackendError,
    AvatarMcpIdentity,
    avatar_icons,
    avatar_server_name,
    handle_avatar_mcp_request,
    icon_png_bytes,
    reference_image_icon_data_uri,
)


class RecordingBackend:
    def __init__(self, refusal: str | None = None) -> None:
        self.refusal = refusal
        self.messages: list[tuple] = []
        self.uploads: list[tuple] = []
        self.status_requests: list[str] = []

    async def send_message(self, message, thread_id, your_name):
        if self.refusal:
            raise AvatarMcpBackendError(self.refusal)
        self.messages.append((message, thread_id, your_name))
        return {"content": "Hello from the avatar.", "thread_id": "thread-1"}

    async def upload_media(self, urls, files):
        self.uploads.append((urls, files))
        return {"job_id": "job-1", "status": "queued"}

    async def upload_status(self, job_id):
        self.status_requests.append(job_id)
        return {"job_id": job_id, "status": "completed"}


def _portrait_data_uri(width: int = 900, height: int = 1200) -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), (200, 40, 40)).save(buffer, format="JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def _identity(caller_may_upload: bool = True, icons=None) -> AvatarMcpIdentity:
    return AvatarMcpIdentity(
        assistant_id="assistant-1",
        name="Evan Woods",
        description="The personal avatar.",
        is_public=True,
        is_personal_avatar=True,
        caller_may_upload=caller_may_upload,
        icons=icons or [],
    )


async def _call(body, identity=None, backend=None, maximum_inline_file_bytes=0):
    return await handle_avatar_mcp_request(
        body,
        identity=identity or _identity(),
        backend=backend or RecordingBackend(),
        maximum_inline_file_bytes=maximum_inline_file_bytes,
    )


def _tool_call(name, arguments=None, request_id=7):
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments or {}},
    }


def test_the_reference_image_becomes_a_small_square_png_icon():
    icon = reference_image_icon_data_uri(_portrait_data_uri())
    assert icon.startswith("data:image/png;base64,")
    with Image.open(io.BytesIO(icon_png_bytes(icon))) as icon_image:
        assert icon_image.size == (256, 256)


def test_a_reference_image_address_is_used_as_the_icon_unchanged():
    address = "https://example.com/portrait.jpg"
    assert reference_image_icon_data_uri(address) == address
    assert avatar_icons(address) == [{"src": address}]


def test_an_unreadable_or_missing_reference_image_gives_no_icon():
    assert reference_image_icon_data_uri(None) is None
    assert reference_image_icon_data_uri("data:image/png;base64,not-an-image") is None
    assert avatar_icons(None) == []


def test_a_public_avatar_offers_the_icon_address_ahead_of_the_data_uri():
    icon = reference_image_icon_data_uri(_portrait_data_uri())
    icons = avatar_icons(icon, "https://api.example.com/mcp/avatar/assistant-1/icon")
    assert [entry["src"] for entry in icons] == [
        "https://api.example.com/mcp/avatar/assistant-1/icon",
        icon,
    ]
    assert icons[0]["sizes"] == ["256x256"]


@pytest.mark.asyncio
async def test_initialize_names_the_avatar_and_carries_the_icon():
    icons = avatar_icons(reference_image_icon_data_uri(_portrait_data_uri()))
    response = await _call(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-06-18"},
        },
        identity=_identity(icons=icons),
    )
    result = response["result"]
    assert result["protocolVersion"] == "2025-06-18"
    assert result["serverInfo"]["name"] == "neural-nexus-evan-woods"
    assert result["serverInfo"]["title"] == "Evan Woods"
    assert result["serverInfo"]["icons"] == icons
    assert "tools" in result["capabilities"]


@pytest.mark.asyncio
async def test_an_unsupported_protocol_version_is_answered_with_the_newest():
    response = await _call(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "1999-01-01"}}
    )
    assert response["result"]["protocolVersion"] == "2025-11-25"


def test_an_avatar_with_no_usable_name_still_gets_a_server_name():
    assert avatar_server_name("") == "neural-nexus-avatar"
    assert avatar_server_name("Shivon Zilis!") == "neural-nexus-shivon-zilis"


@pytest.mark.asyncio
async def test_the_upload_tools_are_offered_to_the_creator_only():
    creator_tools = await _call({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    visitor_tools = await _call(
        {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        identity=_identity(caller_may_upload=False),
    )
    creator_names = {tool["name"] for tool in creator_tools["result"]["tools"]}
    visitor_names = {tool["name"] for tool in visitor_tools["result"]["tools"]}
    assert creator_names == {
        TOOL_MESSAGE_AVATAR,
        TOOL_GET_AVATAR_PROFILE,
        TOOL_UPLOAD_MEDIA,
        TOOL_GET_UPLOAD_STATUS,
    }
    assert visitor_names == {TOOL_MESSAGE_AVATAR, TOOL_GET_AVATAR_PROFILE}


@pytest.mark.asyncio
async def test_a_caller_who_is_not_the_creator_cannot_call_an_upload_tool_by_name():
    backend = RecordingBackend()
    response = await _call(
        _tool_call(TOOL_UPLOAD_MEDIA, {"urls": ["https://example.com/a"]}),
        identity=_identity(caller_may_upload=False),
        backend=backend,
    )
    assert response["error"]["code"] == -32602
    assert backend.uploads == []


@pytest.mark.asyncio
async def test_message_avatar_returns_the_reply_and_the_thread():
    backend = RecordingBackend()
    response = await _call(
        _tool_call(
            TOOL_MESSAGE_AVATAR,
            {"message": "Who are you?", "thread_id": "thread-0", "your_name": "Sam"},
        ),
        backend=backend,
    )
    result = response["result"]
    assert result["isError"] is False
    assert result["content"] == [{"type": "text", "text": "Hello from the avatar."}]
    assert result["structuredContent"]["thread_id"] == "thread-1"
    assert backend.messages == [("Who are you?", "thread-0", "Sam")]


@pytest.mark.asyncio
async def test_a_backend_refusal_is_a_tool_error_the_model_can_read():
    response = await _call(
        _tool_call(TOOL_MESSAGE_AVATAR, {"message": "Hello"}),
        backend=RecordingBackend(refusal="Neural Nexus refused the request (402): allotment exhausted"),
    )
    assert "error" not in response
    assert response["result"]["isError"] is True
    assert "402" in response["result"]["content"][0]["text"]


@pytest.mark.asyncio
async def test_upload_media_forwards_addresses_and_decoded_files():
    backend = RecordingBackend()
    response = await _call(
        _tool_call(
            TOOL_UPLOAD_MEDIA,
            {
                "urls": ["https://example.com/interview"],
                "files": [
                    {
                        "filename": "../notes.txt",
                        "mime_type": "text/plain",
                        "data_base64": base64.b64encode(b"hello").decode(),
                    }
                ],
            },
        ),
        backend=backend,
    )
    assert response["result"]["structuredContent"] == {"job_id": "job-1", "status": "queued"}
    urls, files = backend.uploads[0]
    assert urls == ["https://example.com/interview"]
    assert files[0].content == b"hello"
    assert files[0].mime_type == "text/plain"
    assert "/" not in files[0].filename


@pytest.mark.asyncio
async def test_upload_media_refuses_files_past_the_inline_limit():
    backend = RecordingBackend()
    response = await _call(
        _tool_call(
            TOOL_UPLOAD_MEDIA,
            {"files": [{"filename": "a.bin", "data_base64": base64.b64encode(b"x" * 64).decode()}]},
        ),
        backend=backend,
        maximum_inline_file_bytes=16,
    )
    assert response["result"]["isError"] is True
    assert backend.uploads == []


@pytest.mark.asyncio
async def test_upload_media_with_nothing_to_upload_is_a_tool_error():
    response = await _call(_tool_call(TOOL_UPLOAD_MEDIA, {}))
    assert response["result"]["isError"] is True


@pytest.mark.asyncio
async def test_get_upload_status_reads_the_job():
    backend = RecordingBackend()
    response = await _call(_tool_call(TOOL_GET_UPLOAD_STATUS, {"job_id": "job-1"}), backend=backend)
    assert response["result"]["structuredContent"]["status"] == "completed"
    assert backend.status_requests == ["job-1"]


@pytest.mark.asyncio
async def test_get_avatar_profile_reports_the_avatar():
    response = await _call(_tool_call(TOOL_GET_AVATAR_PROFILE))
    profile = response["result"]["structuredContent"]
    assert profile["name"] == "Evan Woods"
    assert profile["caller_may_upload"] is True
    assert profile["has_reference_image"] is False


@pytest.mark.asyncio
async def test_a_notification_gets_no_response():
    assert await _call({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None


@pytest.mark.asyncio
async def test_a_batch_answers_the_requests_and_skips_the_notifications():
    responses = await _call(
        [
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "ping"},
        ]
    )
    assert responses == [{"jsonrpc": "2.0", "id": 2, "result": {}}]


@pytest.mark.asyncio
async def test_an_unknown_method_is_a_json_rpc_error():
    response = await _call({"jsonrpc": "2.0", "id": 3, "method": "resources/list"})
    assert response["error"]["code"] == -32601


# --- Afterlife: one server address for every avatar ---------------------------

from src.anubis.utils.avatar_mcp.server import (  # noqa: E402
    TOOL_LIST_AVATARS,
    afterlife_request_calls_a_tool,
    handle_afterlife_mcp_request,
)


async def _afterlife_call(body, identity=None, backend=None, unreachable=False):
    async def resolve_avatar(assistant_id):
        if unreachable:
            raise AvatarMcpBackendError("The avatar was not found for the API key.")
        return identity or _identity(), backend or RecordingBackend()

    async def list_avatars():
        return [{"assistant_id": "assistant-1", "name": "Evan Woods"}]

    return await handle_afterlife_mcp_request(
        body, resolve_avatar=resolve_avatar, list_avatars=list_avatars
    )


@pytest.mark.asyncio
async def test_afterlife_initialize_names_the_server_afterlife():
    response = await _afterlife_call(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
    )
    assert response["result"]["serverInfo"]["name"] == "afterlife"
    assert response["result"]["serverInfo"]["title"] == "Afterlife"


@pytest.mark.asyncio
async def test_afterlife_tools_take_an_assistant_id():
    response = await _afterlife_call({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    tools = {tool["name"]: tool for tool in response["result"]["tools"]}
    assert set(tools) == {
        TOOL_LIST_AVATARS,
        TOOL_MESSAGE_AVATAR,
        TOOL_GET_AVATAR_PROFILE,
        TOOL_UPLOAD_MEDIA,
        TOOL_GET_UPLOAD_STATUS,
    }
    assert tools[TOOL_MESSAGE_AVATAR]["inputSchema"]["required"] == [
        "assistant_id",
        "message",
    ]
    assert "assistant_id" not in tools[TOOL_LIST_AVATARS]["inputSchema"]["properties"]


def test_only_a_tool_call_needs_a_credential_on_afterlife():
    assert not afterlife_request_calls_a_tool({"method": "initialize"})
    assert not afterlife_request_calls_a_tool([{"method": "tools/list"}])
    assert afterlife_request_calls_a_tool([{"method": "ping"}, {"method": "tools/call"}])


@pytest.mark.asyncio
async def test_afterlife_lists_avatars_and_messages_the_named_avatar():
    listing = await _afterlife_call(_tool_call(TOOL_LIST_AVATARS))
    assert listing["result"]["structuredContent"]["avatars"][0]["assistant_id"] == "assistant-1"

    backend = RecordingBackend()
    reply = await _afterlife_call(
        _tool_call(TOOL_MESSAGE_AVATAR, {"assistant_id": "assistant-1", "message": "Hi"}),
        backend=backend,
    )
    assert reply["result"]["structuredContent"]["thread_id"] == "thread-1"
    assert backend.messages == [("Hi", None, None)]


@pytest.mark.asyncio
async def test_afterlife_tool_errors_for_missing_unreachable_and_not_created_avatars():
    missing = await _afterlife_call(_tool_call(TOOL_MESSAGE_AVATAR, {"message": "Hi"}))
    assert missing["result"]["isError"] is True

    unreachable = await _afterlife_call(
        _tool_call(TOOL_MESSAGE_AVATAR, {"assistant_id": "x", "message": "Hi"}),
        unreachable=True,
    )
    assert unreachable["result"]["isError"] is True

    backend = RecordingBackend()
    refused = await _afterlife_call(
        _tool_call(TOOL_UPLOAD_MEDIA, {"assistant_id": "assistant-1", "urls": ["https://example.com"]}),
        identity=_identity(caller_may_upload=False),
        backend=backend,
    )
    assert refused["result"]["isError"] is True
    assert backend.uploads == []
