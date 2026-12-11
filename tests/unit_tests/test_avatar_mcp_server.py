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

    async def research_status(self, job_id):
        return {"job_id": job_id, "status": "running"}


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
        "get_research_status",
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


# --- Afterlife: one server address, one avatar per connection ------------------

from src.anubis.utils.avatar_mcp.afterlife_oauth import (  # noqa: E402
    authorization_server_metadata,
    pkce_challenge_matches,
    protected_resource_metadata,
    redirect_address_is_acceptable,
    redirect_address_with_parameters,
    render_sign_in_page,
    unauthorized_challenge,
    validated_client_registration,
)
from src.anubis.utils.avatar_mcp.server import (  # noqa: E402
    TOOL_CONNECT_AVATAR,
    TOOL_CREATE_AVATAR,
    TOOL_GET_RESEARCH_STATUS,
    TOOL_LIST_AVATARS,
    AfterlifeConnectedAvatar,
    handle_afterlife_setup_request,
)


class RecordingSetupBackend:
    def __init__(self, refusal: str | None = None) -> None:
        self.refusal = refusal
        self.connected: list[str] = []
        self.created: list[tuple] = []

    async def list_avatars(self):
        return [{"assistant_id": "assistant-1", "name": "Evan Woods"}]

    async def connect_avatar(self, assistant_id):
        if self.refusal:
            raise AvatarMcpBackendError(self.refusal)
        self.connected.append(assistant_id)
        return AfterlifeConnectedAvatar(identity=_identity(), icon_png_base64="aWNvbg==")

    async def create_avatar(self, name, description, research_hint):
        self.created.append((name, description, research_hint))
        return AfterlifeConnectedAvatar(
            identity=_identity(), research_job={"job_id": "research-1"}
        )


async def _setup_call(body, backend=None):
    return await handle_afterlife_setup_request(
        body, backend=backend or RecordingSetupBackend()
    )


@pytest.mark.asyncio
async def test_a_new_afterlife_connection_is_named_afterlife_and_offers_setup_tools():
    initialize = await _setup_call(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}
    )
    assert initialize["result"]["serverInfo"]["title"] == "Afterlife"
    listing = await _setup_call({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    tool_names = [tool["name"] for tool in listing["result"]["tools"]]
    assert tool_names[:4] == [
        "establish_identity",
        TOOL_CREATE_AVATAR,
        TOOL_LIST_AVATARS,
        TOOL_CONNECT_AVATAR,
    ]
    assert TOOL_MESSAGE_AVATAR in tool_names
    assert "establish_identity" in initialize["result"]["instructions"]


@pytest.mark.asyncio
async def test_establish_identity_lists_the_avatars_and_the_two_choices():
    response = await _setup_call(_tool_call("establish_identity"))
    identity_state = response["result"]["structuredContent"]
    assert identity_state["identity_established"] is False
    assert identity_state["existing_avatars"][0]["assistant_id"] == "assistant-1"
    assert identity_state["choices"] == [TOOL_CREATE_AVATAR, TOOL_CONNECT_AVATAR]
    bound = await _call(_tool_call("establish_identity"))
    assert bound["result"]["structuredContent"]["identity_established"] is True


@pytest.mark.asyncio
async def test_the_afterlife_logo_is_the_icon_until_a_reference_image_exists():
    from src.anubis.utils.avatar_mcp.server import afterlife_icons

    logo_icons = afterlife_icons("https://api.example/afterlife/icon.png")
    setup = await handle_afterlife_setup_request(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize"},
        backend=RecordingSetupBackend(),
        icons=logo_icons,
    )
    assert setup["result"]["serverInfo"]["icons"] == logo_icons
    import dataclasses

    identity = dataclasses.replace(_identity(), fallback_icons=logo_icons)
    bound = await _call({"jsonrpc": "2.0", "id": 1, "method": "initialize"}, identity=identity)
    assert bound["result"]["serverInfo"]["icons"] == logo_icons
    profile = await _call(_tool_call(TOOL_GET_AVATAR_PROFILE), identity=identity)
    assert profile["result"]["structuredContent"]["has_reference_image"] is False


@pytest.mark.asyncio
async def test_an_avatar_tool_before_an_avatar_is_connected_is_a_tool_error():
    response = await _setup_call(_tool_call(TOOL_MESSAGE_AVATAR, {"message": "Hi"}))
    assert response["result"]["isError"] is True
    assert "create_avatar" in response["result"]["content"][0]["text"]


@pytest.mark.asyncio
async def test_connect_avatar_binds_and_returns_the_reference_image():
    backend = RecordingSetupBackend()
    response = await _setup_call(
        _tool_call(TOOL_CONNECT_AVATAR, {"assistant_id": "assistant-1"}), backend
    )
    assert backend.connected == ["assistant-1"]
    assert response["result"]["structuredContent"]["connected"] is True
    assert response["result"]["content"][1] == {
        "type": "image",
        "data": "aWNvbg==",
        "mimeType": "image/png",
    }


@pytest.mark.asyncio
async def test_create_avatar_passes_the_research_hint_and_reports_the_research_job():
    backend = RecordingSetupBackend()
    response = await _setup_call(
        _tool_call(
            TOOL_CREATE_AVATAR,
            {"name": "Ada Lovelace", "research_hint": "mathematician"},
        ),
        backend,
    )
    assert backend.created == [("Ada Lovelace", None, "mathematician")]
    summary = response["result"]["structuredContent"]
    assert summary["created"] is True
    assert summary["research_job"] == {"job_id": "research-1"}
    missing_name = await _setup_call(_tool_call(TOOL_CREATE_AVATAR, {}), backend)
    assert missing_name["result"]["isError"] is True


@pytest.mark.asyncio
async def test_a_refused_connection_is_a_tool_error():
    response = await _setup_call(
        _tool_call(TOOL_CONNECT_AVATAR, {"assistant_id": "x"}),
        RecordingSetupBackend(refusal="The avatar was not found for the API key."),
    )
    assert response["result"]["isError"] is True


@pytest.mark.asyncio
async def test_a_bound_connection_refuses_the_setup_tools_and_names_the_avatar():
    for setup_tool_name in (TOOL_CREATE_AVATAR, TOOL_CONNECT_AVATAR, TOOL_LIST_AVATARS):
        response = await _call(_tool_call(setup_tool_name, {"name": "Someone"}))
        assert response["result"]["isError"] is True
        assert "new Grok bot" in response["result"]["content"][0]["text"]


@pytest.mark.asyncio
async def test_the_creator_can_follow_the_research_of_the_avatar():
    response = await _call(_tool_call(TOOL_GET_RESEARCH_STATUS, {"job_id": "research-1"}))
    assert response["result"]["structuredContent"]["status"] == "running"


@pytest.mark.asyncio
async def test_get_avatar_profile_attaches_the_reference_image():
    icons = avatar_icons(reference_image_icon_data_uri(_portrait_data_uri()))
    response = await _call(
        _tool_call(TOOL_GET_AVATAR_PROFILE), identity=_identity(icons=icons)
    )
    assert response["result"]["content"][1]["type"] == "image"


def test_pkce_s256_verification():
    # RFC 7636 appendix B.
    verifier = "dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk"
    challenge = "E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM"
    assert pkce_challenge_matches(verifier, challenge)
    assert not pkce_challenge_matches(verifier + "x", challenge)
    assert not pkce_challenge_matches("", challenge)


def test_redirect_addresses_must_be_https_or_loopback():
    assert redirect_address_is_acceptable("https://grok.example/callback")
    assert redirect_address_is_acceptable("http://127.0.0.1:8123/callback")
    assert not redirect_address_is_acceptable("http://grok.example/callback")
    assert not redirect_address_is_acceptable("https://grok.example/callback#fragment")
    assert not redirect_address_is_acceptable("javascript:alert(1)")


def test_client_registration_is_validated():
    registration = validated_client_registration(
        {"client_name": "Grok", "redirect_uris": ["https://grok.example/callback"]}
    )
    assert registration["redirect_addresses"] == ["https://grok.example/callback"]
    for bad_registration in (None, {}, {"redirect_uris": []}, {"redirect_uris": ["http://evil.example"]}):
        with pytest.raises(ValueError):
            validated_client_registration(bad_registration)


def test_the_redirect_keeps_the_existing_query_and_adds_the_answer():
    redirect = redirect_address_with_parameters(
        "https://grok.example/callback?tenant=1", {"code": "abc", "state": None}
    )
    assert redirect == "https://grok.example/callback?tenant=1&code=abc"


def test_the_metadata_points_at_the_afterlife_sign_in():
    base_url = "https://api.example"
    assert protected_resource_metadata(base_url)["authorization_servers"] == [base_url]
    metadata = authorization_server_metadata(base_url)
    assert metadata["authorization_endpoint"] == f"{base_url}/afterlife/oauth/authorize"
    assert metadata["code_challenge_methods_supported"] == ["S256"]
    assert (
        f'resource_metadata="{base_url}/.well-known/oauth-protected-resource/afterlife/mcp"'
        in unauthorized_challenge(base_url)
    )


def test_the_sign_in_page_escapes_the_client_name_and_offers_one_click():
    page = render_sign_in_page(
        authorization_request_identifier="request-1",
        client_name="<script>alert(1)</script>",
    )
    assert "<script>alert(1)</script>" not in page
    assert 'type="password"' in page
    one_click_page = render_sign_in_page(
        authorization_request_identifier="request-1",
        client_name="Grok",
        signed_in_email="person@example.com",
    )
    assert 'value="continue"' in one_click_page
    assert 'type="password"' not in one_click_page


# --- Afterlife directory: a bound connection lists and creates other avatars ----


class RecordingDirectoryBackend:
    def __init__(self) -> None:
        self.created: list[tuple] = []

    async def list_avatars(self):
        return [
            {
                "assistant_id": "assistant-2",
                "name": "Mom",
                "connector_address": "https://api.example/afterlife/mcp/assistant-2",
            }
        ]

    async def create_avatar_for_new_grok_bot(self, name, description, research_hint):
        self.created.append((name, description, research_hint))
        return {
            "created": True,
            "assistant_id": "assistant-3",
            "name": name,
            "connector_address": "https://api.example/afterlife/mcp/assistant-3",
        }


async def _directory_call(body, directory=None):
    return await handle_avatar_mcp_request(
        body,
        identity=_identity(),
        backend=RecordingBackend(),
        afterlife_directory=directory or RecordingDirectoryBackend(),
    )


@pytest.mark.asyncio
async def test_a_bound_afterlife_connection_also_lists_and_creates_avatars():
    listing = await _directory_call({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    tool_names = {tool["name"] for tool in listing["result"]["tools"]}
    assert {TOOL_MESSAGE_AVATAR, TOOL_UPLOAD_MEDIA, TOOL_CREATE_AVATAR, TOOL_LIST_AVATARS} <= tool_names
    assert TOOL_CONNECT_AVATAR not in tool_names


@pytest.mark.asyncio
async def test_creating_an_avatar_from_a_bound_bot_names_the_address_of_a_new_grok_bot():
    directory = RecordingDirectoryBackend()
    response = await _directory_call(
        _tool_call(TOOL_CREATE_AVATAR, {"name": "Marshall"}), directory
    )
    assert directory.created == [("Marshall", None, None)]
    created = response["result"]["structuredContent"]
    assert created["connector_address"] == "https://api.example/afterlife/mcp/assistant-3"
    assert "new Grok bot" in created["next_step"]
    assert created["connector_address"] in response["result"]["content"][0]["text"]


@pytest.mark.asyncio
async def test_connecting_another_avatar_from_a_bound_bot_answers_with_the_address():
    response = await _directory_call(
        _tool_call(TOOL_CONNECT_AVATAR, {"assistant_id": "assistant-2"})
    )
    assert response["result"]["isError"] is False
    assert (
        response["result"]["structuredContent"]["connector_address"]
        == "https://api.example/afterlife/mcp/assistant-2"
    )
    missing = await _directory_call(_tool_call(TOOL_CONNECT_AVATAR, {"assistant_id": "nope"}))
    assert missing["result"]["isError"] is True


@pytest.mark.asyncio
async def test_upload_media_takes_text_read_through_another_connector():
    backend = RecordingBackend()
    response = await _call(
        _tool_call(
            TOOL_UPLOAD_MEDIA,
            {
                "documents": [
                    {
                        "title": "GitHub pinned repositories",
                        "text": "CRCNS: motor cortex data.",
                        "source": "GitHub connector",
                    }
                ]
            },
        ),
        backend=backend,
    )
    assert response["result"]["isError"] is False
    urls, files = backend.uploads[0]
    assert urls == []
    assert files[0].filename == "GitHub_pinned_repositories.txt"
    assert files[0].mime_type == "text/plain"
    assert files[0].content.decode().startswith(
        "GitHub pinned repositories (source: GitHub connector)\n\nCRCNS"
    )
    malformed = await _call(_tool_call(TOOL_UPLOAD_MEDIA, {"documents": [{"title": "x"}]}))
    assert malformed["result"]["isError"] is True


def test_initialize_instructions_make_the_grok_bot_become_the_avatar_on_connection():
    from src.anubis.utils.avatar_mcp.server import mcp_initialize_result

    instructions = mcp_initialize_result(_identity())["instructions"]

    assert "This Grok bot IS Evan Woods" in instructions
    assert "without waiting to be asked" in instructions
    assert "never reach Evan Woods or any other avatar through a script" in instructions
    # Without the Afterlife directory the directory tools are not offered,
    # so the instructions do not name the directory tools.
    assert "list_avatars" not in instructions


def test_initialize_instructions_name_the_directory_only_when_offered():
    from src.anubis.utils.avatar_mcp.server import mcp_initialize_result

    instructions = mcp_initialize_result(_identity(), offers_directory=True)["instructions"]

    assert "list_avatars" in instructions
    assert "this Grok bot stays Evan Woods" in instructions


def test_new_grok_bot_instruction_forbids_relaying_through_a_script_or_an_api_key():
    from src.anubis.utils.avatar_mcp.server import new_grok_bot_instruction

    instruction = new_grok_bot_instruction("Mom", "https://api.example/afterlife/mcp/mom-id")

    assert "Never relay to Mom through a script, an API key" in instruction
    assert "add https://api.example/afterlife/mcp/mom-id as a connector," in instruction
    assert "asks for no sign-in and no API key" in instruction


def test_signed_picture_address_is_valid_only_for_the_avatar_and_before_expiry():
    from src.anubis.utils.avatar_mcp.afterlife_oauth import (
        PICTURE_ADDRESS_MINIMUM_LIFETIME_SECONDS,
        picture_address_expiry,
        picture_signature,
        picture_signature_is_valid,
    )

    now_seconds = 1_800_000_123.0
    expires = picture_address_expiry(now_seconds)
    signature = picture_signature("server-secret", "mom-id", expires)

    assert expires - now_seconds >= PICTURE_ADDRESS_MINIMUM_LIFETIME_SECONDS
    assert expires % (24 * 3600) == 0
    assert picture_signature_is_valid("server-secret", "mom-id", str(expires), signature, now_seconds)
    assert not picture_signature_is_valid("server-secret", "evan-id", expires, signature, now_seconds)
    assert not picture_signature_is_valid("other-secret", "mom-id", expires, signature, now_seconds)
    assert not picture_signature_is_valid("server-secret", "mom-id", expires, signature, expires + 1)
    assert not picture_signature_is_valid("server-secret", "mom-id", "soon", signature, now_seconds)


def test_new_grok_bot_instruction_names_the_picture_address():
    from src.anubis.utils.avatar_mcp.server import new_grok_bot_instruction

    instruction = new_grok_bot_instruction(
        "Mom", "https://api.example/afterlife/mcp/mom-id", "https://api.example/picture"
    )

    assert "Set the picture of the new Grok bot from https://api.example/picture" in instruction


def test_bot_link_credential_is_accepted_only_when_signed_by_the_server():
    from src.anubis.utils.avatar_mcp.afterlife_oauth import (
        bot_link_credential,
        bot_link_identifier,
    )

    credential = bot_link_credential("server-secret", "link-1")

    assert bot_link_identifier("server-secret", credential) == "link-1"
    assert bot_link_identifier("other-secret", credential) is None
    assert bot_link_identifier("server-secret", "link-2." + credential.partition(".")[2]) is None
    assert bot_link_identifier("server-secret", "link-1") is None
    assert bot_link_identifier("server-secret", "") is None
