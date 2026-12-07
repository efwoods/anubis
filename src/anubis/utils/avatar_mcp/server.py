"""In-process Streamable HTTP MCP server that serves one avatar to an outside assistant.

Mounted at ``POST /mcp/avatar/{assistant_id}``. A Grok bot (or any other MCP
client) adds the address as a custom connector and sends the account API key
in the ``API-KEY`` header or as ``Authorization: Bearer <API key>``.

One endpoint serves one avatar, so the MCP ``serverInfo`` carries the name of
the avatar and the reference image of the avatar as the server icon: a client
that reads ``serverInfo.icons`` shows the portrait of the avatar with no manual
icon upload.

Every tool is a thin wrapper around an existing API route (``AvatarMcpBackend``),
so a message or an upload sent through the MCP endpoint passes the same tier
gate, allotment, rate limit, moderation and Stripe meter as a message or an
upload sent from the web application. The module holds no HTTP code and no
store code; the API layer supplies the backend.
"""

from __future__ import annotations

import base64
import binascii
import io
import json
import logging
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

logger = logging.getLogger(__name__)

# Newest first. The server answers with the protocol version the client asked
# for when the server supports the requested version, otherwise with the newest.
SUPPORTED_PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")

AVATAR_MCP_SERVER_VERSION = "1.0.0"
AVATAR_ICON_EDGE_PIXELS = 256

TOOL_MESSAGE_AVATAR = "message_avatar"
TOOL_UPLOAD_MEDIA = "upload_media"
TOOL_GET_UPLOAD_STATUS = "get_upload_status"
TOOL_GET_AVATAR_PROFILE = "get_avatar_profile"

JSON_RPC_PARSE_ERROR = -32700
JSON_RPC_INVALID_REQUEST = -32600
JSON_RPC_METHOD_NOT_FOUND = -32601
JSON_RPC_INVALID_PARAMS = -32602


class AvatarMcpBackendError(Exception):
    """An API route refused or failed a tool call; the message is safe to show."""


class AvatarMcpBackend(Protocol):
    """The three API routes the MCP tools wrap. The API layer implements the backend."""

    async def send_message(
        self, message: str, thread_id: str | None, your_name: str | None
    ) -> dict[str, Any]: ...

    async def upload_media(
        self, urls: list[str], files: list["InlineMediaFile"]
    ) -> dict[str, Any]: ...

    async def upload_status(self, job_id: str) -> dict[str, Any]: ...


@dataclass(frozen=True)
class InlineMediaFile:
    """One file an MCP client sent inside a tool call."""

    filename: str
    mime_type: str
    content: bytes


@dataclass(frozen=True)
class AvatarMcpIdentity:
    """What the MCP endpoint says about the avatar the endpoint serves."""

    assistant_id: str
    name: str
    description: str = ""
    is_public: bool = False
    is_personal_avatar: bool = False
    caller_may_upload: bool = False
    icons: list[dict[str, Any]] = field(default_factory=list)
    website_url: str | None = None


def avatar_server_name(avatar_name: str) -> str:
    """Machine name of the MCP server: ``neural-nexus-`` plus a slug of the avatar name."""
    slug = re.sub(r"[^a-z0-9]+", "-", (avatar_name or "").lower()).strip("-")
    return f"neural-nexus-{slug}" if slug else "neural-nexus-avatar"


def reference_image_icon_data_uri(
    reference_image_data: str | None, edge_pixels: int = AVATAR_ICON_EDGE_PIXELS
) -> str | None:
    """Turn the stored reference image into a small square PNG ``data:`` URI.

    The stored reference image is a full-size portrait, often several megabytes.
    An MCP ``initialize`` result carrying the full portrait would be megabytes
    on every connection, so the portrait is centre-cropped to a square and
    scaled to ``edge_pixels``. A reference image stored as an ``http(s)``
    address is returned unchanged, because an MCP icon ``src`` may be an
    address. An unreadable reference image yields ``None``: the avatar is then
    served with no icon instead of failing the connection.
    """
    reference_text = str(reference_image_data or "").strip()
    if not reference_text:
        return None
    if reference_text.startswith(("http://", "https://")):
        return reference_text
    encoded_image = reference_text
    if reference_text.startswith("data:"):
        _, separator, encoded_image = reference_text.partition(",")
        if not separator:
            return None
    try:
        image_bytes = base64.b64decode(encoded_image, validate=False)
        from PIL import Image, ImageOps

        with Image.open(io.BytesIO(image_bytes)) as portrait:
            upright_portrait = ImageOps.exif_transpose(portrait).convert("RGB")
            square_icon = ImageOps.fit(
                upright_portrait,
                (edge_pixels, edge_pixels),
                method=Image.Resampling.LANCZOS,
                # Portraits keep the face in the upper part of the frame.
                centering=(0.5, 0.35),
            )
            icon_buffer = io.BytesIO()
            square_icon.save(icon_buffer, format="PNG", optimize=True)
    except Exception as icon_error:  # noqa: BLE001 - an icon must never fail a connection
        logger.debug("Reference image could not become an MCP icon: %s", icon_error)
        return None
    encoded_icon = base64.b64encode(icon_buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded_icon}"


def icon_png_bytes(icon_data_uri: str | None) -> bytes | None:
    """PNG bytes of an icon ``data:`` URI, or ``None`` for an address or no icon."""
    if not icon_data_uri or not icon_data_uri.startswith("data:image/png;base64,"):
        return None
    try:
        return base64.b64decode(icon_data_uri.partition(",")[2])
    except (binascii.Error, ValueError):
        return None


def avatar_icons(
    icon_source: str | None,
    public_icon_url: str | None = None,
    edge_pixels: int = AVATAR_ICON_EDGE_PIXELS,
) -> list[dict[str, Any]]:
    """MCP ``icons`` entries for the avatar, the public address first when one exists.

    Some MCP clients fetch only ``https`` icon addresses and some accept a
    ``data:`` URI, so a public avatar offers both forms of the same portrait.
    """
    icons: list[dict[str, Any]] = []
    if not icon_source:
        return icons
    if icon_source.startswith("data:"):
        size_entry = {"mimeType": "image/png", "sizes": [f"{edge_pixels}x{edge_pixels}"]}
        if public_icon_url:
            icons.append({"src": public_icon_url, **size_entry})
        icons.append({"src": icon_source, **size_entry})
    else:
        icons.append({"src": icon_source})
    return icons


def negotiated_protocol_version(requested_version: Any) -> str:
    """The requested protocol version when supported, otherwise the newest supported."""
    if isinstance(requested_version, str) and requested_version in SUPPORTED_PROTOCOL_VERSIONS:
        return requested_version
    return SUPPORTED_PROTOCOL_VERSIONS[0]


def mcp_initialize_result(
    identity: AvatarMcpIdentity, requested_version: Any = None
) -> dict[str, Any]:
    """JSON-RPC ``initialize`` result naming the avatar and carrying the avatar icon."""
    server_info: dict[str, Any] = {
        "name": avatar_server_name(identity.name),
        "title": identity.name or "Neural Nexus avatar",
        "version": AVATAR_MCP_SERVER_VERSION,
    }
    if identity.icons:
        server_info["icons"] = identity.icons
    if identity.website_url:
        server_info["websiteUrl"] = identity.website_url
    upload_sentence = (
        f" Call {TOOL_UPLOAD_MEDIA} to teach {identity.name} from files or web"
        f" addresses, then {TOOL_GET_UPLOAD_STATUS} to follow the upload."
        if identity.caller_may_upload
        else ""
    )
    return {
        "protocolVersion": negotiated_protocol_version(requested_version),
        "capabilities": {"tools": {"listChanged": False}},
        "serverInfo": server_info,
        "instructions": (
            f"{identity.name} is a Neural Nexus avatar: a reconstruction of a"
            f" person built from the media of the person. Call {TOOL_MESSAGE_AVATAR}"
            f" to talk with {identity.name} and relay the reply of {identity.name}"
            f" word for word. Pass the returned thread_id on the next call to"
            f" continue the same conversation.{upload_sentence}"
        ),
    }


def avatar_tool_descriptors(identity: AvatarMcpIdentity) -> list[dict[str, Any]]:
    """MCP tool descriptors. The upload tools appear only for the creator of the avatar."""
    avatar_name = identity.name or "the avatar"
    descriptors: list[dict[str, Any]] = [
        {
            "name": TOOL_MESSAGE_AVATAR,
            "title": f"Message {avatar_name}",
            "description": (
                f"Send one message to {avatar_name} and return the reply of"
                f" {avatar_name}. The reply is written in the voice of"
                f" {avatar_name}; relay the reply word for word. Pass the"
                " thread_id of an earlier reply to continue the same conversation;"
                " omit thread_id to start a new conversation."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "message": {
                        "type": "string",
                        "description": f"The message to send to {avatar_name}.",
                    },
                    "thread_id": {
                        "type": "string",
                        "description": "Conversation to continue. Omit to start a new conversation.",
                    },
                    "your_name": {
                        "type": "string",
                        "description": f"Name of the person talking with {avatar_name}.",
                    },
                },
                "required": ["message"],
            },
            "annotations": {"readOnlyHint": False, "openWorldHint": False},
        },
        {
            "name": TOOL_GET_AVATAR_PROFILE,
            "title": f"Profile of {avatar_name}",
            "description": (
                f"Return the name, the description and the sharing state of"
                f" {avatar_name}, and whether the caller may upload media."
            ),
            "inputSchema": {"type": "object", "properties": {}},
            "annotations": {"readOnlyHint": True, "openWorldHint": False},
        },
    ]
    if identity.caller_may_upload:
        descriptors.extend(
            [
                {
                    "name": TOOL_UPLOAD_MEDIA,
                    "title": f"Upload media to {avatar_name}",
                    "description": (
                        f"Add media to the identity of {avatar_name}: text, audio,"
                        " images, video, PDF, CSV, or web addresses (pages, YouTube"
                        " videos and playlists, posts). Give web addresses in urls,"
                        " and files a person attached in files as base64. The"
                        " upload is processed in the background; the tool returns a"
                        f" job_id to pass to {TOOL_GET_UPLOAD_STATUS}."
                    ),
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "urls": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Web addresses to read.",
                            },
                            "files": {
                                "type": "array",
                                "description": "Files to upload.",
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "filename": {"type": "string"},
                                        "mime_type": {"type": "string"},
                                        "data_base64": {
                                            "type": "string",
                                            "description": "Content of the file, base64 encoded.",
                                        },
                                    },
                                    "required": ["filename", "data_base64"],
                                },
                            },
                        },
                    },
                    "annotations": {"readOnlyHint": False, "openWorldHint": True},
                },
                {
                    "name": TOOL_GET_UPLOAD_STATUS,
                    "title": "Upload status",
                    "description": (
                        f"Return the progress of an upload started with {TOOL_UPLOAD_MEDIA}."
                    ),
                    "inputSchema": {
                        "type": "object",
                        "properties": {"job_id": {"type": "string"}},
                        "required": ["job_id"],
                    },
                    "annotations": {"readOnlyHint": True, "openWorldHint": False},
                },
            ]
        )
    return descriptors


def decode_inline_media_files(
    raw_files: Any, maximum_total_bytes: int
) -> list[InlineMediaFile]:
    """Decode the ``files`` argument of ``upload_media``; raise ``ValueError`` when malformed."""
    if raw_files in (None, ""):
        return []
    if not isinstance(raw_files, list):
        raise ValueError("files must be a list.")
    inline_files: list[InlineMediaFile] = []
    total_bytes = 0
    for position, raw_file in enumerate(raw_files):
        if not isinstance(raw_file, dict):
            raise ValueError(f"files[{position}] must be an object.")
        filename = str(raw_file.get("filename") or "").strip()
        encoded_content = str(raw_file.get("data_base64") or "")
        if not filename or not encoded_content:
            raise ValueError(f"files[{position}] needs filename and data_base64.")
        if encoded_content.startswith("data:"):
            encoded_content = encoded_content.partition(",")[2]
        try:
            content = base64.b64decode(encoded_content, validate=True)
        except (binascii.Error, ValueError) as decode_error:
            raise ValueError(
                f"files[{position}].data_base64 is not valid base64."
            ) from decode_error
        total_bytes += len(content)
        if maximum_total_bytes > 0 and total_bytes > maximum_total_bytes:
            raise ValueError(
                f"The files exceed the inline upload limit of {maximum_total_bytes}"
                " bytes. Upload a larger file by giving a web address in urls."
            )
        inline_files.append(
            InlineMediaFile(
                filename=filename.replace("/", "_").replace("\\", "_"),
                mime_type=str(raw_file.get("mime_type") or "application/octet-stream"),
                content=content,
            )
        )
    return inline_files


async def handle_avatar_mcp_request(
    body: Any,
    *,
    identity: AvatarMcpIdentity,
    backend: AvatarMcpBackend,
    maximum_inline_file_bytes: int = 0,
) -> dict[str, Any] | list[dict[str, Any]] | None:
    """Dispatch one JSON-RPC MCP message, or a batch of JSON-RPC MCP messages.

    Returns ``None`` when the message was a notification (or a batch holding
    only notifications): the HTTP layer then answers ``202 Accepted`` with no body.
    """
    if isinstance(body, list):
        if not body:
            return _error(None, JSON_RPC_INVALID_REQUEST, "Empty batch.")
        responses = [
            response
            for response in [
                await _handle_one(
                    message,
                    identity=identity,
                    backend=backend,
                    maximum_inline_file_bytes=maximum_inline_file_bytes,
                )
                for message in body
            ]
            if response is not None
        ]
        return responses or None
    return await _handle_one(
        body,
        identity=identity,
        backend=backend,
        maximum_inline_file_bytes=maximum_inline_file_bytes,
    )


async def _handle_one(
    message: Any,
    *,
    identity: AvatarMcpIdentity,
    backend: AvatarMcpBackend,
    maximum_inline_file_bytes: int,
) -> dict[str, Any] | None:
    if not isinstance(message, dict):
        return _error(None, JSON_RPC_INVALID_REQUEST, "A JSON-RPC message must be an object.")
    request_id = message.get("id")
    method = str(message.get("method") or "")
    params = message.get("params") if isinstance(message.get("params"), dict) else {}
    is_notification = "id" not in message

    if is_notification:
        # ``notifications/initialized`` and every other notification need no answer.
        return None
    if method == "initialize":
        return _result(
            request_id, mcp_initialize_result(identity, params.get("protocolVersion"))
        )
    if method == "ping":
        return _result(request_id, {})
    if method == "tools/list":
        return _result(request_id, {"tools": avatar_tool_descriptors(identity)})
    if method == "tools/call":
        return await _call_tool(
            request_id,
            params,
            identity=identity,
            backend=backend,
            maximum_inline_file_bytes=maximum_inline_file_bytes,
        )
    return _error(request_id, JSON_RPC_METHOD_NOT_FOUND, f"Unknown method: {method}")


async def _call_tool(
    request_id: Any,
    params: dict[str, Any],
    *,
    identity: AvatarMcpIdentity,
    backend: AvatarMcpBackend,
    maximum_inline_file_bytes: int,
) -> dict[str, Any]:
    tool_name = str(params.get("name") or "")
    arguments = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
    offered_tool_names = {
        descriptor["name"] for descriptor in avatar_tool_descriptors(identity)
    }
    if tool_name not in offered_tool_names:
        return _error(request_id, JSON_RPC_INVALID_PARAMS, f"Unknown tool: {tool_name}")

    try:
        if tool_name == TOOL_MESSAGE_AVATAR:
            message_text = str(arguments.get("message") or "").strip()
            if not message_text:
                return _tool_failure(request_id, "message is required.")
            reply = await backend.send_message(
                message_text,
                _optional_text(arguments.get("thread_id")),
                _optional_text(arguments.get("your_name")),
            )
            reply_text = str(reply.get("content") or "")
            return _tool_success(
                request_id,
                reply_text,
                {
                    "reply": reply_text,
                    "thread_id": reply.get("thread_id"),
                    "avatar_name": identity.name,
                },
            )
        if tool_name == TOOL_GET_AVATAR_PROFILE:
            profile = {
                "assistant_id": identity.assistant_id,
                "name": identity.name,
                "description": identity.description,
                "is_public": identity.is_public,
                "is_personal_avatar": identity.is_personal_avatar,
                "has_reference_image": bool(identity.icons),
                "caller_may_upload": identity.caller_may_upload,
            }
            return _tool_success(request_id, json.dumps(profile), profile)
        if tool_name == TOOL_UPLOAD_MEDIA:
            raw_urls = arguments.get("urls") or []
            if isinstance(raw_urls, str):
                raw_urls = [raw_urls]
            urls = [str(url).strip() for url in raw_urls if str(url).strip()]
            try:
                inline_files = decode_inline_media_files(
                    arguments.get("files"), maximum_inline_file_bytes
                )
            except ValueError as argument_error:
                return _tool_failure(request_id, str(argument_error))
            if not urls and not inline_files:
                return _tool_failure(request_id, "Give at least one entry in urls or files.")
            upload = await backend.upload_media(urls, inline_files)
            return _tool_success(request_id, json.dumps(upload), upload)
        if tool_name == TOOL_GET_UPLOAD_STATUS:
            job_id = str(arguments.get("job_id") or "").strip()
            if not job_id:
                return _tool_failure(request_id, "job_id is required.")
            status = await backend.upload_status(job_id)
            return _tool_success(request_id, json.dumps(status), status)
    except AvatarMcpBackendError as backend_error:
        return _tool_failure(request_id, str(backend_error))
    return _error(request_id, JSON_RPC_INVALID_PARAMS, f"Unknown tool: {tool_name}")


def _optional_text(raw_text: Any) -> str | None:
    text = str(raw_text or "").strip()
    return text or None


def _tool_success(
    request_id: Any, text: str, structured_content: dict[str, Any]
) -> dict[str, Any]:
    return _result(
        request_id,
        {
            "content": [{"type": "text", "text": text}],
            "structuredContent": structured_content,
            "isError": False,
        },
    )


def _tool_failure(request_id: Any, text: str) -> dict[str, Any]:
    # A failed tool call is a successful JSON-RPC response flagged ``isError``,
    # so the calling model reads the reason and can correct the call.
    return _result(
        request_id, {"content": [{"type": "text", "text": text}], "isError": True}
    )


def _result(request_id: Any, result: Any) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def _error(request_id: Any, code: int, message: str) -> dict[str, Any]:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {"code": code, "message": message},
    }


# ---------------------------------------------------------------------------
# Afterlife: one server address for every avatar (the app directory listing)
# ---------------------------------------------------------------------------
#
# An app directory lists ONE server address, while ``/mcp/avatar/{assistant_id}``
# is one address per avatar. The Afterlife server therefore offers the same
# four avatar tools with an ``assistant_id`` argument, plus ``list_avatars`` so
# the calling model can find the ``assistant_id`` of an avatar by name.

AFTERLIFE_SERVER_NAME = "afterlife"
AFTERLIFE_SERVER_TITLE = "Afterlife"
TOOL_LIST_AVATARS = "list_avatars"

AfterlifeAvatarResolver = Callable[
    [str], Awaitable[tuple[AvatarMcpIdentity, AvatarMcpBackend]]
]
AfterlifeAvatarLister = Callable[[], Awaitable[list[dict[str, Any]]]]


def afterlife_initialize_result(
    requested_version: Any = None,
    icons: list[dict[str, Any]] | None = None,
    website_url: str | None = None,
) -> dict[str, Any]:
    """JSON-RPC ``initialize`` result of the Afterlife server."""
    server_info: dict[str, Any] = {
        "name": AFTERLIFE_SERVER_NAME,
        "title": AFTERLIFE_SERVER_TITLE,
        "version": AVATAR_MCP_SERVER_VERSION,
    }
    if icons:
        server_info["icons"] = icons
    if website_url:
        server_info["websiteUrl"] = website_url
    return {
        "protocolVersion": negotiated_protocol_version(requested_version),
        "capabilities": {"tools": {"listChanged": False}},
        "serverInfo": server_info,
        "instructions": (
            "Afterlife serves Neural Nexus avatars: reconstructions of people"
            " built from the media of each person. Call"
            f" {TOOL_LIST_AVATARS} to find the assistant_id of an avatar, then"
            f" call {TOOL_MESSAGE_AVATAR} with the assistant_id to talk with"
            " the avatar and relay the reply of the avatar word for word. Pass"
            " the returned thread_id on the next call to continue the same"
            f" conversation. The creator of an avatar calls {TOOL_UPLOAD_MEDIA}"
            " to teach the avatar from files or web addresses, then"
            f" {TOOL_GET_UPLOAD_STATUS} to follow the upload. Every tool call"
            " needs the Neural Nexus account API key in the API-KEY header."
        ),
    }


def afterlife_tool_descriptors() -> list[dict[str, Any]]:
    """MCP tool descriptors of the Afterlife server.

    The descriptors are the per-avatar descriptors with a required
    ``assistant_id`` argument added. The upload tools are always listed,
    because the Afterlife server does not know which avatar a call will name;
    a call to an upload tool by a caller who is not the creator of the named
    avatar is answered with a tool error.
    """
    any_avatar_identity = AvatarMcpIdentity(
        assistant_id="",
        name="the avatar",
        description="",
        is_public=False,
        is_personal_avatar=False,
        caller_may_upload=True,
    )
    descriptors: list[dict[str, Any]] = [
        {
            "name": TOOL_LIST_AVATARS,
            "title": "List avatars",
            "description": (
                "List the avatars the caller can talk with: every avatar the"
                " caller created and every public avatar. Each entry carries"
                " the assistant_id the other tools take, the name, the"
                " description, and whether the caller created the avatar."
            ),
            "inputSchema": {"type": "object", "properties": {}},
            "annotations": {"readOnlyHint": True, "openWorldHint": False},
        }
    ]
    for avatar_descriptor in avatar_tool_descriptors(any_avatar_identity):
        input_schema = avatar_descriptor["inputSchema"]
        descriptors.append(
            {
                **avatar_descriptor,
                "inputSchema": {
                    **input_schema,
                    "properties": {
                        "assistant_id": {
                            "type": "string",
                            "description": (
                                "The assistant_id of the avatar, as returned by"
                                f" {TOOL_LIST_AVATARS}."
                            ),
                        },
                        **input_schema.get("properties", {}),
                    },
                    "required": ["assistant_id", *input_schema.get("required", [])],
                },
            }
        )
    return descriptors


def afterlife_request_calls_a_tool(body: Any) -> bool:
    """Whether the JSON-RPC body holds a ``tools/call`` request.

    ``initialize`` and ``tools/list`` describe the Afterlife server and are
    answered with no credential; only a tool call needs the account API key.
    """
    messages = body if isinstance(body, list) else [body]
    return any(
        isinstance(message, dict) and message.get("method") == "tools/call"
        for message in messages
    )


async def handle_afterlife_mcp_request(
    body: Any,
    *,
    resolve_avatar: AfterlifeAvatarResolver,
    list_avatars: AfterlifeAvatarLister,
    maximum_inline_file_bytes: int = 0,
    icons: list[dict[str, Any]] | None = None,
    website_url: str | None = None,
) -> dict[str, Any] | list[dict[str, Any]] | None:
    """Dispatch one JSON-RPC MCP message, or a batch, addressed to the Afterlife server.

    ``resolve_avatar`` turns an ``assistant_id`` into the identity and the
    backend of the avatar, and raises ``AvatarMcpBackendError`` when the caller
    cannot reach the avatar. Returns ``None`` for a notification.
    """

    async def handle_one(message: Any) -> dict[str, Any] | None:
        if not isinstance(message, dict):
            return _error(
                None, JSON_RPC_INVALID_REQUEST, "A JSON-RPC message must be an object."
            )
        if "id" not in message:
            return None
        request_id = message.get("id")
        method = str(message.get("method") or "")
        params = message.get("params") if isinstance(message.get("params"), dict) else {}
        if method == "initialize":
            return _result(
                request_id,
                afterlife_initialize_result(
                    params.get("protocolVersion"), icons, website_url
                ),
            )
        if method == "ping":
            return _result(request_id, {})
        if method == "tools/list":
            return _result(request_id, {"tools": afterlife_tool_descriptors()})
        if method != "tools/call":
            return _error(
                request_id, JSON_RPC_METHOD_NOT_FOUND, f"Unknown method: {method}"
            )

        tool_name = str(params.get("name") or "")
        arguments = (
            params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
        )
        offered_tool_names = {
            descriptor["name"] for descriptor in afterlife_tool_descriptors()
        }
        if tool_name not in offered_tool_names:
            return _error(
                request_id, JSON_RPC_INVALID_PARAMS, f"Unknown tool: {tool_name}"
            )
        try:
            if tool_name == TOOL_LIST_AVATARS:
                avatars = await list_avatars()
                listing = {"avatars": avatars}
                return _tool_success(request_id, json.dumps(listing), listing)
            assistant_id = str(arguments.get("assistant_id") or "").strip()
            if not assistant_id:
                return _tool_failure(
                    request_id,
                    f"assistant_id is required. Call {TOOL_LIST_AVATARS} to find"
                    " the assistant_id of an avatar.",
                )
            identity, backend = await resolve_avatar(assistant_id)
        except AvatarMcpBackendError as backend_error:
            return _tool_failure(request_id, str(backend_error))
        if (
            tool_name in (TOOL_UPLOAD_MEDIA, TOOL_GET_UPLOAD_STATUS)
            and not identity.caller_may_upload
        ):
            return _tool_failure(
                request_id,
                f"Only the creator of {identity.name} may upload media to"
                f" {identity.name}.",
            )
        return await _call_tool(
            request_id,
            params,
            identity=identity,
            backend=backend,
            maximum_inline_file_bytes=maximum_inline_file_bytes,
        )

    if isinstance(body, list):
        if not body:
            return _error(None, JSON_RPC_INVALID_REQUEST, "Empty batch.")
        responses = [
            response
            for response in [await handle_one(message) for message in body]
            if response is not None
        ]
        return responses or None
    return await handle_one(body)
