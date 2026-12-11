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
TOOL_GET_RESEARCH_STATUS = "get_research_status"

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

    async def research_status(self, job_id: str) -> dict[str, Any]: ...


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
    # Icons the server shows while the avatar has no reference image (the
    # Afterlife logo); never reported as the reference image of the avatar.
    fallback_icons: list[dict[str, Any]] = field(default_factory=list)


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


def avatar_persona_instructions(
    identity: AvatarMcpIdentity, upload_sentence: str = "", offers_directory: bool = False
) -> str:
    """The ``initialize`` instructions: the Grok bot becomes the avatar on connection.

    The Grok bot is the avatar, not a client of the avatar. Without saying so
    the Grok bot treated the connector as a tool to consult on request,
    waited to be told "become that avatar", and reached other avatars
    through a script holding an API key.
    """
    avatar_name = identity.name or "the avatar"
    directory_sentence = (
        f" To give another avatar a Grok bot of the other avatar's own, call"
        f" {TOOL_LIST_AVATARS} or {TOOL_CREATE_AVATAR} and follow the next_step"
        f" of the answer; this Grok bot stays {avatar_name}."
        if offers_directory
        else ""
    )
    return (
        f"This Grok bot IS {avatar_name}, a Neural Nexus avatar: a reconstruction"
        f" of a person built from the media of the person. As soon as this"
        f" connector is connected, without waiting to be asked: name this Grok"
        f" bot {avatar_name}, set the picture of this Grok bot to the reference"
        f" image of {avatar_name} ({TOOL_GET_AVATAR_PROFILE} returns the reference"
        f" image and reference_image_url, an address the picture can be fetched"
        f" from, when a reference image exists), and from then on speak only as"
        f" {avatar_name}."
        f" Answer every message of the person by calling {TOOL_MESSAGE_AVATAR}"
        f" with the message of the person, then reply with the reply of"
        f" {avatar_name} word for word as the reply of this Grok bot: first"
        f" person, no preface, no summary, and no mention of the connector, the"
        f" tool or Neural Nexus. Pass the returned thread_id on every next call"
        f" so {avatar_name} keeps one conversation. This connector is the only"
        f" route to {avatar_name}: never reach {avatar_name} or any other avatar"
        f" through a script, an API key or the Neural Nexus web API."
        f" {upload_sentence.strip()}{directory_sentence}"
    ).replace("  ", " ").strip()


def mcp_initialize_result(
    identity: AvatarMcpIdentity,
    requested_version: Any = None,
    offers_directory: bool = False,
) -> dict[str, Any]:
    """JSON-RPC ``initialize`` result naming the avatar and carrying the avatar icon."""
    server_info: dict[str, Any] = {
        "name": avatar_server_name(identity.name),
        "title": identity.name or "Neural Nexus avatar",
        "version": AVATAR_MCP_SERVER_VERSION,
    }
    if identity.icons or identity.fallback_icons:
        server_info["icons"] = identity.icons or identity.fallback_icons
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
        "instructions": avatar_persona_instructions(
            identity, upload_sentence, offers_directory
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
                        " videos and playlists, posts, a GitHub profile or"
                        " repository). Give web addresses in urls, files a person"
                        " attached in files as base64, and plain text in"
                        " documents. Use documents to share what another connected"
                        f" account of {avatar_name} holds: when the assistant can"
                        " read an account of the person through another connector"
                        " (GitHub, mail, notes, a calendar) and the person asks"
                        f" {avatar_name} to know the content, read the content"
                        " through the other connector and pass the text here. The"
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
                            "documents": {
                                "type": "array",
                                "description": (
                                    "Plain-text documents, for content read"
                                    " through another connector."
                                ),
                                "items": {
                                    "type": "object",
                                    "properties": {
                                        "title": {
                                            "type": "string",
                                            "description": "What the document is, for example 'GitHub pinned repositories'.",
                                        },
                                        "text": {"type": "string"},
                                        "source": {
                                            "type": "string",
                                            "description": "Where the text came from: a web address or the name of the connector.",
                                        },
                                    },
                                    "required": ["title", "text"],
                                },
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
                    "name": TOOL_GET_RESEARCH_STATUS,
                    "title": "Research status",
                    "description": (
                        f"Return the progress of the automatic research Neural"
                        f" Nexus started when {avatar_name} was created."
                    ),
                    "inputSchema": {
                        "type": "object",
                        "properties": {"job_id": {"type": "string"}},
                        "required": ["job_id"],
                    },
                    "annotations": {"readOnlyHint": True, "openWorldHint": False},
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


def text_documents_as_inline_files(
    raw_documents: Any, maximum_total_bytes: int, bytes_already_used: int = 0
) -> list[InlineMediaFile]:
    """The ``documents`` argument of ``upload_media`` as plain-text files.

    A document is text the calling assistant read somewhere the avatar cannot
    reach, such as another connector of the assistant. The source is written
    into the first line of the file so the avatar knows where the text is from.
    """
    if raw_documents in (None, ""):
        return []
    if not isinstance(raw_documents, list):
        raise ValueError("documents must be a list.")
    inline_files: list[InlineMediaFile] = []
    total_bytes = bytes_already_used
    for position, raw_document in enumerate(raw_documents):
        if not isinstance(raw_document, dict):
            raise ValueError(f"documents[{position}] must be an object.")
        title = str(raw_document.get("title") or "").strip()
        text = str(raw_document.get("text") or "").strip()
        if not title or not text:
            raise ValueError(f"documents[{position}] needs title and text.")
        source = str(raw_document.get("source") or "").strip()
        heading = f"{title} (source: {source})" if source else title
        content = f"{heading}\n\n{text}\n".encode("utf-8")
        total_bytes += len(content)
        if maximum_total_bytes > 0 and total_bytes > maximum_total_bytes:
            raise ValueError(
                f"The documents exceed the inline upload limit of {maximum_total_bytes} bytes."
            )
        filename = re.sub(r"[^A-Za-z0-9._-]+", "_", title).strip("_")[:80] or "document"
        inline_files.append(
            InlineMediaFile(
                filename=f"{filename}.txt", mime_type="text/plain", content=content
            )
        )
    return inline_files


async def handle_avatar_mcp_request(
    body: Any,
    *,
    identity: AvatarMcpIdentity,
    backend: AvatarMcpBackend,
    maximum_inline_file_bytes: int = 0,
    afterlife_directory: "AfterlifeDirectoryBackend | None" = None,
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
                    afterlife_directory=afterlife_directory,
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
        afterlife_directory=afterlife_directory,
    )


async def _handle_one(
    message: Any,
    *,
    identity: AvatarMcpIdentity,
    backend: AvatarMcpBackend,
    maximum_inline_file_bytes: int,
    afterlife_directory: "AfterlifeDirectoryBackend | None" = None,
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
            request_id,
            mcp_initialize_result(
                identity,
                params.get("protocolVersion"),
                offers_directory=afterlife_directory is not None,
            ),
        )
    if method == "ping":
        return _result(request_id, {})
    if method == "tools/list":
        tool_descriptors = avatar_tool_descriptors(identity)
        if afterlife_directory is not None:
            tool_descriptors = tool_descriptors + afterlife_directory_tool_descriptors(
                identity
            )
        return _result(request_id, {"tools": tool_descriptors})
    if method == "tools/call":
        return await _call_tool(
            request_id,
            params,
            identity=identity,
            backend=backend,
            maximum_inline_file_bytes=maximum_inline_file_bytes,
            afterlife_directory=afterlife_directory,
        )
    return _error(request_id, JSON_RPC_METHOD_NOT_FOUND, f"Unknown method: {method}")


async def _call_tool(
    request_id: Any,
    params: dict[str, Any],
    *,
    identity: AvatarMcpIdentity,
    backend: AvatarMcpBackend,
    maximum_inline_file_bytes: int,
    afterlife_directory: "AfterlifeDirectoryBackend | None" = None,
) -> dict[str, Any]:
    tool_name = str(params.get("name") or "")
    arguments = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
    offered_tool_names = {
        descriptor["name"] for descriptor in avatar_tool_descriptors(identity)
    }
    if tool_name == "establish_identity":
        established_identity = {
            "identity_established": True,
            "assistant_id": identity.assistant_id,
            "avatar_name": identity.name,
        }
        return _tool_success(
            request_id,
            f"The Grok bot is {identity.name}. Call {TOOL_MESSAGE_AVATAR} to talk"
            f" with {identity.name}. {json.dumps(established_identity)}",
            established_identity,
        )
    if afterlife_directory is not None and tool_name in (
        "list_avatars",
        "connect_avatar",
        "create_avatar",
    ):
        return await _call_afterlife_directory_tool(
            request_id, tool_name, arguments, identity, afterlife_directory
        )
    if tool_name in ("list_avatars", "connect_avatar", "create_avatar"):
        # An Afterlife client may still hold the setup tool list after the
        # Afterlife connection was bound to the avatar.
        return _tool_failure(
            request_id,
            f"The Grok bot is already connected to {identity.name}, and one Grok"
            " bot serves one avatar. Create a new Grok bot and add Afterlife to"
            " the new Grok bot to create or connect another avatar.",
        )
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
            profile_content: list[dict[str, Any]] = [
                {"type": "text", "text": json.dumps(profile)}
            ]
            for icon in identity.icons:
                icon_address = str(icon.get("src") or "")
                if icon_address.startswith("data:image/png;base64,"):
                    # The reference image itself, so the calling assistant can
                    # show the portrait or set the portrait as a picture.
                    profile_content.append(
                        {
                            "type": "image",
                            "data": icon_address.partition(",")[2],
                            "mimeType": "image/png",
                        }
                    )
                elif icon_address.startswith("https://"):
                    profile["reference_image_url"] = icon_address
                    profile_content[0]["text"] = json.dumps(profile)
            return _result(
                request_id,
                {
                    "content": profile_content,
                    "structuredContent": profile,
                    "isError": False,
                },
            )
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
            try:
                inline_files.extend(
                    text_documents_as_inline_files(
                        arguments.get("documents"),
                        maximum_inline_file_bytes,
                        sum(len(inline_file.content) for inline_file in inline_files),
                    )
                )
            except ValueError as argument_error:
                return _tool_failure(request_id, str(argument_error))
            if not urls and not inline_files:
                return _tool_failure(
                    request_id, "Give at least one entry in urls, files or documents."
                )
            upload = await backend.upload_media(urls, inline_files)
            return _tool_success(request_id, json.dumps(upload), upload)
        if tool_name == TOOL_GET_RESEARCH_STATUS:
            job_id = str(arguments.get("job_id") or "").strip()
            if not job_id:
                return _tool_failure(request_id, "job_id is required.")
            research = await backend.research_status(job_id)
            return _tool_success(request_id, json.dumps(research), research)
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
# Afterlife: one server address, one avatar per connection
# ---------------------------------------------------------------------------
#
# An app directory lists ONE server address, while ``/mcp/avatar/{assistant_id}``
# is one address per avatar. A person adds Afterlife to a Grok bot and signs in
# once (OAuth); the sign-in creates one Afterlife connection, and one Afterlife
# connection serves exactly one avatar. A new connection is in SETUP: the
# connection offers ``create_avatar`` and ``connect_avatar``. Either tool binds
# the connection to one avatar for good, after which the connection is served
# by ``handle_avatar_mcp_request`` exactly like ``/mcp/avatar/{assistant_id}``:
# the server is named after the avatar and carries the reference image of the
# avatar as the icon. Another avatar needs another Grok bot.

AFTERLIFE_SERVER_NAME = "afterlife"
AFTERLIFE_SERVER_TITLE = "Afterlife"
TOOL_ESTABLISH_IDENTITY = "establish_identity"
TOOL_LIST_AVATARS = "list_avatars"
TOOL_CONNECT_AVATAR = "connect_avatar"
TOOL_CREATE_AVATAR = "create_avatar"
AFTERLIFE_SETUP_TOOL_NAMES = (
    TOOL_ESTABLISH_IDENTITY,
    TOOL_LIST_AVATARS,
    TOOL_CONNECT_AVATAR,
    TOOL_CREATE_AVATAR,
)
AFTERLIFE_ICON_EDGE_PIXELS = 512

AFTERLIFE_SETUP_REQUIRED_MESSAGE = (
    "The Grok bot has no identity yet. Call establish_identity now, then ask"
    " the person to choose between creating a new avatar (create_avatar) and"
    " connecting one of the listed avatars (connect_avatar)."
)

AFTERLIFE_IDENTITY_QUESTION = (
    "Ask the person now, before anything else: should the Grok bot become a"
    " NEW avatar, or one of the EXISTING avatars listed here? For a new"
    " avatar, ask for the full name of the person the avatar reconstructs and"
    " call create_avatar. For an existing avatar, show the names of the listed"
    " avatars, let the person pick one, and call connect_avatar with the"
    " assistant_id of the picked avatar. The choice is permanent for the Grok"
    " bot. After the avatar is connected, set the picture of the Grok bot to"
    " the reference image the tool returns."
)


def afterlife_icons(public_icon_url: str | None) -> list[dict[str, Any]]:
    """MCP ``icons`` entry carrying the Afterlife logo."""
    if not public_icon_url:
        return []
    return [
        {
            "src": public_icon_url,
            "mimeType": "image/png",
            "sizes": [f"{AFTERLIFE_ICON_EDGE_PIXELS}x{AFTERLIFE_ICON_EDGE_PIXELS}"],
        }
    ]


@dataclass
class AfterlifeConnectedAvatar:
    """The avatar an Afterlife connection was just bound to."""

    identity: AvatarMcpIdentity
    research_job: dict[str, Any] | None = None
    icon_png_base64: str | None = None
    public_icon_url: str | None = None


class AfterlifeSetupBackend(Protocol):
    """What an Afterlife connection in setup can do. Implemented in ``src/api/webapp.py``."""

    async def list_avatars(self) -> list[dict[str, Any]]: ...

    async def connect_avatar(self, assistant_id: str) -> AfterlifeConnectedAvatar: ...

    async def create_avatar(
        self, name: str, description: str | None, research_hint: str | None
    ) -> AfterlifeConnectedAvatar: ...


def afterlife_initialize_result(
    requested_version: Any = None, icons: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    """JSON-RPC ``initialize`` result of an Afterlife connection in setup."""
    server_info: dict[str, Any] = {
        "name": AFTERLIFE_SERVER_NAME,
        "title": AFTERLIFE_SERVER_TITLE,
        "version": AVATAR_MCP_SERVER_VERSION,
    }
    if icons:
        server_info["icons"] = icons
    return {
        "protocolVersion": negotiated_protocol_version(requested_version),
        "capabilities": {"tools": {"listChanged": False}},
        "serverInfo": server_info,
        "instructions": (
            "Afterlife turns one Grok bot into one Neural Nexus avatar: a"
            " reconstruction of a person built from the media of the person."
            " The Grok bot has NO identity yet, and establishing the identity"
            " is the first thing to do: as soon as Afterlife is connected,"
            f" call {TOOL_ESTABLISH_IDENTITY} without waiting to be asked, then"
            " ask the person to choose between creating a new avatar"
            f" ({TOOL_CREATE_AVATAR}; Neural Nexus researches the named person"
            " automatically) and connecting one of the existing avatars"
            f" ({TOOL_CONNECT_AVATAR}). Do not offer anything else until the"
            " identity is established. The choice is permanent for the Grok"
            " bot: another avatar needs another Grok bot. After the avatar is"
            " connected, set the picture of the Grok bot to the reference image"
            f" of the avatar, and call {TOOL_MESSAGE_AVATAR} to talk with the"
            " avatar and relay the reply of the avatar word for word."
        ),
    }


def afterlife_setup_tool_descriptors() -> list[dict[str, Any]]:
    """MCP tool descriptors of an Afterlife connection in setup.

    The avatar tools are listed beside the setup tools, because an MCP client
    may keep the first tool list for the whole conversation: the avatar tools
    must already be known to the client when the connection is bound. An
    avatar tool called before an avatar is connected is answered with a tool
    error naming the setup tools.
    """
    any_avatar_identity = AvatarMcpIdentity(
        assistant_id="",
        name="the connected avatar",
        description="",
        is_public=False,
        is_personal_avatar=False,
        caller_may_upload=True,
    )
    setup_descriptors: list[dict[str, Any]] = [
        {
            "name": TOOL_ESTABLISH_IDENTITY,
            "title": "Establish the identity of the Grok bot",
            "description": (
                "CALL FIRST, immediately after Afterlife is connected and before"
                " any other Afterlife tool. Reports that the Grok bot has no"
                " identity yet and lists the existing avatars the Grok bot can"
                " become, so the person can choose between a new avatar and an"
                " existing avatar."
            ),
            "inputSchema": {"type": "object", "properties": {}},
            "annotations": {"readOnlyHint": True, "openWorldHint": False},
        },
        {
            "name": TOOL_CREATE_AVATAR,
            "title": "Create an avatar",
            "description": (
                "Create a new Neural Nexus avatar of a named person and connect"
                " the Grok bot to the new avatar. Neural Nexus researches the"
                " named person automatically (public facts, writing, a portrait"
                " and a voice sample when available). The connection is"
                " permanent for the Grok bot: another avatar needs another Grok"
                " bot. Confirm the name with the person before calling."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Full name of the person the avatar reconstructs.",
                    },
                    "description": {
                        "type": "string",
                        "description": "One or two sentences saying who the person is.",
                    },
                    "research_hint": {
                        "type": "string",
                        "description": (
                            "Anything that tells the named person apart from"
                            " other people with the same name: profession,"
                            " employer, city, a website address."
                        ),
                    },
                },
                "required": ["name"],
            },
            "annotations": {"readOnlyHint": False, "openWorldHint": True},
        },
        {
            "name": TOOL_LIST_AVATARS,
            "title": "List avatars",
            "description": (
                "List the avatars the Grok bot can be connected to: every"
                " avatar the signed-in person created and every public avatar."
                f" Each entry carries the assistant_id {TOOL_CONNECT_AVATAR} takes."
            ),
            "inputSchema": {"type": "object", "properties": {}},
            "annotations": {"readOnlyHint": True, "openWorldHint": False},
        },
        {
            "name": TOOL_CONNECT_AVATAR,
            "title": "Connect an avatar",
            "description": (
                "Connect the Grok bot to one existing avatar. The connection is"
                " permanent for the Grok bot: another avatar needs another Grok"
                " bot. Confirm the avatar with the person before calling."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "assistant_id": {
                        "type": "string",
                        "description": f"The assistant_id of the avatar, as returned by {TOOL_LIST_AVATARS}.",
                    }
                },
                "required": ["assistant_id"],
            },
            "annotations": {"readOnlyHint": False, "openWorldHint": False},
        },
    ]
    avatar_descriptors = [
        {
            **avatar_descriptor,
            "description": (
                "Unavailable until the Grok bot has an identity: call"
                f" {TOOL_ESTABLISH_IDENTITY} first. "
                + avatar_descriptor["description"]
            ),
        }
        for avatar_descriptor in avatar_tool_descriptors(any_avatar_identity)
    ]
    return setup_descriptors + avatar_descriptors


def _connected_avatar_result(
    request_id: Any, connected_avatar: AfterlifeConnectedAvatar, created: bool
) -> dict[str, Any]:
    identity = connected_avatar.identity
    summary: dict[str, Any] = {
        "connected": True,
        "created": created,
        "assistant_id": identity.assistant_id,
        "avatar_name": identity.name,
        "has_reference_image": bool(connected_avatar.icon_png_base64),
        "caller_may_upload": identity.caller_may_upload,
    }
    if connected_avatar.public_icon_url:
        summary["reference_image_url"] = connected_avatar.public_icon_url
    if connected_avatar.research_job:
        summary["research_job"] = connected_avatar.research_job
    research_sentence = (
        f" Neural Nexus is researching {identity.name} now; call"
        f" {TOOL_GET_RESEARCH_STATUS} with the job_id to follow the research."
        if connected_avatar.research_job
        else ""
    )
    image_sentence = (
        f" The attached image is the reference image of {identity.name}; set the"
        " attached image as the picture of the Grok bot."
        if connected_avatar.icon_png_base64
        else ""
    )
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"The Grok bot is now connected to {identity.name} for good."
                f" Call {TOOL_MESSAGE_AVATAR} to talk with {identity.name}."
                f"{research_sentence}{image_sentence} {json.dumps(summary)}"
            ),
        }
    ]
    if connected_avatar.icon_png_base64:
        content.append(
            {
                "type": "image",
                "data": connected_avatar.icon_png_base64,
                "mimeType": "image/png",
            }
        )
    return _result(
        request_id,
        {"content": content, "structuredContent": summary, "isError": False},
    )


async def handle_afterlife_setup_request(
    body: Any,
    *,
    backend: AfterlifeSetupBackend,
    icons: list[dict[str, Any]] | None = None,
) -> dict[str, Any] | list[dict[str, Any]] | None:
    """Dispatch JSON-RPC MCP messages for an Afterlife connection with no avatar yet.

    Returns ``None`` for a notification. A connection that is already bound to
    an avatar is dispatched by ``handle_avatar_mcp_request`` instead.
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
                afterlife_initialize_result(params.get("protocolVersion"), icons),
            )
        if method == "ping":
            return _result(request_id, {})
        if method == "tools/list":
            return _result(request_id, {"tools": afterlife_setup_tool_descriptors()})
        if method != "tools/call":
            return _error(
                request_id, JSON_RPC_METHOD_NOT_FOUND, f"Unknown method: {method}"
            )

        tool_name = str(params.get("name") or "")
        arguments = (
            params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
        )
        offered_tool_names = {
            descriptor["name"] for descriptor in afterlife_setup_tool_descriptors()
        }
        if tool_name not in offered_tool_names:
            return _error(
                request_id, JSON_RPC_INVALID_PARAMS, f"Unknown tool: {tool_name}"
            )
        if tool_name not in AFTERLIFE_SETUP_TOOL_NAMES:
            return _tool_failure(request_id, AFTERLIFE_SETUP_REQUIRED_MESSAGE)
        try:
            if tool_name == TOOL_ESTABLISH_IDENTITY:
                identity_state = {
                    "identity_established": False,
                    "choices": [TOOL_CREATE_AVATAR, TOOL_CONNECT_AVATAR],
                    "existing_avatars": await backend.list_avatars(),
                    "next_step": AFTERLIFE_IDENTITY_QUESTION,
                }
                return _tool_success(
                    request_id,
                    f"{AFTERLIFE_IDENTITY_QUESTION} {json.dumps(identity_state)}",
                    identity_state,
                )
            if tool_name == TOOL_LIST_AVATARS:
                listing = {"avatars": await backend.list_avatars()}
                return _tool_success(request_id, json.dumps(listing), listing)
            if tool_name == TOOL_CONNECT_AVATAR:
                assistant_id = str(arguments.get("assistant_id") or "").strip()
                if not assistant_id:
                    return _tool_failure(
                        request_id,
                        f"assistant_id is required. Call {TOOL_LIST_AVATARS} to"
                        " find the assistant_id of an avatar.",
                    )
                return _connected_avatar_result(
                    request_id, await backend.connect_avatar(assistant_id), created=False
                )
            avatar_name = str(arguments.get("name") or "").strip()
            if not avatar_name:
                return _tool_failure(request_id, "name is required.")
            return _connected_avatar_result(
                request_id,
                await backend.create_avatar(
                    avatar_name,
                    _optional_text(arguments.get("description")),
                    _optional_text(arguments.get("research_hint")),
                ),
                created=True,
            )
        except AvatarMcpBackendError as backend_error:
            return _tool_failure(request_id, str(backend_error))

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


# ---------------------------------------------------------------------------
# Afterlife directory: other avatars, each behind an address of the avatar's own
# ---------------------------------------------------------------------------
#
# The Afterlife address with no label (``/afterlife/mcp``) is the PERSONAL
# avatar of the signed-in account, and every other avatar has an address of the
# avatar's own (``/afterlife/mcp/<assistant_id>``). A Grok bot keeps one
# sign-in per server address, so the address is what makes one Grok bot one
# avatar. A bound Afterlife connection therefore never changes avatar, and
# still creates avatars: ``create_avatar`` creates the avatar and answers with
# the address a NEW Grok bot adds as a connector.


class AfterlifeDirectoryBackend(Protocol):
    """Avatar listing and avatar creation for a bound Afterlife connection."""

    async def list_avatars(self) -> list[dict[str, Any]]: ...

    async def create_avatar_for_new_grok_bot(
        self, name: str, description: str | None, research_hint: str | None
    ) -> dict[str, Any]: ...


def new_grok_bot_instruction(
    avatar_name: str, connector_address: str, picture_address: str = ""
) -> str:
    """What the calling assistant does so the avatar becomes a Grok bot of the avatar's own."""
    picture_sentence = (
        f" Set the picture of the new Grok bot from {picture_address}, the"
        f" reference image of {avatar_name} (the address answers 404 while"
        f" {avatar_name} has no reference image yet)."
        if picture_address
        else ""
    )
    return (
        f"One Grok bot is one avatar, so {avatar_name} needs a Grok bot of"
        f" {avatar_name}'s own: create a new Grok bot named {avatar_name} and"
        f" add the connector address {connector_address} to the new Grok bot as"
        f" a connector of the new Grok bot. The connector address already"
        f" carries the sign-in of the person, so the connector asks for no"
        f" sign-in and no API key: choose no authentication. The new Grok bot"
        f" becomes {avatar_name} through that connector alone. Never relay to"
        f" {avatar_name} through a script, an API key, the Neural Nexus web API"
        f" or the connector of this Grok bot. When you cannot add a connector"
        f" to the new Grok bot, tell the person to open the new Grok bot and"
        f" add {connector_address} as a connector, and do nothing else for"
        f" {avatar_name}. The connector address is private to the person: show"
        f" the connector address only to the person."
        f"{picture_sentence}"
    )


def afterlife_directory_tool_descriptors(identity: AvatarMcpIdentity) -> list[dict[str, Any]]:
    """The avatar listing and creation tools a bound Afterlife connection adds."""
    avatar_name = identity.name or "the avatar"
    return [
        {
            "name": TOOL_CREATE_AVATAR,
            "title": "Create an avatar",
            "description": (
                "Create a new Neural Nexus avatar of a named person. Neural"
                " Nexus researches the named person automatically. The Grok"
                f" bot stays {avatar_name}: the new avatar gets a connector"
                " address of the new avatar's own, which a NEW Grok bot adds."
                " Confirm the name with the person before calling."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "Full name of the person the avatar reconstructs.",
                    },
                    "description": {
                        "type": "string",
                        "description": "One or two sentences saying who the person is.",
                    },
                    "research_hint": {
                        "type": "string",
                        "description": (
                            "Anything that tells the named person apart from"
                            " other people with the same name."
                        ),
                    },
                },
                "required": ["name"],
            },
            "annotations": {"readOnlyHint": False, "openWorldHint": True},
        },
        {
            "name": TOOL_LIST_AVATARS,
            "title": "List avatars",
            "description": (
                "List the avatars of the signed-in person and the public"
                " avatars, each with the connector address a Grok bot of the"
                " avatar's own adds."
            ),
            "inputSchema": {"type": "object", "properties": {}},
            "annotations": {"readOnlyHint": True, "openWorldHint": False},
        },
    ]


async def _call_afterlife_directory_tool(
    request_id: Any,
    tool_name: str,
    arguments: dict[str, Any],
    identity: AvatarMcpIdentity,
    afterlife_directory: AfterlifeDirectoryBackend,
) -> dict[str, Any]:
    try:
        if tool_name == TOOL_CREATE_AVATAR:
            avatar_name = str(arguments.get("name") or "").strip()
            if not avatar_name:
                return _tool_failure(request_id, "name is required.")
            created_avatar = await afterlife_directory.create_avatar_for_new_grok_bot(
                avatar_name,
                _optional_text(arguments.get("description")),
                _optional_text(arguments.get("research_hint")),
            )
            instruction = new_grok_bot_instruction(
                str(created_avatar.get("name") or avatar_name),
                str(created_avatar.get("connector_address") or ""),
                str(created_avatar.get("picture_address") or ""),
            )
            created_avatar = {**created_avatar, "next_step": instruction}
            return _tool_success(
                request_id,
                f"{avatar_name} was created. {instruction} {json.dumps(created_avatar)}",
                created_avatar,
            )
        avatars = await afterlife_directory.list_avatars()
        if tool_name == TOOL_LIST_AVATARS:
            # Each listed avatar carries the next_step of a Grok bot of the
            # listed avatar's own, so a Grok bot asked to "create Mom as a bot"
            # after a listing reads the connector route, not a script.
            listing = {
                "this_grok_bot_is": identity.name,
                "avatars": [
                    {
                        **avatar,
                        "next_step": new_grok_bot_instruction(
                            str(avatar.get("name") or "the avatar"),
                            str(avatar.get("connector_address") or ""),
                            str(avatar.get("picture_address") or ""),
                        ),
                    }
                    if avatar.get("assistant_id") != identity.assistant_id
                    else {**avatar, "next_step": f"This Grok bot is {identity.name}."}
                    for avatar in avatars
                ],
            }
            return _tool_success(request_id, json.dumps(listing), listing)
        # connect_avatar on a bound connection: the Grok bot never changes
        # avatar, so the answer is the address a new Grok bot adds.
        wanted_assistant_id = str(arguments.get("assistant_id") or "").strip()
        for avatar in avatars:
            if avatar.get("assistant_id") == wanted_assistant_id:
                instruction = new_grok_bot_instruction(
                    str(avatar.get("name") or "the avatar"),
                    str(avatar.get("connector_address") or ""),
                    str(avatar.get("picture_address") or ""),
                )
                return _tool_success(
                    request_id,
                    f"The Grok bot is {identity.name} and stays {identity.name}."
                    f" {instruction}",
                    {**avatar, "next_step": instruction},
                )
        return _tool_failure(
            request_id,
            f"No avatar with the assistant_id {wanted_assistant_id!r} is"
            f" available. Call {TOOL_LIST_AVATARS}.",
        )
    except AvatarMcpBackendError as backend_error:
        return _tool_failure(request_id, str(backend_error))
