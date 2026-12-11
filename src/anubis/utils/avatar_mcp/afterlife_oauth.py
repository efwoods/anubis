"""Sign-in from inside a Grok bot: the OAuth 2.1 authorization server of Afterlife.

A Grok bot that adds the Afterlife server (``POST /afterlife/mcp``) is answered
401 with the address of the protected-resource metadata. The Grok bot then
registers as a client (RFC 7591), opens the Afterlife sign-in page in the
browser of the person, and exchanges the authorization code for tokens
(authorization code grant with PKCE S256, rotating refresh tokens).

One completed sign-in creates one Afterlife CONNECTION. A connection belongs to
one account and is bound to at most one avatar, once
(``AfterlifeOAuthRepository.bind_connection``), which is how one Grok bot stays
one distinct avatar.

Every secret (authorization request identifier, authorization code, access
token, refresh token, browser session token) is random, handed out once, and
stored only as a SHA-256 hash. The routes are in ``src/api/webapp.py``; this
module holds the storage and the pure helpers.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import html
import json
import logging
import secrets
import uuid
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from src.anubis.utils.postgres_ddl import execute_ddl_script

logger = logging.getLogger(__name__)

ACCESS_TOKEN_LIFETIME_SECONDS = 3600
REFRESH_TOKEN_LIFETIME_SECONDS = 365 * 24 * 3600
AUTHORIZATION_CODE_LIFETIME_SECONDS = 300
AUTHORIZATION_REQUEST_LIFETIME_SECONDS = 900
BROWSER_SESSION_LIFETIME_SECONDS = 30 * 24 * 3600
BROWSER_SESSION_COOKIE_NAME = "afterlife_session"
AFTERLIFE_SCOPE = "avatar"
MAXIMUM_REDIRECT_ADDRESSES_PER_CLIENT = 10

AFTERLIFE_MCP_PATH = "/afterlife/mcp"
AFTERLIFE_ICON_PATH = "/afterlife/icon.png"
AUTHORIZATION_PATH = "/afterlife/oauth/authorize"
TOKEN_PATH = "/afterlife/oauth/token"
REGISTRATION_PATH = "/afterlife/oauth/register"
PROTECTED_RESOURCE_METADATA_PATH = "/.well-known/oauth-protected-resource"

_CREATE_AFTERLIFE_OAUTH_TABLES_SQL = """
CREATE TABLE IF NOT EXISTS afterlife_oauth_clients (
    client_id TEXT PRIMARY KEY,
    client_name TEXT NOT NULL,
    redirect_addresses TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS afterlife_oauth_authorization_requests (
    authorization_request_hash TEXT PRIMARY KEY,
    client_id TEXT NOT NULL,
    redirect_address TEXT NOT NULL,
    client_state TEXT,
    code_challenge TEXT NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL
);
CREATE TABLE IF NOT EXISTS afterlife_oauth_authorization_codes (
    authorization_code_hash TEXT PRIMARY KEY,
    client_id TEXT NOT NULL,
    redirect_address TEXT NOT NULL,
    code_challenge TEXT NOT NULL,
    account_user_id TEXT NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL,
    used_at TIMESTAMPTZ
);
CREATE TABLE IF NOT EXISTS afterlife_connections (
    connection_id TEXT PRIMARY KEY,
    account_user_id TEXT NOT NULL,
    client_id TEXT NOT NULL,
    assistant_id TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    bound_at TIMESTAMPTZ,
    revoked_at TIMESTAMPTZ
);
-- The address label the connection was first used at, empty for /afterlife/mcp.
-- NULL until the first MCP request, after which the connection serves the one
-- recorded address. No semicolons in the comments of this script because
-- split_sql_statements splits the script on every semicolon.
ALTER TABLE afterlife_connections ADD COLUMN IF NOT EXISTS connector_label TEXT;
CREATE TABLE IF NOT EXISTS afterlife_oauth_tokens (
    token_hash TEXT PRIMARY KEY,
    token_kind TEXT NOT NULL,
    connection_id TEXT NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL,
    revoked_at TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS afterlife_oauth_tokens_connection_index
    ON afterlife_oauth_tokens (connection_id);
CREATE TABLE IF NOT EXISTS afterlife_browser_sessions (
    browser_session_hash TEXT PRIMARY KEY,
    account_user_id TEXT NOT NULL,
    email TEXT NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL
);
-- Server-held keys created once on first use. The picture key signs the
-- expiring picture addresses of avatars, so a Grok bot can fetch the
-- reference image of a private avatar without a credential.
CREATE TABLE IF NOT EXISTS afterlife_signing_keys (
    key_name TEXT PRIMARY KEY,
    secret TEXT NOT NULL
);
-- One bot link per account and avatar. A bot link is the connector address of
-- a spawned Grok bot. The address carries the link identifier and an HMAC of
-- the link identifier, so the spawned Grok bot connects with no second sign-in.
-- Setting revoked_at disconnects every Grok bot holding the bot link.
CREATE TABLE IF NOT EXISTS afterlife_bot_links (
    link_id TEXT PRIMARY KEY,
    account_user_id TEXT NOT NULL,
    assistant_id TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    revoked_at TIMESTAMPTZ
);
CREATE UNIQUE INDEX IF NOT EXISTS afterlife_bot_links_account_avatar_index
    ON afterlife_bot_links (account_user_id, assistant_id)
    WHERE revoked_at IS NULL
"""

PICTURE_SIGNING_KEY_NAME = "avatar_picture"
BOT_LINK_SIGNING_KEY_NAME = "bot_link"
AFTERLIFE_BOT_PATH = "/afterlife/bot"


def bot_link_credential(signing_secret: str, link_id: str) -> str:
    """The path segment of a bot link: the link identifier and an HMAC of the link identifier."""
    signature = hmac.new(
        signing_secret.encode("utf-8"), link_id.encode("utf-8"), hashlib.sha256
    ).hexdigest()
    return f"{link_id}.{signature}"


def bot_link_identifier(signing_secret: str, credential: str) -> str | None:
    """The link identifier of a bot link credential signed by the server, otherwise ``None``."""
    link_id, separator, _signature = (credential or "").partition(".")
    if not separator or not link_id:
        return None
    if not hmac.compare_digest(bot_link_credential(signing_secret, link_id), credential):
        return None
    return link_id
# A picture address stays valid for at least PICTURE_ADDRESS_MINIMUM_LIFETIME_SECONDS
# and changes once a day, so a Grok bot that stores the address keeps a
# working picture address for a week.
PICTURE_ADDRESS_MINIMUM_LIFETIME_SECONDS = 7 * 24 * 3600
_SECONDS_PER_DAY = 24 * 3600


def picture_signature(signing_secret: str, assistant_id: str, expires: int) -> str:
    """HMAC-SHA256 over the avatar identifier and the expiry of a picture address."""
    return hmac.new(
        signing_secret.encode("utf-8"),
        f"{assistant_id}.{expires}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


def picture_address_expiry(now_seconds: float) -> int:
    """The expiry of a picture address minted at ``now_seconds``: a day boundary."""
    earliest_expiry = int(now_seconds) + PICTURE_ADDRESS_MINIMUM_LIFETIME_SECONDS
    return earliest_expiry - earliest_expiry % _SECONDS_PER_DAY + _SECONDS_PER_DAY


def picture_signature_is_valid(
    signing_secret: str, assistant_id: str, expires: Any, signature: Any, now_seconds: float
) -> bool:
    """Whether a picture address is signed by the server and not expired."""
    try:
        expiry = int(expires)
    except (TypeError, ValueError):
        return False
    if expiry <= now_seconds or not isinstance(signature, str):
        return False
    return hmac.compare_digest(
        picture_signature(signing_secret, assistant_id, expiry), signature
    )


def new_secret() -> str:
    """A random secret handed to a client once and stored only as a hash."""
    return secrets.token_urlsafe(32)


def hash_secret(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


def pkce_challenge_matches(code_verifier: str, code_challenge: str) -> bool:
    """Whether the PKCE code verifier hashes (S256) to the stored code challenge."""
    if not code_verifier or not code_challenge:
        return False
    computed_challenge = (
        base64.urlsafe_b64encode(hashlib.sha256(code_verifier.encode("ascii", "ignore")).digest())
        .decode("ascii")
        .rstrip("=")
    )
    return hmac.compare_digest(computed_challenge, code_challenge.rstrip("="))


def redirect_address_is_acceptable(redirect_address: str) -> bool:
    """A redirect address must be https, or http on a loopback host, with no fragment."""
    try:
        parts = urlsplit(redirect_address)
    except ValueError:
        return False
    if parts.fragment or not parts.netloc:
        return False
    if parts.scheme == "https":
        return True
    return parts.scheme == "http" and parts.hostname in ("localhost", "127.0.0.1", "::1")


def validated_client_registration(registration: Any) -> dict[str, Any]:
    """The client name and redirect addresses of an RFC 7591 registration body.

    Raises ``ValueError`` naming the first problem.
    """
    if not isinstance(registration, dict):
        raise ValueError("The registration body must be a JSON object.")
    redirect_addresses = registration.get("redirect_uris")
    if (
        not isinstance(redirect_addresses, list)
        or not redirect_addresses
        or len(redirect_addresses) > MAXIMUM_REDIRECT_ADDRESSES_PER_CLIENT
    ):
        raise ValueError(
            "redirect_uris must list between 1 and"
            f" {MAXIMUM_REDIRECT_ADDRESSES_PER_CLIENT} addresses."
        )
    for redirect_address in redirect_addresses:
        if not isinstance(redirect_address, str) or not redirect_address_is_acceptable(
            redirect_address
        ):
            raise ValueError(
                "Every redirect address must be https (or http on a loopback"
                " host) and carry no fragment."
            )
    return {
        "client_name": str(registration.get("client_name") or "MCP client")[:200],
        "redirect_addresses": redirect_addresses,
    }


def redirect_address_with_parameters(redirect_address: str, parameters: dict[str, str]) -> str:
    """The redirect address with the OAuth answer appended to the query string."""
    parts = urlsplit(redirect_address)
    query = parse_qsl(parts.query, keep_blank_values=True)
    query.extend((name, text) for name, text in parameters.items() if text is not None)
    return urlunsplit(parts._replace(query=urlencode(query)))


def protected_resource_metadata(
    base_url: str, resource_path: str = AFTERLIFE_MCP_PATH
) -> dict[str, Any]:
    """RFC 9728 metadata of the Afterlife MCP endpoint at ``resource_path``."""
    return {
        "resource": f"{base_url}{resource_path}",
        "authorization_servers": [base_url],
        "bearer_methods_supported": ["header"],
        "scopes_supported": [AFTERLIFE_SCOPE],
        "resource_name": "Afterlife",
        "logo_uri": f"{base_url}{AFTERLIFE_ICON_PATH}",
    }


def authorization_server_metadata(base_url: str) -> dict[str, Any]:
    """RFC 8414 metadata of the Afterlife authorization server."""
    return {
        "issuer": base_url,
        "authorization_endpoint": f"{base_url}{AUTHORIZATION_PATH}",
        "token_endpoint": f"{base_url}{TOKEN_PATH}",
        "registration_endpoint": f"{base_url}{REGISTRATION_PATH}",
        "response_types_supported": ["code"],
        "grant_types_supported": ["authorization_code", "refresh_token"],
        "code_challenge_methods_supported": ["S256"],
        "token_endpoint_auth_methods_supported": ["none"],
        "scopes_supported": [AFTERLIFE_SCOPE],
        "service_documentation": "https://neuralnexus.site",
        "logo_uri": f"{base_url}{AFTERLIFE_ICON_PATH}",
    }


def unauthorized_challenge(
    base_url: str, invalid_token: bool = False, resource_path: str = AFTERLIFE_MCP_PATH
) -> str:
    """``WWW-Authenticate`` header sending an MCP client to the sign-in."""
    challenge = (
        'Bearer realm="Afterlife", resource_metadata='
        f'"{base_url}{PROTECTED_RESOURCE_METADATA_PATH}{resource_path}"'
    )
    if invalid_token:
        challenge += ', error="invalid_token"'
    return challenge


def render_sign_in_page(
    *,
    authorization_request_identifier: str,
    client_name: str,
    signed_in_email: str | None = None,
    error_message: str | None = None,
    sign_up_address: str = "https://neuralnexus.site",
) -> str:
    """The Afterlife sign-in page. Every interpolated text is HTML-escaped.

    A browser that signed in to Afterlife before shows one "Continue" button;
    a browser that did not shows the email and password form.
    """
    escaped_request_identifier = html.escape(authorization_request_identifier, quote=True)
    escaped_client_name = html.escape(client_name)
    error_block = (
        f'<p class="error" role="alert">{html.escape(error_message)}</p>'
        if error_message
        else ""
    )
    if signed_in_email:
        form_body = f"""
      <p>Signed in as <strong>{html.escape(signed_in_email)}</strong>.</p>
      <button type="submit" name="decision" value="continue">Continue</button>
      <button type="submit" name="decision" value="switch_account" class="secondary">Use another account</button>"""
    else:
        form_body = f"""
      <label for="email">Email</label>
      <input id="email" name="email" type="email" autocomplete="username" required autofocus>
      <label for="password">Password</label>
      <input id="password" name="password" type="password" autocomplete="current-password" required>
      <button type="submit" name="decision" value="sign_in">Sign in and connect</button>
      <p class="hint">No Neural Nexus account yet? <a href="{html.escape(sign_up_address, quote=True)}" target="_blank" rel="noopener">Create an account</a>, verify the email, then return to this page.</p>"""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Connect Afterlife</title>
<link rel="icon" type="image/png" href="{AFTERLIFE_ICON_PATH}">
<style>
  body {{ font-family: system-ui, sans-serif; background: #0d0f14; color: #e8eaf0; margin: 0;
         min-height: 100vh; display: flex; align-items: center; justify-content: center; }}
  main {{ width: min(92vw, 24rem); background: #171a22; border-radius: 14px; padding: 2rem; }}
  h1 {{ font-size: 1.35rem; margin: 0 0 .5rem; }}
  p {{ line-height: 1.5; color: #b9bfcc; }}
  label {{ display: block; margin: 1rem 0 .3rem; font-size: .9rem; }}
  input {{ width: 100%; box-sizing: border-box; padding: .7rem; border-radius: 8px;
          border: 1px solid #343a48; background: #0d0f14; color: inherit; font-size: 1rem; }}
  button {{ width: 100%; margin-top: 1.2rem; padding: .8rem; border: 0; border-radius: 8px;
           background: #6c8cff; color: #0d0f14; font-size: 1rem; font-weight: 600; cursor: pointer; }}
  button.secondary {{ background: transparent; color: #b9bfcc; border: 1px solid #343a48; margin-top: .6rem; }}
  .error {{ color: #ff8a8a; }}
  .hint {{ font-size: .85rem; }}
  a {{ color: #9db3ff; }}
</style>
</head>
<body>
<main>
  <img src="{AFTERLIFE_ICON_PATH}" alt="Afterlife" width="64" height="64" style="border-radius:14px">
  <h1>Connect Afterlife</h1>
  <p><strong>{escaped_client_name}</strong> is asking to use Neural Nexus avatars on behalf of the Neural Nexus account. The connection can talk with avatars, create an avatar, and upload media to avatars the account created.</p>
  {error_block}
  <form method="post" action="{AUTHORIZATION_PATH}">
    <input type="hidden" name="authorization_request" value="{escaped_request_identifier}">{form_body}
  </form>
</main>
</body>
</html>"""


class AfterlifeOAuthRepository:
    """Postgres storage of Afterlife clients, sign-ins, connections and tokens.

    The pool runs with ``autocommit`` on, so every statement is one transaction;
    the single-use guarantees are therefore each one ``UPDATE ... RETURNING``.
    """

    def __init__(self, pool: Any) -> None:
        self._pool = pool
        self._signing_secrets: dict[str, str] = {}

    async def ensure_tables(self) -> None:
        """Create the Afterlife tables if missing. Best effort at startup."""
        if self._pool is None:
            return
        try:
            await execute_ddl_script(self._pool, _CREATE_AFTERLIFE_OAUTH_TABLES_SQL)
        except Exception as table_error:  # noqa: BLE001 - non-fatal at startup
            logger.error("Could not ensure the Afterlife tables exist: %s", table_error)

    async def _fetch_one(self, statement: str, parameters: dict[str, Any]) -> tuple | None:
        async with self._pool.connection() as connection:
            async with connection.cursor() as cursor:
                await cursor.execute(statement, parameters)
                return await cursor.fetchone()

    async def _execute(self, statement: str, parameters: dict[str, Any]) -> None:
        async with self._pool.connection() as connection:
            async with connection.cursor() as cursor:
                await cursor.execute(statement, parameters)

    async def signing_secret(self, key_name: str) -> str:
        """A server-held signing key, created on first use and then cached."""
        cached_secret = self._signing_secrets.get(key_name)
        if cached_secret:
            return cached_secret
        await self._execute(
            "INSERT INTO afterlife_signing_keys (key_name, secret)"
            " VALUES (%(key_name)s, %(secret)s) ON CONFLICT (key_name) DO NOTHING",
            {"key_name": key_name, "secret": new_secret()},
        )
        row = await self._fetch_one(
            "SELECT secret FROM afterlife_signing_keys WHERE key_name = %(key_name)s",
            {"key_name": key_name},
        )
        self._signing_secrets[key_name] = str(row[0])
        return self._signing_secrets[key_name]

    async def picture_signing_secret(self) -> str:
        """The key that signs picture addresses."""
        return await self.signing_secret(PICTURE_SIGNING_KEY_NAME)

    # -- bot links ----------------------------------------------------------

    async def bot_link_credential_for(self, account_user_id: str, assistant_id: str) -> str:
        """The bot link credential of one account and one avatar, the same on every call."""
        row = await self._fetch_one(
            "INSERT INTO afterlife_bot_links (link_id, account_user_id, assistant_id)"
            " VALUES (%(link_id)s, %(account_user_id)s, %(assistant_id)s)"
            " ON CONFLICT (account_user_id, assistant_id) WHERE revoked_at IS NULL"
            " DO UPDATE SET link_id = afterlife_bot_links.link_id"
            " RETURNING link_id",
            {
                "link_id": uuid.uuid4().hex,
                "account_user_id": account_user_id,
                "assistant_id": assistant_id,
            },
        )
        return bot_link_credential(
            await self.signing_secret(BOT_LINK_SIGNING_KEY_NAME), str(row[0])
        )

    async def bot_link_for_credential(self, credential: str) -> dict[str, str] | None:
        """The account and the avatar of a bot link credential, or ``None`` when not usable."""
        link_id = bot_link_identifier(
            await self.signing_secret(BOT_LINK_SIGNING_KEY_NAME), credential
        )
        if link_id is None:
            return None
        row = await self._fetch_one(
            "SELECT account_user_id, assistant_id FROM afterlife_bot_links"
            " WHERE link_id = %(link_id)s AND revoked_at IS NULL",
            {"link_id": link_id},
        )
        if row is None:
            return None
        return {"link_id": link_id, "account_user_id": str(row[0]), "assistant_id": str(row[1])}

    # -- clients ------------------------------------------------------------

    async def create_client(self, client_name: str, redirect_addresses: list[str]) -> str:
        client_id = f"afterlife-client-{uuid.uuid4().hex}"
        await self._execute(
            "INSERT INTO afterlife_oauth_clients (client_id, client_name, redirect_addresses)"
            " VALUES (%(client_id)s, %(client_name)s, %(redirect_addresses)s)",
            {
                "client_id": client_id,
                "client_name": client_name,
                "redirect_addresses": json.dumps(redirect_addresses),
            },
        )
        return client_id

    async def read_client(self, client_id: str) -> dict[str, Any] | None:
        row = await self._fetch_one(
            "SELECT client_id, client_name, redirect_addresses FROM afterlife_oauth_clients"
            " WHERE client_id = %(client_id)s",
            {"client_id": client_id},
        )
        if not row:
            return None
        return {
            "client_id": row[0],
            "client_name": row[1],
            "redirect_addresses": json.loads(row[2]),
        }

    # -- authorization requests (the sign-in page in progress) ---------------

    async def create_authorization_request(
        self,
        *,
        client_id: str,
        redirect_address: str,
        client_state: str | None,
        code_challenge: str,
    ) -> str:
        authorization_request_identifier = new_secret()
        await self._execute(
            "INSERT INTO afterlife_oauth_authorization_requests"
            " (authorization_request_hash, client_id, redirect_address, client_state,"
            "  code_challenge, expires_at)"
            " VALUES (%(request_hash)s, %(client_id)s, %(redirect_address)s,"
            "  %(client_state)s, %(code_challenge)s,"
            "  now() + make_interval(secs => %(lifetime)s))",
            {
                "request_hash": hash_secret(authorization_request_identifier),
                "client_id": client_id,
                "redirect_address": redirect_address,
                "client_state": client_state,
                "code_challenge": code_challenge,
                "lifetime": AUTHORIZATION_REQUEST_LIFETIME_SECONDS,
            },
        )
        return authorization_request_identifier

    async def read_authorization_request(
        self, authorization_request_identifier: str
    ) -> dict[str, Any] | None:
        row = await self._fetch_one(
            "SELECT client_id, redirect_address, client_state, code_challenge"
            " FROM afterlife_oauth_authorization_requests"
            " WHERE authorization_request_hash = %(request_hash)s AND expires_at > now()",
            {"request_hash": hash_secret(authorization_request_identifier)},
        )
        if not row:
            return None
        return {
            "client_id": row[0],
            "redirect_address": row[1],
            "client_state": row[2],
            "code_challenge": row[3],
        }

    async def consume_authorization_request(
        self, authorization_request_identifier: str
    ) -> bool:
        """Delete the authorization request; ``False`` when another submit took the request."""
        row = await self._fetch_one(
            "DELETE FROM afterlife_oauth_authorization_requests"
            " WHERE authorization_request_hash = %(request_hash)s AND expires_at > now()"
            " RETURNING client_id",
            {"request_hash": hash_secret(authorization_request_identifier)},
        )
        return row is not None

    # -- authorization codes -------------------------------------------------

    async def create_authorization_code(
        self,
        *,
        client_id: str,
        redirect_address: str,
        code_challenge: str,
        account_user_id: str,
    ) -> str:
        authorization_code = new_secret()
        await self._execute(
            "INSERT INTO afterlife_oauth_authorization_codes"
            " (authorization_code_hash, client_id, redirect_address, code_challenge,"
            "  account_user_id, expires_at)"
            " VALUES (%(code_hash)s, %(client_id)s, %(redirect_address)s,"
            "  %(code_challenge)s, %(account_user_id)s,"
            "  now() + make_interval(secs => %(lifetime)s))",
            {
                "code_hash": hash_secret(authorization_code),
                "client_id": client_id,
                "redirect_address": redirect_address,
                "code_challenge": code_challenge,
                "account_user_id": account_user_id,
                "lifetime": AUTHORIZATION_CODE_LIFETIME_SECONDS,
            },
        )
        return authorization_code

    async def redeem_authorization_code(self, authorization_code: str) -> dict[str, Any] | None:
        """Mark the authorization code used and return the grant; ``None`` when spent or expired."""
        row = await self._fetch_one(
            "UPDATE afterlife_oauth_authorization_codes SET used_at = now()"
            " WHERE authorization_code_hash = %(code_hash)s AND used_at IS NULL"
            "  AND expires_at > now()"
            " RETURNING client_id, redirect_address, code_challenge, account_user_id",
            {"code_hash": hash_secret(authorization_code)},
        )
        if not row:
            return None
        return {
            "client_id": row[0],
            "redirect_address": row[1],
            "code_challenge": row[2],
            "account_user_id": row[3],
        }

    # -- connections and tokens ----------------------------------------------

    async def create_connection(self, account_user_id: str, client_id: str) -> str:
        connection_id = uuid.uuid4().hex
        await self._execute(
            "INSERT INTO afterlife_connections (connection_id, account_user_id, client_id)"
            " VALUES (%(connection_id)s, %(account_user_id)s, %(client_id)s)",
            {
                "connection_id": connection_id,
                "account_user_id": account_user_id,
                "client_id": client_id,
            },
        )
        return connection_id

    async def issue_tokens(self, connection_id: str) -> dict[str, Any]:
        """A new access token and a new refresh token for the connection (RFC 6749 body)."""
        access_token = new_secret()
        refresh_token = new_secret()
        for token, token_kind, lifetime in (
            (access_token, "access", ACCESS_TOKEN_LIFETIME_SECONDS),
            (refresh_token, "refresh", REFRESH_TOKEN_LIFETIME_SECONDS),
        ):
            await self._execute(
                "INSERT INTO afterlife_oauth_tokens"
                " (token_hash, token_kind, connection_id, expires_at)"
                " VALUES (%(token_hash)s, %(token_kind)s, %(connection_id)s,"
                "  now() + make_interval(secs => %(lifetime)s))",
                {
                    "token_hash": hash_secret(token),
                    "token_kind": token_kind,
                    "connection_id": connection_id,
                    "lifetime": lifetime,
                },
            )
        return {
            "access_token": access_token,
            "token_type": "Bearer",
            "expires_in": ACCESS_TOKEN_LIFETIME_SECONDS,
            "refresh_token": refresh_token,
            "scope": AFTERLIFE_SCOPE,
        }

    async def connection_for_access_token(self, access_token: str) -> dict[str, Any] | None:
        row = await self._fetch_one(
            "SELECT connection.connection_id, connection.account_user_id,"
            "  connection.assistant_id, connection.connector_label"
            " FROM afterlife_oauth_tokens AS token"
            " JOIN afterlife_connections AS connection"
            "  ON connection.connection_id = token.connection_id"
            " WHERE token.token_hash = %(token_hash)s AND token.token_kind = 'access'"
            "  AND token.revoked_at IS NULL AND token.expires_at > now()"
            "  AND connection.revoked_at IS NULL",
            {"token_hash": hash_secret(access_token)},
        )
        if not row:
            return None
        return {
            "connection_id": row[0],
            "account_user_id": row[1],
            "assistant_id": row[2],
            "connector_label": row[3],
        }

    async def spend_refresh_token(self, refresh_token: str, client_id: str) -> str | None:
        """Revoke the refresh token and return the connection; ``None`` when not usable.

        A refresh token is single use (OAuth 2.1 rotation): the caller issues a
        new pair of tokens for the returned connection.
        """
        row = await self._fetch_one(
            "UPDATE afterlife_oauth_tokens AS token SET revoked_at = now()"
            " FROM afterlife_connections AS connection"
            " WHERE token.token_hash = %(token_hash)s AND token.token_kind = 'refresh'"
            "  AND token.revoked_at IS NULL AND token.expires_at > now()"
            "  AND connection.connection_id = token.connection_id"
            "  AND connection.revoked_at IS NULL"
            "  AND connection.client_id = %(client_id)s"
            " RETURNING token.connection_id",
            {"token_hash": hash_secret(refresh_token), "client_id": client_id},
        )
        return row[0] if row else None

    async def claim_connector_label(self, connection_id: str, connector_label: str) -> str | None:
        """Tie the connection to the address of the first request and return the tied label.

        The first MCP request of a connection records the address label of the
        connection (an empty label for ``/afterlife/mcp``). Every later call
        returns the label recorded first, so the caller compares the tied label
        with the label of the request and refuses a token presented at another
        address. Returns ``None`` when the connection is revoked or missing.
        """
        row = await self._fetch_one(
            "UPDATE afterlife_connections"
            " SET connector_label = COALESCE(connector_label, %(connector_label)s)"
            " WHERE connection_id = %(connection_id)s AND revoked_at IS NULL"
            " RETURNING connector_label",
            {"connection_id": connection_id, "connector_label": connector_label},
        )
        return row[0] if row else None

    async def bind_connection(self, connection_id: str, assistant_id: str) -> bool:
        """Bind the connection to the avatar, once. ``False`` when already bound."""
        row = await self._fetch_one(
            "UPDATE afterlife_connections SET assistant_id = %(assistant_id)s, bound_at = now()"
            " WHERE connection_id = %(connection_id)s AND assistant_id IS NULL"
            "  AND revoked_at IS NULL"
            " RETURNING connection_id",
            {"connection_id": connection_id, "assistant_id": assistant_id},
        )
        return row is not None

    # -- browser sessions (the one-click "Continue" on a later sign-in) -------

    async def create_browser_session(self, account_user_id: str, email: str) -> str:
        browser_session_token = new_secret()
        await self._execute(
            "INSERT INTO afterlife_browser_sessions"
            " (browser_session_hash, account_user_id, email, expires_at)"
            " VALUES (%(session_hash)s, %(account_user_id)s, %(email)s,"
            "  now() + make_interval(secs => %(lifetime)s))",
            {
                "session_hash": hash_secret(browser_session_token),
                "account_user_id": account_user_id,
                "email": email,
                "lifetime": BROWSER_SESSION_LIFETIME_SECONDS,
            },
        )
        return browser_session_token

    async def read_browser_session(self, browser_session_token: str) -> dict[str, Any] | None:
        if not browser_session_token:
            return None
        row = await self._fetch_one(
            "SELECT account_user_id, email FROM afterlife_browser_sessions"
            " WHERE browser_session_hash = %(session_hash)s AND expires_at > now()",
            {"session_hash": hash_secret(browser_session_token)},
        )
        return {"account_user_id": row[0], "email": row[1]} if row else None

    async def delete_browser_session(self, browser_session_token: str) -> None:
        if browser_session_token:
            await self._execute(
                "DELETE FROM afterlife_browser_sessions"
                " WHERE browser_session_hash = %(session_hash)s",
                {"session_hash": hash_secret(browser_session_token)},
            )
