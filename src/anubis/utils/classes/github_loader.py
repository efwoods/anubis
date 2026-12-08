"""Read a GitHub profile or a GitHub repository as a document about the owner.

The generic web page reader sees only the visible text of ``github.com/<login>``,
which carries the profile README and little else: the pinned repositories, the
list of repositories and the README of each project never reach the avatar, so
an avatar given the GitHub address of the avatar's own person answered that
there were no projects. ``load_github_document`` reads the public GitHub REST
API (no credential; public data only), the pinned repositories from the
profile page, and the README files from ``raw.githubusercontent.com``, and
writes one plain-text document.
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any
from urllib.parse import urlsplit

import httpx

logger = logging.getLogger(__name__)

GITHUB_HOSTS = frozenset({"github.com", "www.github.com"})
GITHUB_API_BASE_URL = "https://api.github.com"
GITHUB_RAW_BASE_URL = "https://raw.githubusercontent.com"
GITHUB_REQUEST_TIMEOUT_SECONDS = 20.0
MAXIMUM_LISTED_REPOSITORIES = 40
MAXIMUM_README_CHARACTERS = 4000
MAXIMUM_PINNED_READMES = 6

# First path segments of github.com that are pages of GitHub, not accounts.
_RESERVED_FIRST_SEGMENTS = frozenset(
    {
        "about", "apps", "collections", "customer-stories", "enterprise", "events",
        "explore", "features", "issues", "login", "marketplace", "new",
        "notifications", "orgs", "organizations", "pricing", "pulls", "search",
        "security", "settings", "signup", "sponsors", "team", "topics", "trending",
    }
)
_LOGIN_PATTERN = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,38})$")
_REPOSITORY_NAME_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,100}$")


def github_target(url: str) -> tuple[str, str | None] | None:
    """``(login, repository or None)`` when ``url`` is a GitHub profile or repository."""
    try:
        parts = urlsplit(url if "://" in url else f"https://{url}")
    except ValueError:
        return None
    if (parts.hostname or "").lower() not in GITHUB_HOSTS:
        return None
    segments = [segment for segment in parts.path.split("/") if segment]
    if not segments or segments[0].lower() in _RESERVED_FIRST_SEGMENTS:
        return None
    login = segments[0]
    if not _LOGIN_PATTERN.match(login):
        return None
    if len(segments) == 1:
        return login, None
    repository = segments[1].removesuffix(".git")
    if not _REPOSITORY_NAME_PATTERN.match(repository):
        return None
    return login, repository


def pinned_repositories_from_profile_html(profile_html: str) -> list[dict[str, str]]:
    """The pinned repositories of a GitHub profile page, in the order shown."""
    from bs4 import BeautifulSoup

    pinned_repositories: list[dict[str, str]] = []
    soup = BeautifulSoup(profile_html or "", "html.parser")
    for pinned_item in soup.select(".pinned-item-list-item-content"):
        link = pinned_item.select_one("a[href]")
        if link is None:
            continue
        path_segments = [segment for segment in link["href"].split("/") if segment]
        if len(path_segments) < 2:
            continue
        description = pinned_item.select_one(".pinned-item-desc")
        language = pinned_item.select_one('[itemprop="programmingLanguage"]')
        pinned_repositories.append(
            {
                "owner": path_segments[-2],
                "name": path_segments[-1],
                "description": description.get_text(" ", strip=True) if description else "",
                "language": language.get_text(" ", strip=True) if language else "",
            }
        )
    return pinned_repositories


def _repository_line(repository: dict[str, Any]) -> str:
    details = [
        detail
        for detail in (
            repository.get("language") or "",
            f"{repository['stargazers_count']} stars"
            if repository.get("stargazers_count")
            else "",
            "fork" if repository.get("fork") else "",
            f"last pushed {str(repository.get('pushed_at') or '')[:10]}"
            if repository.get("pushed_at")
            else "",
            "topics: " + ", ".join(repository["topics"]) if repository.get("topics") else "",
        )
        if detail
    ]
    description = str(repository.get("description") or "").strip() or "no description"
    detail_text = f" ({'; '.join(details)})" if details else ""
    return f"- {repository.get('name')}: {description}{detail_text}"


def github_profile_document(
    *,
    account: dict[str, Any],
    pinned_repositories: list[dict[str, str]],
    repositories: list[dict[str, Any]],
    profile_readme: str,
    pinned_readmes: dict[str, str],
) -> str:
    """One plain-text document describing a GitHub account and the projects of the account."""
    login = str(account.get("login") or "")
    display_name = str(account.get("name") or login)
    lines = [
        f"GitHub profile of {display_name} (https://github.com/{login}).",
        f"{display_name} owns the GitHub account {login}.",
    ]
    for label, field_name in (
        ("Biography on GitHub", "bio"),
        ("Company", "company"),
        ("Location", "location"),
        ("Website", "blog"),
    ):
        if account.get(field_name):
            lines.append(f"{label}: {str(account[field_name]).strip()}")
    if account.get("public_repos") is not None:
        lines.append(
            f"{display_name} has {account['public_repos']} public repositories and"
            f" {account.get('followers', 0)} followers on GitHub."
        )
    if account.get("created_at"):
        lines.append(f"The GitHub account was created on {str(account['created_at'])[:10]}.")

    if pinned_repositories:
        lines.append("")
        lines.append(
            f"Pinned repositories: the projects {display_name} chose to feature at"
            " the top of the GitHub profile."
        )
        for pinned_repository in pinned_repositories:
            description = pinned_repository.get("description") or "no description"
            language = (
                f" ({pinned_repository['language']})"
                if pinned_repository.get("language")
                else ""
            )
            lines.append(
                f"- {pinned_repository['name']}: {description}{language}"
                f" https://github.com/{pinned_repository['owner']}/{pinned_repository['name']}"
            )

    if repositories:
        lines.append("")
        lines.append(
            f"Public repositories of {display_name}, most recently pushed first"
            f" (the first {len(repositories)}):"
        )
        lines.extend(_repository_line(repository) for repository in repositories)

    if profile_readme.strip():
        lines.append("")
        lines.append(f"Profile README written by {display_name}:")
        lines.append(profile_readme.strip()[:MAXIMUM_README_CHARACTERS])

    for repository_name, readme in pinned_readmes.items():
        if readme.strip():
            lines.append("")
            lines.append(f"README of the pinned repository {repository_name}:")
            lines.append(readme.strip()[:MAXIMUM_README_CHARACTERS])
    return "\n".join(lines).strip()


def github_repository_document(repository: dict[str, Any], readme: str) -> str:
    """One plain-text document describing a single GitHub repository."""
    owner_login = str((repository.get("owner") or {}).get("login") or "")
    lines = [
        f"GitHub repository {repository.get('full_name')}"
        f" (https://github.com/{repository.get('full_name')}), owned by the GitHub"
        f" account {owner_login}.",
        _repository_line(repository),
    ]
    if repository.get("homepage"):
        lines.append(f"Website: {repository['homepage']}")
    if readme.strip():
        lines.append("")
        lines.append("README of the repository:")
        lines.append(readme.strip()[: MAXIMUM_README_CHARACTERS * 3])
    return "\n".join(lines).strip()


async def _json_or_none(client: httpx.AsyncClient, url: str, **parameters: Any) -> Any:
    try:
        response = await client.get(
            url,
            params=parameters or None,
            headers={
                "Accept": "application/vnd.github+json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
        )
    except httpx.HTTPError as request_error:
        logger.warning("GitHub request failed for %s: %s", url, request_error)
        return None
    if response.status_code != 200:
        logger.info("GitHub answered %s for %s", response.status_code, url)
        return None
    return response.json()


async def _text_or_empty(client: httpx.AsyncClient, url: str) -> str:
    try:
        response = await client.get(url)
    except httpx.HTTPError:
        return ""
    return response.text if response.status_code == 200 else ""


async def load_github_document(url: str) -> str | None:
    """The document for a GitHub profile or repository address, or ``None``.

    ``None`` means the address is not a GitHub profile or repository, or GitHub
    did not answer (a private account, a rate limit): the caller then reads the
    address as an ordinary web page.
    """
    target = github_target(url)
    if target is None:
        return None
    login, repository_name = target
    async with httpx.AsyncClient(
        timeout=GITHUB_REQUEST_TIMEOUT_SECONDS,
        follow_redirects=True,
        headers={"User-Agent": "neural-nexus-avatar"},
    ) as client:
        if repository_name:
            repository = await _json_or_none(
                client, f"{GITHUB_API_BASE_URL}/repos/{login}/{repository_name}"
            )
            if not isinstance(repository, dict):
                return None
            readme = await _text_or_empty(
                client, f"{GITHUB_RAW_BASE_URL}/{login}/{repository_name}/HEAD/README.md"
            )
            return github_repository_document(repository, readme)

        account, repositories, profile_html, profile_readme = await asyncio.gather(
            _json_or_none(client, f"{GITHUB_API_BASE_URL}/users/{login}"),
            _json_or_none(
                client,
                f"{GITHUB_API_BASE_URL}/users/{login}/repos",
                sort="pushed",
                per_page=MAXIMUM_LISTED_REPOSITORIES,
                type="owner",
            ),
            _text_or_empty(client, f"https://github.com/{login}"),
            _text_or_empty(client, f"{GITHUB_RAW_BASE_URL}/{login}/{login}/HEAD/README.md"),
        )
        if not isinstance(account, dict):
            return None
        pinned_repositories = pinned_repositories_from_profile_html(profile_html)
        pinned_readme_texts = await asyncio.gather(
            *(
                _text_or_empty(
                    client,
                    f"{GITHUB_RAW_BASE_URL}/{pinned_repository['owner']}"
                    f"/{pinned_repository['name']}/HEAD/README.md",
                )
                for pinned_repository in pinned_repositories[:MAXIMUM_PINNED_READMES]
            )
        )
        return github_profile_document(
            account=account,
            pinned_repositories=pinned_repositories,
            repositories=repositories if isinstance(repositories, list) else [],
            profile_readme=profile_readme,
            pinned_readmes={
                pinned_repository["name"]: readme
                for pinned_repository, readme in zip(pinned_repositories, pinned_readme_texts)
            },
        )
