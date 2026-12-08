"""Unit tests for the GitHub profile and repository reader (no network)."""

from src.anubis.utils.classes.github_loader import (
    github_profile_document,
    github_repository_document,
    github_target,
    pinned_repositories_from_profile_html,
)


def test_github_addresses_are_recognised_as_profile_or_repository():
    assert github_target("http://github.com/efwoods") == ("efwoods", None)
    assert github_target("github.com/efwoods/") == ("efwoods", None)
    assert github_target("https://github.com/efwoods/anubis.git") == ("efwoods", "anubis")
    assert github_target("https://github.com/efwoods/anubis/issues/3") == ("efwoods", "anubis")
    assert github_target("https://github.com/settings/profile") is None
    assert github_target("https://github.com/") is None
    assert github_target("https://example.com/efwoods") is None
    assert github_target("https://gist.github.com/efwoods") is None


def test_pinned_repositories_are_read_from_the_profile_page():
    profile_html = """
    <div class="pinned-item-list-item-content">
      <a href="/efwoods/CRCNS"><span class="repo">CRCNS</span></a>
      <p class="pinned-item-desc">Explore CRCNS data.</p>
      <span itemprop="programmingLanguage">Jupyter Notebook</span>
    </div>
    <div class="pinned-item-list-item-content">
      <a href="/efwoods/anubis"><span class="repo">anubis</span></a>
    </div>
    """
    assert pinned_repositories_from_profile_html(profile_html) == [
        {
            "owner": "efwoods",
            "name": "CRCNS",
            "description": "Explore CRCNS data.",
            "language": "Jupyter Notebook",
        },
        {"owner": "efwoods", "name": "anubis", "description": "", "language": ""},
    ]
    assert pinned_repositories_from_profile_html("") == []


def test_the_profile_document_names_the_pinned_repositories_and_the_projects():
    document = github_profile_document(
        account={"login": "efwoods", "name": "Evan Woods", "bio": "Engineer", "public_repos": 2, "followers": 1},
        pinned_repositories=[
            {"owner": "efwoods", "name": "CRCNS", "description": "Explore CRCNS data.", "language": "Python"}
        ],
        repositories=[
            {"name": "anubis", "description": "Avatars", "language": "Python", "stargazers_count": 3, "pushed_at": "2026-12-01T00:00:00Z"}
        ],
        profile_readme="Hello, I build avatars.",
        pinned_readmes={"CRCNS": "Motor cortex decoding."},
    )
    assert "GitHub profile of Evan Woods (https://github.com/efwoods)." in document
    assert "Pinned repositories" in document
    assert "- CRCNS: Explore CRCNS data. (Python) https://github.com/efwoods/CRCNS" in document
    assert "- anubis: Avatars (Python; 3 stars; last pushed 2026-12-01)" in document
    assert "Hello, I build avatars." in document
    assert "README of the pinned repository CRCNS:" in document


def test_the_repository_document_carries_the_readme():
    document = github_repository_document(
        {"full_name": "efwoods/anubis", "name": "anubis", "owner": {"login": "efwoods"}, "description": "Avatars"},
        "How to run the project.",
    )
    assert "GitHub repository efwoods/anubis" in document
    assert "How to run the project." in document
