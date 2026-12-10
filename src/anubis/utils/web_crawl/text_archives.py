"""Plain-text archives whose files wrap a work in a header and a footer.

A plain-text file from a public archive is not only the work. The Internet
Classics Archive opens every file with a provenance header (the archive name,
the address of the work, the title, the author, the translator) and closes
every file with a copyright statement. The header and the footer are the
archive talking, not the author of the work, so the header and the footer must
never be stored as the words of the author.

Each registered host has one rule. The rule lifts the title, the author and
the translator out of the header into metadata, and returns the body of the
work with the header and the footer removed.

Adding an archive is one entry in ``TEXT_ARCHIVE_RULES``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Dict, Optional
from urllib.parse import urlparse

_DIVIDER_LINE = re.compile(r"^\s*-{20,}\s*$")
_AUTHOR_LINE = re.compile(r"^\s*By\s+(?P<author>.+?)\s*$", re.IGNORECASE)
_TRANSLATOR_LINE = re.compile(
    r"^\s*Translated\s+by\s+(?P<translator>.+?)\s*$", re.IGNORECASE
)
# The provenance header of an archive file is short. A divider line found
# deeper than this many lines belongs to the work, not to the header.
_MAXIMUM_HEADER_LINES = 40
# The copyright footer of an archive file is short. A divider line found
# further than this many lines from the end belongs to the work.
_MAXIMUM_FOOTER_LINES = 40


@dataclass(frozen=True)
class ArchivedWork:
    """The body of one archived work and what the archive header says of the work."""

    body: str
    work_title: Optional[str] = None
    author_name: Optional[str] = None
    translator_name: Optional[str] = None

    def metadata(self) -> Dict[str, str]:
        """Return the header fields that are present, keyed for document metadata."""
        fields = {
            "work_title": self.work_title,
            "work_author_name": self.author_name,
            "translator_name": self.translator_name,
        }
        return {key: value for key, value in fields.items() if value}


def parse_internet_classics_archive_text(text: str) -> ArchivedWork:
    """Split an Internet Classics Archive text file into header fields and body.

    The header ends at the first divider line and the footer starts at the last
    divider line that is followed by the words "Copyright statement". A file
    without a header divider is returned whole, with no header fields.
    """
    lines = (text or "").splitlines()
    header_end_index: Optional[int] = None
    for line_index, line in enumerate(lines[:_MAXIMUM_HEADER_LINES]):
        if _DIVIDER_LINE.match(line):
            header_end_index = line_index
            break
    if header_end_index is None:
        return ArchivedWork(body=(text or "").strip())

    header_lines = [line.strip() for line in lines[:header_end_index]]
    author_name: Optional[str] = None
    translator_name: Optional[str] = None
    author_line_index: Optional[int] = None
    for line_index, header_line in enumerate(header_lines):
        author_match = _AUTHOR_LINE.match(header_line)
        if author_match and author_name is None:
            author_name = author_match.group("author")
            author_line_index = line_index
            continue
        translator_match = _TRANSLATOR_LINE.match(header_line)
        if translator_match and translator_name is None:
            translator_name = translator_match.group("translator")

    # The title is the last non-empty header line above the "By <author>" line.
    work_title: Optional[str] = None
    if author_line_index is not None:
        for header_line in reversed(header_lines[:author_line_index]):
            if header_line:
                work_title = header_line
                break

    body_end_index = len(lines)
    footer_search_start = max(header_end_index + 1, len(lines) - _MAXIMUM_FOOTER_LINES)
    for line_index in range(len(lines) - 1, footer_search_start - 1, -1):
        if not _DIVIDER_LINE.match(lines[line_index]):
            continue
        following_text = " ".join(lines[line_index + 1 : line_index + 4]).lower()
        if "copyright" in following_text:
            body_end_index = line_index
        break

    body = "\n".join(lines[header_end_index + 1 : body_end_index]).strip()
    return ArchivedWork(
        body=body,
        work_title=work_title,
        author_name=author_name,
        translator_name=translator_name,
    )


TEXT_ARCHIVE_RULES: Dict[str, Callable[[str], ArchivedWork]] = {
    "classics.mit.edu": parse_internet_classics_archive_text,
}


def is_work_published_by_registered_text_archive(metadata: dict) -> bool:
    """Whether the metadata of a document names a work read from a registered text archive.

    True only when the address the document was fetched from is on a host in
    ``TEXT_ARCHIVE_RULES`` and the archive header named an author, which only
    ``read_archived_work`` writes. A registered text archive publishes edited
    editions of historical works, so the views a historical author states in
    the work (Aristotle on slavery in the Politics) are the published record
    and not a breach of the terms of service by the person who uploads the
    work.
    """
    if not str(metadata.get("work_author_name") or "").strip():
        return False
    try:
        host = (urlparse(str(metadata.get("source") or "")).hostname or "").lower()
    except ValueError:
        return False
    return host in TEXT_ARCHIVE_RULES


def read_archived_work(url: str, text: str) -> ArchivedWork:
    """Apply the rule registered for the host of ``url`` to ``text``.

    A host with no registered rule returns ``text`` unchanged as the body, with
    no header fields.
    """
    try:
        host = (urlparse(url).hostname or "").lower()
    except ValueError:
        host = ""
    archive_rule = TEXT_ARCHIVE_RULES.get(host)
    if archive_rule is None:
        return ArchivedWork(body=(text or "").strip())
    return archive_rule(text)


__all__ = [
    "ArchivedWork",
    "TEXT_ARCHIVE_RULES",
    "is_work_published_by_registered_text_archive",
    "parse_internet_classics_archive_text",
    "read_archived_work",
]
