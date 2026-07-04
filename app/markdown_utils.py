"""Parse Markdown files into heading-bounded sections (shared by both strategies)."""
from __future__ import annotations

import re
from pathlib import Path

from .retrieval.base import Section

# ATX headings: 1-6 leading '#', then the title, with optional trailing '#'s.
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")


def slugify(heading: str) -> str:
    """GitHub-style heading slug.

    ``## Refund Timeline`` -> ``refund-timeline`` so a section's citation becomes
    ``refund_policy.md#refund-timeline``.
    """
    text = heading.strip().lower()
    text = re.sub(r"[`*_~]", "", text)        # drop inline markdown emphasis/code marks
    text = re.sub(r"[^\w\s-]", "", text)      # drop other punctuation
    text = re.sub(r"\s+", "-", text)          # spaces -> hyphens
    text = re.sub(r"-+", "-", text)           # collapse repeats
    return text.strip("-")


def _title_from_filename(filename: str) -> str:
    return Path(filename).stem.replace("_", " ").replace("-", " ").strip().title()


def parse_markdown_file(path: str | Path) -> list[Section]:
    """Split one Markdown file into a list of :class:`Section` objects.

    Each heading starts a new section that holds the text up to the next heading.
    Content before the first heading is attached to a section titled from the filename.
    Duplicate slugs within a file get ``-1``, ``-2`` suffixes (GitHub behaviour).
    """
    path = Path(path)
    filename = path.name
    lines = path.read_text(encoding="utf-8").splitlines()

    sections: list[Section] = []
    seen_slugs: dict[str, int] = {}

    cur_heading: str | None = None
    cur_level = 0
    cur_slug = ""
    buf: list[str] = []

    def flush() -> None:
        nonlocal buf
        content = "\n".join(buf).strip()
        if cur_heading is None and not content:
            buf = []
            return  # skip empty preamble before the first heading

        if cur_heading is None:
            heading = _title_from_filename(filename)
            slug = slugify(heading)
            level = 0
        else:
            heading = cur_heading
            slug = cur_slug
            level = cur_level

        if slug in seen_slugs:
            seen_slugs[slug] += 1
            slug = f"{slug}-{seen_slugs[slug]}"
        else:
            seen_slugs[slug] = 0

        sections.append(
            Section(file=filename, heading=heading, slug=slug, level=level, content=content)
        )
        buf = []

    for line in lines:
        match = _HEADING_RE.match(line)
        if match:
            flush()
            cur_level = len(match.group(1))
            cur_heading = match.group(2).strip()
            cur_slug = slugify(cur_heading)
        else:
            buf.append(line)
    flush()
    return sections


def parse_docs_dir(docs_dir: str | Path) -> list[Section]:
    """Parse every ``*.md`` file in ``docs_dir`` (sorted) into sections."""
    docs_dir = Path(docs_dir)
    sections: list[Section] = []
    for md_path in sorted(docs_dir.glob("*.md")):
        sections.extend(parse_markdown_file(md_path))
    return sections
