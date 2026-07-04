"""Multi-format import: convert raw/* files to docs/*.md using markitdown.

raw/*.{pdf,docx,pptx,xlsx,html,txt,...} -> docs/*.md -> POST /index -> retrieval index

Markdown stays the canonical knowledge format; the original base filename is preserved.
Note: heading-based citations depend on clean headings. PDFs often lack semantic headings,
so PDF-derived docs are best queried with Vector RAG (chunk-based). Scanned/image PDFs need
the separate `markitdown-ocr` plugin.
"""
from __future__ import annotations

from pathlib import Path

from . import config
import logging

# Formats markitdown handles that we want to accept from raw/.
SUPPORTED_EXT = {
    ".pdf", ".docx", ".pptx", ".xlsx", ".xls",
    ".html", ".htm", ".txt", ".csv", ".json",
}


def import_raw(raw_dir=config.RAW_DIR, docs_dir=config.DOCS_DIR) -> list[str]:
    """Convert each supported file in ``raw_dir`` to a Markdown file in ``docs_dir``.

    Returns the list of ``docs/*.md`` filenames written (e.g. ``handbook.pdf`` ->
    ``handbook.md``).
    """
    from markitdown import MarkItDown

    raw_dir = Path(raw_dir)
    docs_dir = Path(docs_dir)
    docs_dir.mkdir(parents=True, exist_ok=True)

    converter = MarkItDown()
    written: list[str] = []
    logger = logging.getLogger(__name__)
    if not raw_dir.exists():
        return written

    for path in sorted(raw_dir.iterdir()):
        # ask
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        if ext not in SUPPORTED_EXT:
            logger.warning("Skipping unsupported file: %s (ext=%s)", path.name, ext)
            continue

        try:
            result = converter.convert(str(path))
        except Exception as exc:  # conversion failed
            logger.exception("Failed to convert %s: %s", path.name, exc)
            continue

        text = (result.text_content or "").strip()
        if not text:
            logger.warning("No text extracted from %s; skipping.", path.name)
            continue
        # Guarantee at least one H1 so the section parser produces a citable heading.
        if not text.lstrip().startswith("#"):
            title = path.stem.replace("_", " ").replace("-", " ").title()
            text = f"# {title}\n\n{text}"
        out_path = docs_dir / f"{path.stem}.md"
        out_path.write_text(text, encoding="utf-8")
        written.append(out_path.name)
    return written
