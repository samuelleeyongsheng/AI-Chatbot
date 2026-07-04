import math
import re
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path

# Docs and index paths
DOCS_DIR = Path(__file__).resolve().parents[3] / "docs"
INDEX_PATH = Path(__file__).resolve().parents[3] / ".kb" / "index.json"
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")

# matches sequences of lowercase letters and digits only, strips punctuation, whitespace, symbols automatically
TOKEN_RE = re.compile(r"[a-z0-9]+")

# filter words that no meaning for search and makes more powerful in BM25
STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "can",
    "do",
    "does",
    "for",
    "from",
    "how",
    "i",
    "is",
    "it",
    "my",
    "of",
    "the",
    "to",
    "what",
    "when",
    "which",
}


@dataclass
class Section:
    id: str              # "refund_policy.md#refund-timeline"  ← unique identifier
    file: str            # "refund_policy.md"                  ← which file
    heading: str         # "Refund Timeline"                   ← just this heading text
    heading_path: list[str]  # ["Refund Policy", "Refund Timeline"]  ← full breadcrumb
    content: str         # the raw text body under this heading
    tokens: list[str]    # ["refund", "timeline", "approved", "5", "7", "business"]

    # converts Section → plain dict so json.dumps() can serialize it
    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "file": self.file,
            "heading": self.heading,
            "heading_path": self.heading_path,
            "content": self.content,
            "tokens": self.tokens,
        }


sections: list[Section] = []     # ALL sections from ALL files, loaded in memory
doc_freq: Counter[str] = Counter()  # {"refund": 3, "cancel": 2, ...}
                                     # how many sections contain each token
avg_doc_len = 0.0                # average number of tokens per section
files_indexed = 0                # count of .md files processed


# Ex: "Non-Refundable Items!" → "non-refundable-items"
def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "section"

# Ex: "Refund Timeline" → ["refund", "timeline"] and filter out stop words
def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOP_WORDS]


def parse_markdown(path: Path) -> list[Section]:
    # Parse one Markdown file into section-level records.
    # Retrieval unit: heading section (not the whole file).
    # Each Section id looks like "refund_policy.md#refund-timeline".

    file = path.name
    result: list[Section] = []

    lines = path.read_text(encoding="utf-8").splitlines()

    # Stack tracks the current heading hierarchy: [(level, heading_text), ...]
    heading_stack: list[tuple[int, str]] = []
    current_heading: str | None = None
    current_content_lines: list[str] = []

    def flush_section() -> None:
        if current_heading is None:
            return
        # heading_path is the full breadcrumb already in the stack
        heading_path = [h for _, h in heading_stack]
        content = "\n".join(current_content_lines).strip()
        slug = slugify(current_heading)
        section_id = f"{file}#{slug}"
        # tokens: terms from heading + body (deduplication kept intentionally for TF)
        tokens = tokenize(current_heading) + tokenize(content)
        result.append(Section(
            id=section_id,
            file=file,
            heading=current_heading,
            heading_path=heading_path,
            content=content,
            tokens=tokens,
        ))

    for line in lines:
        m = HEADING_RE.match(line)
        if m:
            flush_section()
            level = len(m.group(1))   # number of '#' chars
            heading_text = m.group(2)
            # Pop all headings at the same level or deeper, then push this one
            heading_stack = [(l, h) for l, h in heading_stack if l < level]
            heading_stack.append((level, heading_text))
            current_heading = heading_text
            current_content_lines = []
        else:
            if current_heading is not None:
                current_content_lines.append(line)

    flush_section()
    return result


def write_index_json(index_path: Path = INDEX_PATH) -> None:
    # Persist the section index to .kb/index.json so it is inspectable.
    index_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "sections": [s.to_dict() for s in sections],
        "stats": {
            "files_indexed": files_indexed,
            "sections_indexed": len(sections),
            "avg_doc_len": avg_doc_len,
            "doc_freq": dict(doc_freq),
        },
    }
    index_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def rebuild_stats() -> None:
    # Rebuild doc_freq, avg_doc_len, and files_indexed from in-memory sections.
    global doc_freq, avg_doc_len, files_indexed

    doc_freq.clear()
    for section in sections:
        # Count each *unique* token once per section (document frequency, not term frequency)
        for token in set(section.tokens):
            doc_freq[token] += 1

    avg_doc_len = (
        sum(len(s.tokens) for s in sections) / len(sections) if sections else 0.0
    )
    files_indexed = len({s.file for s in sections})


def load_index_json(index_path: Path = INDEX_PATH) -> tuple[int, int]:
    # Load .kb/index.json into the in-memory sections list.
    global sections

    if not index_path.exists():
        return 0, 0

    payload = json.loads(index_path.read_text(encoding="utf-8"))
    sections = [
        Section(
            id=item["id"],
            file=item["file"],
            heading=item["heading"],
            heading_path=item["heading_path"],
            content=item["content"],
            tokens=item["tokens"],
        )
        for item in payload["sections"]
    ]
    rebuild_stats()
    return files_indexed, len(sections)


def build_index(docs_dir: Path = DOCS_DIR) -> tuple[int, int]:
    global sections, doc_freq, avg_doc_len, files_indexed

    # Build an in-memory section index from all docs/*.md files.
    sections = []
    doc_freq = Counter()
    avg_doc_len = 0.0
    files_indexed = 0

    for md_file in sorted(docs_dir.glob("*.md")):
        file_sections = parse_markdown(md_file)
        sections.extend(file_sections)

    rebuild_stats()
    write_index_json()
    return files_indexed, len(sections)


def bm25_score(query_tokens: list[str], section: Section, k1: float = 1.5, b: float = 0.75) -> float:
    # Score one section for a query using the BM25 ranking function.
    #
    # Formula per term t:
    #   IDF(t) = log((N - df(t) + 0.5) / (df(t) + 0.5) + 1)
    #   TF_norm = tf * (k1 + 1) / (tf + k1 * (1 - b + b * |D| / avg_doc_len))
    #   term_score = IDF(t) * TF_norm
    #
    # Heading boost: multiply by 1.5 when the query term also appears in heading_path.

    if not query_tokens or not sections or avg_doc_len == 0:
        return 0.0

    N = len(sections)
    tf_map = Counter(section.tokens)
    doc_len = len(section.tokens)
    heading_tokens = set(tokenize(" ".join(section.heading_path)))

    score = 0.0
    for token in query_tokens:
        tf = tf_map[token]
        if tf == 0:
            continue  # term not present in this section
        df = doc_freq.get(token, 0)
        idf = math.log((N - df + 0.5) / (df + 0.5) + 1)
        norm_tf = tf * (k1 + 1) / (tf + k1 * (1 - b + b * doc_len / avg_doc_len))
        term_score = idf * norm_tf
        if token in heading_tokens:
            term_score *= 1.5   # boost terms that appear in the section heading
        score += term_score

    return score


def search(query: str, k: int = 3) -> list[tuple[Section, float]]:
    # tokenize the user's question
    query_tokens = tokenize(query)          
    ranked = [
        (section, bm25_score(query_tokens, section))
        for section in sections
    ]
    # highest score first
    ranked.sort(key=lambda item: item[1], reverse=True)  
    # return top-k, but only if score > 0 (0 means zero keyword overlap)
    return [(section, score) for section, score in ranked[:k] if score > 0]
