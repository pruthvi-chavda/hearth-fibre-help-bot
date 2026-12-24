from __future__ import annotations

import re
from datetime import date
from pathlib import Path
from pydantic import BaseModel, Field, field_validator


class Article(BaseModel):
    article_id: str = Field(..., pattern=r"^A\d{2}$")
    title: str
    last_updated: date
    body: str
    source_file: str

    @field_validator("title", "body")
    @classmethod
    def must_not_be_empty(cls, v: str) -> str:
        v = v.strip()
        if not v:
            raise ValueError("Article title/body cannot be empty")
        return v

    @property
    def searchable_text(self) -> str:
        """Combined text for BM25 / TF-IDF indexing."""
        return f"{self.title}\n{self.body}"

    def to_prompt_block(self) -> str:
        """Clean XML block passed to the LLM with explicit metadata."""
        return (
            f'<article id="{self.article_id}" '
            f'title="{self.title}" '
            f'last_updated="{self.last_updated.isoformat()}">\n'
            f"{self.body}\n"
            f"</article>"
        )


_TITLE_RE = re.compile(r"^#\s+(.+)$", re.MULTILINE)
_ID_RE = re.compile(r"^Article:\s*(A\d+)\s*$", re.MULTILINE | re.IGNORECASE)
_DATE_RE = re.compile(r"^Last updated:\s*(\d{4}-\d{2}-\d{2})\s*$", re.MULTILINE | re.IGNORECASE)


def parse_article_file(file_path: Path) -> Article:
    raw = file_path.read_text(encoding="utf-8").strip()

    title_match = _TITLE_RE.search(raw)
    id_match = _ID_RE.search(raw)
    date_match = _DATE_RE.search(raw)

    if not (title_match and id_match and date_match):
        raise ValueError(f"Malformed article header in {file_path.name}")

    # Strip header lines so body holds only the article content
    body = _TITLE_RE.sub("", raw, count=1)
    body = _ID_RE.sub("", body, count=1)
    body = _DATE_RE.sub("", body, count=1).strip()

    return Article(
        article_id=id_match.group(1).upper(),
        title=title_match.group(1).strip(),
        last_updated=date.fromisoformat(date_match.group(1)),
        body=body,
        source_file=file_path.name,
    )


def load_articles(articles_dir: str | Path = "articles") -> list[Article]:
    folder = Path(articles_dir)
    if not folder.exists():
        raise FileNotFoundError(f"Articles directory not found: {folder.resolve()}")

    md_files = sorted(folder.glob("*.md"))
    if not md_files:
        raise ValueError(f"No .md files found in {folder.resolve()}")

    articles = [parse_article_file(f) for f in md_files]
    articles.sort(key=lambda a: a.article_id)
    return articles


if __name__ == "__main__":
    docs = load_articles("articles")
    print(f"Loaded {len(docs)} articles successfully.\n")
    print("Sorted by Last Updated (OLDEST FIRST — check for stale articles):")
    for a in sorted(docs, key=lambda x: x.last_updated):
        print(f"  {a.last_updated} | {a.article_id} | {a.title}")