from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import yaml


@dataclass
class Entry:
    id: str
    title: str
    tags: list[str]
    questions: list[str]
    content: str
    source: str
    path: str

    def searchable_text(self) -> str:
        parts = [
            self.title,
            " ".join(self.tags),
            " ".join(self.questions),
            self.content,
        ]
        return "\n".join(part for part in parts if part.strip())


def _split_frontmatter(text: str) -> tuple[dict, str]:
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) >= 3:
            try:
                meta = yaml.safe_load(parts[1]) or {}
            except yaml.YAMLError:
                meta = {}
            if isinstance(meta, dict):
                return meta, parts[2].lstrip("\n")
    return {}, text


def _as_list(value) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [item.strip() for item in re.split(r"[,，、;；]", value) if item.strip()]
    if isinstance(value, Iterable):
        return [str(item).strip() for item in value if str(item).strip()]
    return [str(value)]


def _slug(value: str) -> str:
    slug = re.sub(r"[^\w一-鿿]+", "-", value.strip().lower())
    return slug.strip("-") or "entry"


def _split_sections(body: str) -> list[tuple[str, str]]:
    """Split a markdown body on '## ' headings.

    Files with no level-2 headings become a single entry.
    """

    matches = list(re.finditer(r"(?m)^##\s+(.+?)\s*$", body))
    if not matches:
        return [("", body.strip())]
    sections: list[tuple[str, str]] = []
    for index, match in enumerate(matches):
        heading = match.group(1).strip()
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(body)
        sections.append((heading, body[start:end].strip()))
    return sections


def load_entries(knowledge_dir: str | Path) -> list[Entry]:
    """Load top-level knowledge/*.md files.

    Files starting with '_' and README.md are treated as templates/docs and skipped.
    Sub-directories (e.g. knowledge/_templates/) are not indexed.
    """

    root = Path(knowledge_dir)
    entries: list[Entry] = []
    if not root.exists():
        return entries

    for path in sorted(root.glob("*.md")):
        if path.name.startswith("_") or path.name.lower() == "readme.md":
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except OSError:
            continue

        meta, body = _split_frontmatter(text)
        if not body.strip():
            continue

        sections = _split_sections(body)
        file_id = str(meta.get("id") or path.stem)
        file_title = str(meta.get("title") or path.stem)
        tags = _as_list(meta.get("tags"))
        questions = _as_list(meta.get("questions"))
        source = str(meta.get("source") or path.name)

        for heading, section_body in sections:
            content = section_body.strip()
            if len(content) < 20:
                continue
            # Placeholders must never be retrievable as facts.
            if "TODO" in content or "待补充" in content:
                continue
            title = heading or file_title
            entry_id = file_id if len(sections) == 1 else f"{file_id}#{_slug(heading)}"
            entries.append(
                Entry(
                    id=entry_id,
                    title=title,
                    tags=tags,
                    questions=questions,
                    content=content,
                    source=source,
                    path=str(path),
                )
            )
    return entries
