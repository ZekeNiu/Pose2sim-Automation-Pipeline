"""Offline, revision-pinned anatomy excerpts keyed by atlas names_en.

This is reference material about an anatomical structure. It never
selects a model path or supplies simulation parameters.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from urllib.parse import quote


_DATA = Path(__file__).with_name("atlas") / "learning.json"
_DIGEST = "86235c85fe41383dc39678878fa0aea470f58bdf0ad02dfe8ae8ef46cd8c3345"
_LABELS = ("起点", "止点", "功能", "神经支配")


@dataclass(frozen=True)
class Lesson:
    name: str
    fields: tuple[tuple[str, str], ...]
    sources: tuple[tuple[str, str], ...]
    originals: tuple[tuple[str, str], ...] = ()
    license: str = "CC BY-SA 4.0"
    license_url: str = "https://creativecommons.org/licenses/by-sa/4.0/deed.zh-hans"

    @property
    def source(self) -> str:
        return self.sources[0][0]

    @property
    def url(self) -> str:
        return self.sources[0][1]


def _read(path: Path) -> dict[str, Lesson]:
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != _DIGEST:
        return {}
    data = json.loads(raw)
    result = {}
    for record in data["lessons"]:
        fields, originals, sources = [], [], {}
        for label in _LABELS:
            field = record["fields"].get(label)
            if field:
                fields.append((label, field["text"]))
                if "original" in field:
                    originals.append((label, field["original"]))
                page = data["sources"][field["page"]]
                url = page["url"]
                if field.get("section"):
                    url += "#" + quote(field["section"])
                sources.setdefault(page["title"], url)
                if field.get("url"):
                    title = field["url"].split("/wiki/")[-1].replace("_", " ")
                    sources.setdefault(title, field["url"])
        lesson = Lesson(record["name"], tuple(fields), tuple(sources.items()), tuple(originals))
        for key in record["atlas"]:
            result[key] = lesson
    return result


@lru_cache(maxsize=1)
def _index() -> dict[str, Lesson]:
    try:
        return _read(_DATA)
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def catalog() -> dict[str, Lesson]:
    """Return a copy so filtering for one view never edits the shared index."""
    return _index().copy()


def lookup(name_en: str) -> Lesson | None:
    """Exact lookup only. Several atlas parts can refer to the same whole muscle."""
    return _index().get(name_en)
