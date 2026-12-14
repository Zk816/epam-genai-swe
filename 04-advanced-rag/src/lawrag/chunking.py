import re
from dataclasses import dataclass

from lawrag.config import settings

ARTICLE_RE = re.compile(r"^Статья \d+(?:-\d+)*\.[^\n]*", re.MULTILINE)


@dataclass(frozen=True)
class Chunk:
    ordinal: int
    article: str
    text: str


def split_articles(text: str) -> list[tuple[str, str]]:
    starts = list(ARTICLE_RE.finditer(text))
    if not starts:
        return [("Текст", text)]
    sections = [("Преамбула", text[: starts[0].start()])]
    for m, nxt in zip(starts, starts[1:] + [None]):
        sections.append((m.group(0).strip(), text[m.start() : nxt.start() if nxt else len(text)]))
    return [(title, body.strip()) for title, body in sections if body.strip()]


def snap(text: str, end: int) -> int:
    if end >= len(text):
        return len(text)
    window = text[max(0, end - 200) : end]
    for marker in ("\n", ". ", "; ", " "):
        found = window.rfind(marker)
        if found != -1:
            return end - len(window) + found + len(marker)
    return end


def windows(text: str, size: int, overlap: int) -> list[str]:
    pieces, start = [], 0
    while start < len(text):
        end = snap(text, start + size)
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(snap(text, end - overlap), start + 1)
    return [p for p in pieces if p]


def chunk_law(text: str, size: int = settings.chunk_size, overlap: int = settings.chunk_overlap) -> list[Chunk]:
    chunks: list[Chunk] = []
    for title, body in split_articles(text):
        ref = title.split(".")[0] if title.startswith("Статья") else title
        for i, piece in enumerate(windows(body, size, overlap)):
            text_with_heading = piece if i == 0 or title == "Преамбула" else f"{title}\n{piece}"
            chunks.append(Chunk(ordinal=len(chunks), article=ref, text=text_with_heading))
    return chunks


def chunk_header(law: dict, article: str) -> str:
    status = "" if law["status"] == "in force" else f" ({law['status']})"
    return f"{law['title']} № {law['number']}{status}. {article}"
