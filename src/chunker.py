"""
chunker.py
----------
Turn the cleaned page texts into retrieval chunks.

Strategy: paragraph-aware sliding window
  * lines are merged into paragraphs (sentence punctuation / list markers
    decide where a paragraph ends)
  * paragraphs are packed into chunks of ~TARGET characters with a one
    paragraph overlap so an answer that crosses a boundary is not lost
  * each chunk keeps metadata: page range, chapter (الباب) and the last
    article heading ("المادة ...") seen before it
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from typing import List

from arabic_preprocess import clean_noise, repair_split_words, fix_font_errors

TARGET = 850      # preferred chunk size in characters
MAX_CHARS = 1300  # hard upper limit for a single chunk

# chapter ranges taken from the bylaw's table of contents (PDF page numbers)
CHAPTERS = [
    (5, 6, "الباب الأول: التقديم"),
    (7, 13, "الباب الثاني: الهيكل التنظيمي والتعريفات"),
    (14, 23, "الباب الثالث: قبول الطلاب ونظام الدراسة"),
    (24, 31, "الباب الرابع: تقويم الطلاب ومتطلبات التخرج"),
    (32, 34, "الباب الخامس: تأديب الطلاب"),
    (35, 37, "الباب السادس: حقوق وواجبات الطالب"),
    (38, 38, "الباب السابع: الأحكام العامة"),
    (39, 39, "الباب الثامن: البرامج العلمية"),
    (40, 85, "برنامج هندسة الذكاء الاصطناعي"),
    (86, 134, "برنامج نظم الاتصالات الحديثة"),
    (135, 999, "برنامج هندسة التشييد وإدارة المشروعات"),
]

# ordinal of an article: "الأولى", "الثانية عشر", "الحادية والعشرون", "الثانية:والثلاثون" ...
_ORD = (r"(?:ال)?(?!سابق|تالي)[\u0621-\u064A]+"
        r"(?:\s*:?\s*(?:عشر|و?(?:ال)?عشرون|و?(?:ال)?ثلاثون))?")
_ARTICLE = re.compile(rf"^(المادة\s+{_ORD})")
_LIST_MARK = re.compile(r"^(\d+\s*[.)]|[-–•])$")
_SENT_END = re.compile(r"[.؟!:]$")


@dataclass
class Chunk:
    id: int
    text: str
    page_start: int
    page_end: int
    chapter: str
    heading: str

    def to_dict(self) -> dict:
        return asdict(self)


def chapter_of(page: int) -> str:
    for a, b, name in CHAPTERS:
        if a <= page <= b:
            return name
    return "—"


def _page_paragraphs(text: str, clean: bool = True) -> List[str]:
    """Clean one page (optional) and merge its lines into paragraphs."""
    if clean:
        text = clean_noise(text)
        # words split across a newline by the PDF font ("ال\nخامسة")
        text = re.sub(r"(?<![\u0621-\u064A])(ال[أإآ]?)\n(?=[\u0621-\u064A])", r"\1", text)
        text = fix_font_errors(repair_split_words(text))
    paras: List[str] = []
    cur: List[str] = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        if line.startswith("المادة") and len(line) < 80 and cur:
            paras.append(" ".join(cur)); cur = []      # article heading starts a paragraph
        if _LIST_MARK.match(line):          # "1." / "-" on its own line
            if cur:
                paras.append(" ".join(cur)); cur = []
            cur.append(line)
            continue
        cur.append(line)
        if _SENT_END.search(line) and len(" ".join(cur)) > 60:
            paras.append(" ".join(cur)); cur = []
    if cur:
        paras.append(" ".join(cur))
    return [re.sub(r"\s+", " ", p).strip() for p in paras if len(p.strip()) > 2]


_INLINE_MARK = re.compile(rf"(?=المادة\s+{_ORD}\s*[:：])")


def _split_inline(para: str) -> List[str]:
    """Split a paragraph where a colon-terminated 'المادة ...:' marker starts."""
    parts = [x.strip() for x in _INLINE_MARK.split(para) if x.strip()]
    return parts or [para]


def build_chunks(pages: List[dict], clean: bool = True) -> List[Chunk]:
    """pages: [{'page': int, 'text': str}, ...]"""
    chunks: List[Chunk] = []
    buf: List[tuple] = []          # (paragraph, page, heading)
    heading = ""

    def flush(keep_last: bool = True):
        nonlocal buf
        if not buf:
            return
        text = " ".join(p for p, _, _ in buf).strip()
        pgs = [pg for _, pg, _ in buf]
        chunks.append(Chunk(len(chunks), text, min(pgs), max(pgs),
                            chapter_of(min(pgs)), buf[0][2]))
        buf = buf[-1:] if keep_last and len(buf) > 1 else []

    for pg in pages:
        for raw_para in _page_paragraphs(pg["text"], clean=clean):
            for para in _split_inline(raw_para):
                m = _ARTICLE.match(para)
                if m:
                    flush(keep_last=False)       # a new article starts a new chunk
                    heading = re.sub(r"\s*:\s*", " ", re.sub(r"\s+", " ", m.group(1))).strip()
                size = sum(len(p) for p, _, _ in buf)
                if buf and size + len(para) > TARGET:
                    flush()
                if len(para) > MAX_CHARS:        # very long paragraph -> split on words
                    piece = ""
                    for w in para.split(" "):
                        if len(piece) + len(w) > TARGET and piece:
                            buf.append((piece.strip(), pg["page"], heading)); flush(keep_last=False)
                            piece = ""
                        piece += w + " "
                    if piece.strip():
                        buf.append((piece.strip(), pg["page"], heading))
                else:
                    buf.append((para, pg["page"], heading))
    flush(keep_last=False)
    return chunks


def save_chunks(chunks: List[Chunk], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump([c.to_dict() for c in chunks], f, ensure_ascii=False, indent=1)


def load_chunks(path: str) -> List[Chunk]:
    with open(path, encoding="utf-8") as f:
        return [Chunk(**d) for d in json.load(f)]


if __name__ == "__main__":
    pages = json.load(open("data/pages.json", encoding="utf-8"))
    ch = build_chunks(pages)
    save_chunks(ch, "data/chunks.json")
    lens = [len(c.text) for c in ch]
    print(f"{len(ch)} chunks | mean {sum(lens)/len(lens):.0f} chars | max {max(lens)} | min {min(lens)}")
