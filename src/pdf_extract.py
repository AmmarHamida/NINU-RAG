"""
pdf_extract.py
--------------
Extract clean Arabic text from the bylaw PDF, page by page.

Why this module exists
~~~~~~~~~~~~~~~~~~~~~~
The PDF was exported from Word with fonts whose ToUnicode map stores the
lam-alef ligature (لا / لأ / لإ / لآ) as the two characters in the *wrong*
order ("ال" instead of "لا"). A naive text dump therefore turns
"اللائحة" into "الالئحة" and "الإسماعيلية" into "اإلسماعيلية".

The broken ligature glyph is recognisable in PyMuPDF's `rawdict` output:
the alef-form character has (almost) zero width and is directly followed by
a lam. Swapping the two characters restores the correct text.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

import pymupdf  # PyMuPDF

ALEF_FORMS = set("اأإآ")
HEADER_Y = 95      # anything above this (pt) is the repeated page header
FOOTER_Y = 760     # anything below this (pt) is the repeated page footer


@dataclass
class Page:
    number: int          # 1-based page number in the PDF
    text: str


def _fix_ligatures(chars: list) -> str:
    """Rebuild a line of text from rawdict chars, repairing lam-alef."""
    out: List[str] = []
    i = 0
    while i < len(chars):
        c = chars[i]["c"]
        x0, _, x1, _ = chars[i]["bbox"]
        if (
            c in ALEF_FORMS
            and (x1 - x0) < 0.5
            and i + 1 < len(chars)
            and chars[i + 1]["c"] == "ل"
        ):
            out.append("ل" + c)   # correct order: lam then alef-form
            i += 2
            continue
        out.append(c)
        i += 1
    return "".join(out)


def extract_pages(pdf_path: str, skip_first: int = 3, repair: bool = True) -> List[Page]:
    """Return the text of every page (cover / team pages skipped).
    repair=False gives the naive PyMuPDF dump (used as a baseline in the
    extraction-repair experiment)."""
    doc = pymupdf.open(pdf_path)
    pages: List[Page] = []
    for idx, page in enumerate(doc):
        if idx < skip_first:
            continue
        if not repair:
            clip = pymupdf.Rect(0, HEADER_Y, page.rect.width, FOOTER_Y)
            pages.append(Page(number=idx + 1, text=page.get_text("text", clip=clip).strip()))
            continue
        raw = page.get_text("rawdict")
        lines: List[str] = []
        for block in raw["blocks"]:
            for line in block.get("lines", []):
                y0 = line["bbox"][1]
                if y0 < HEADER_Y or y0 > FOOTER_Y:
                    continue  # repeated header / footer
                chars = [c for span in line["spans"] for c in span["chars"]]
                txt = _fix_ligatures(chars).strip()
                if txt:
                    lines.append(txt)
        text = "\n".join(lines)
        text = re.sub(r"[ \t]+", " ", text)
        pages.append(Page(number=idx + 1, text=text))
    return pages


if __name__ == "__main__":
    import sys

    pgs = extract_pages(sys.argv[1] if len(sys.argv) > 1 else "data/bylaw.pdf")
    print(f"{len(pgs)} pages extracted")
    print(pgs[5].text[:600])
