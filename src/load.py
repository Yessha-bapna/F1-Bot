"""
Load and clean the FIA 2026 Sporting Regulations PDF.
Corpus: FIA 2026 F1 Regulations, Section B [Sporting], Issue 07 (2026-06-25).
"""
from pathlib import Path
import re
import urllib.request

PDF_URL = (
    "https://www.fia.com/system/files/documents/"
    "fia_2026_f1_regulations_-_section_b_sporting_-_iss_07_-_2026-06-25.pdf"
)
PDF_PATH = Path("data/sporting_regs.pdf")

BOILERPLATE_LINES = {
    "0", "B",
    "2026 Formula 1: Sporting Regulations",
    "©2026 Fédération Internationale de l’Automobile",
    "25 June 2026", "Issue 07",
    "SECTION B: SPORTING REGULATIONS", "SECTION B: SPORTING",
    "../..", "…/…",
}
PAGE_MARKER_RE = re.compile(r"^B\d{1,3}$")


def download_if_missing() -> None:
    if PDF_PATH.exists() and PDF_PATH.stat().st_size > 100_000:
        print(f"PDF already present: {PDF_PATH} ({PDF_PATH.stat().st_size:,} bytes)")
        return
    PDF_PATH.parent.mkdir(parents=True, exist_ok=True)
    print("Downloading Section B Issue 07 ...")
    urllib.request.urlretrieve(PDF_URL, PDF_PATH)
    print(f"Saved {PDF_PATH} ({PDF_PATH.stat().st_size:,} bytes)")


def _clean_line(line: str):
    s = line.strip()
    if not s or s in BOILERPLATE_LINES or PAGE_MARKER_RE.match(s):
        return None
    return s


def load_pages() -> list[dict]:
    from pypdf import PdfReader
    reader = PdfReader(str(PDF_PATH))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        kept = [c for c in (_clean_line(ln) for ln in raw.split("\n")) if c]
        text = "\n".join(kept).strip()
        if text:
            pages.append({"page": i, "text": text})
    return pages


if __name__ == "__main__":
    download_if_missing()
    pages = load_pages()
    total = sum(len(p["text"]) for p in pages)
    print(f"\nExtracted {len(pages)} non-empty pages, {total:,} chars after cleaning.\n")
    for pn in (8, 40):
        pg = next(p for p in pages if p["page"] == pn)
        print(f"===== cleaned page {pn} (first 500 chars) =====")
        print(pg["text"][:500], "\n")