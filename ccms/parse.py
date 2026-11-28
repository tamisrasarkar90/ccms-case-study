"""Turn a High Court petition PDF into structured fields.

Petitions in the pack follow the Madras High Court filing format:
  page 1  index with a SHORT cause title ("The State of Tamil Nadu ... Respondents",
          "Union of India and 2 others")
  page 2  the FULL cause title: every respondent numbered, with designation and office,
          followed by the prayer.
The short title on page 1 often hides the department, so we always prefer the full one.
"""
import io
import re
from dataclasses import dataclass, field
from typing import List, Optional

from pypdf import PdfReader

MAX_PAGES_READ = 15  # cause title + prayer are always in the first few pages

VS = r"-\s*V\s*[sS]\.?\s*-|\bVersus\b|\bVs\.?\b"
RESP_END = r"\.{2,}\s*Respondents?|…\s*Respondents?|\bRespondents?\s*$"


@dataclass
class Petition:
    text: str = ""
    pages: int = 0
    court: Optional[str] = None
    case_type: Optional[str] = None
    respondents: List[str] = field(default_factory=list)
    short_title: Optional[str] = None
    prayer: Optional[str] = None
    problems: List[str] = field(default_factory=list)


def pdf_to_text(data: bytes) -> (str, int):
    reader = PdfReader(io.BytesIO(data))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception:
            raise ValueError("PDF is password protected")
    pages = len(reader.pages)
    parts = []
    for p in reader.pages[:MAX_PAGES_READ]:
        try:
            parts.append(p.extract_text() or "")
        except Exception:
            parts.append("")
    return "\n".join(parts), pages


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip(" .;,")


def split_respondents(block: str) -> List[str]:
    """'1. The Collector, X. 2. The Tahsildar, Y.' -> ['The Collector, X', 'The Tahsildar, Y']"""
    block = " " + re.sub(r"\s+", " ", block) + " "
    # respondent numbers: '1. ', '2. ' at a word boundary followed by a capital letter
    parts = re.split(r"(?<![\w.,])(?:\d{1,2})\s*[.)]\s+(?=[A-Z])", block)
    items = [_clean(p) for p in parts if _clean(p)]
    return items


def parse_text(text: str, pages: int = 0) -> Petition:
    pet = Petition(text=text, pages=pages)
    if len(text.strip()) < 200:
        pet.problems.append("no_text_layer")
        return pet

    head = text[:3000]
    if re.search(r"MADURAI BENCH", head, re.I):
        pet.court = "Madurai Bench"
    elif re.search(r"HIGH COURT", head, re.I):
        pet.court = "Madras"
    m = re.search(r"\n\s*([A-Z][A-Za-z.]{1,12}(?:\s?\(MD\))?)\s*No\.", head)
    if m:
        pet.case_type = m.group(1)

    blocks = re.findall(r"(?:%s)(.*?)(?:%s)" % (VS, RESP_END), text, re.S | re.M)
    blocks = [b for b in blocks if b.strip()]
    if blocks:
        pet.short_title = _clean(blocks[0])
        # the full cause title is the longest block among the first few
        full = max(blocks[:3], key=len)
        pet.respondents = split_respondents(full)
    if not pet.respondents:
        pet.problems.append("respondents_not_found")

    flat = re.sub(r"\s+", " ", text[:12000])
    m = re.search(r"prays? that (.*?)(?:,? and pass such|thus render justice)", flat)
    if m:
        whole = m.group(1)
        # the relief itself sits after 'namely' (appeals), 'directed to' (contempt) or 'direction to' (writs)
        subj = re.search(r"(?:namely|directed to|direction to)\s+(.*)$", whole)
        p = subj.group(1) if subj else re.sub(r"^.*?pleased to\s+", "", whole)
        pet.prayer = _clean(p)[:400]
    else:
        pet.problems.append("prayer_not_found")
    return pet


def parse_pdf(data: bytes) -> Petition:
    text, pages = pdf_to_text(data)
    return parse_text(text, pages)
