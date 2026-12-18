"""PDF text extraction and lightweight resume structure parser."""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from pypdf import PdfReader


SECTION_PATTERNS: dict[str, tuple[str, ...]] = {
    "Summary": ("summary", "objective", "profile", "about me"),
    "Education": ("education", "academic", "b.tech", "bachelor", "university", "college"),
    "Skills": ("skills", "technical skills", "technologies", "tech stack", "competencies"),
    "Experience": ("experience", "work experience", "internship", "employment"),
    "Projects": ("projects", "academic projects", "personal projects", "key projects"),
    "Certifications": ("certifications", "certificates", "awards", "achievements"),
}


@dataclass
class ParsedResume:
    """Structured output returned after extracting text from a resume PDF."""

    raw_text: str
    clean_text: str
    page_count: int
    word_count: int
    email: str | None
    phone: str | None
    links: list[str]
    detected_sections: list[str]


def extract_resume_from_pdf(source: str | Path | bytes | BinaryIO) -> ParsedResume:
    """Extract and normalize text and basic metadata from a PDF resume.

    Args:
        source: File path, raw PDF bytes, or binary file-like object.

    Returns:
        ParsedResume containing normalized text, counts, and detected sections.

    Raises:
        ValueError: If the file cannot be read, is encrypted, or has no text.
    """
    stream: BinaryIO
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise ValueError(f"Resume PDF not found: {path}")
        stream = io.BytesIO(path.read_bytes())
    elif isinstance(source, bytes):
        stream = io.BytesIO(source)
    else:
        source.seek(0)
        stream = source

    try:
        reader = PdfReader(stream)
    except Exception as exc:
        raise ValueError(f"Unable to open PDF file: {exc}") from exc

    if reader.is_encrypted:
        raise ValueError("The uploaded PDF is password-protected. Please upload an unlocked PDF.")

    pages_text: list[str] = []
    for page in reader.pages:
        text = page.extract_text() or ""
        if text.strip():
            pages_text.append(text)

    raw_text = "\n".join(pages_text).strip()
    if not raw_text:
        raise ValueError(
            "No selectable text was found in this PDF. "
            "Please upload a text-based PDF rather than a scanned image."
        )

    clean_text = re.sub(r"[ \t]+", " ", raw_text)
    clean_text = re.sub(r"\n{3,}", "\n\n", clean_text).strip()
    words = re.findall(r"\b\w+\b", clean_text)

    email_match = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", clean_text)
    phone_match = re.search(
        r"(?:\+?\d{1,3}[\s.-]?)?(?:\(?\d{3,5}\)?[\s.-]?)?\d{3,5}[\s.-]?\d{4}",
        clean_text,
    )
    links = sorted(
        set(
            re.findall(
                r"(?:https?://)?(?:www\.)?(?:github\.com|linkedin\.com)/[A-Za-z0-9_./-]+",
                clean_text,
                flags=re.IGNORECASE,
            )
        )
    )

    lower_text = clean_text.lower()
    detected_sections = [
        section
        for section, keywords in SECTION_PATTERNS.items()
        if any(re.search(rf"\b{re.escape(kw)}\b", lower_text) for kw in keywords)
    ]

    return ParsedResume(
        raw_text=raw_text,
        clean_text=clean_text,
        page_count=len(reader.pages),
        word_count=len(words),
        email=email_match.group(0) if email_match else None,
        phone=phone_match.group(0).strip() if phone_match else None,
        links=links,
        detected_sections=detected_sections,
    )
