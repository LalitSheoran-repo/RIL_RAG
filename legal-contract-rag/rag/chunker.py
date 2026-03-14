"""
Document loader and clause-level chunker for legal contracts.
if a single clause exceeds CHUNK_MAX_TOKENS, it's sub-split at
paragraph boundaries with overlap for continuity.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

from config import settings


@dataclass
class Chunk:
    """A single chunk of a legal document with its metadata."""

    text: str
    doc_name: str
    doc_file: str
    section_number: str
    section_title: str
    preamble: str
    chunk_id: str = field(default="")

    def __post_init__(self):
        if not self.chunk_id:
            self.chunk_id = f"{self.doc_file}_section_{self.section_number}"

    def to_metadata(self) -> dict:
        """Return all fields except text, for storage in ChromaDB."""
        return {
            "doc_name": self.doc_name,
            "doc_file": self.doc_file,
            "section_number": self.section_number,
            "section_title": self.section_title,
            "preamble": self.preamble,
            "chunk_id": self.chunk_id,
        }


def load_document(filepath: Path) -> str:
    """Read a .txt file and return its contents."""
    return filepath.read_text(encoding="utf-8")


def _get_display_name(filename_stem: str) -> str:
    """Map a filename stem to its human-readable name, falling back to the stem itself."""
    return settings.DOC_DISPLAY_NAMES.get(filename_stem, filename_stem)


def _extract_preamble(text: str, first_section_start: int) -> str:
    """Extract and strip text before the first numbered section header."""
    return text[:first_section_start].strip()


def _split_into_sections(text: str) -> list[tuple[str, str, str]]:
    """
    Split document text on numbered section headers (e.g. '1. Term and Termination').

    Returns list of (section_number, section_title, section_body) tuples.
    If no numbered sections are found, treats the entire text as one chunk.
    """
    pattern = re.compile(r"^(\d+)\.\s+(.+?)$", re.MULTILINE)
    matches = list(pattern.finditer(text))

    if not matches:
        return [("0", "Full Document", text.strip())]

    sections = []
    for i, match in enumerate(matches):
        section_number = match.group(1)
        section_title = match.group(2).strip()
        body_start = match.end()
        body_end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[body_start:body_end].strip()
        sections.append((section_number, section_title, body))

    return sections


def _estimate_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token for English text."""
    return len(text) // 4


def _sub_split_chunk(text: str, max_tokens: int, overlap: int = 1) -> list[str]:
    """
    Split long text at paragraph boundaries, carrying over `overlap` paragraphs
    to the next sub-chunk for continuity.
    """
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    if len(paragraphs) <= 1:
        return [text.strip()]

    sub_chunks = []
    current_paragraphs = []

    for para in paragraphs:
        current_paragraphs.append(para)
        combined = "\n\n".join(current_paragraphs)

        if _estimate_tokens(combined) > max_tokens and len(current_paragraphs) > 1:
            # Flush everything except the last paragraph
            sub_chunks.append("\n\n".join(current_paragraphs[:-1]))
            # Carry over last `overlap` paragraphs
            current_paragraphs = current_paragraphs[-overlap:]

    if current_paragraphs:
        sub_chunks.append("\n\n".join(current_paragraphs))

    return sub_chunks


def chunk_document(filepath: Path) -> list[Chunk]:
    """
    Load and chunk a single legal document.

    Splits on clause boundaries, sub-splits oversized clauses, and attaches
    the document preamble (parties, effective date) to every chunk.
    """
    text = load_document(filepath)
    doc_file = filepath.stem
    doc_name = _get_display_name(doc_file)

    pattern = re.compile(r"^(\d+)\.\s+(.+?)$", re.MULTILINE)
    first_match = pattern.search(text)

    preamble_text = ""
    if first_match:
        preamble_text = _extract_preamble(text, first_match.start())

    sections = _split_into_sections(text)
    chunks = []

    for section_number, section_title, body in sections:
        if _estimate_tokens(body) <= settings.CHUNK_MAX_TOKENS:
            chunks.append(Chunk(
                text=body,
                doc_name=doc_name,
                doc_file=doc_file,
                section_number=section_number,
                section_title=section_title,
                preamble=preamble_text,
            ))
        else:
            sub_texts = _sub_split_chunk(
                body,
                settings.CHUNK_MAX_TOKENS,
                settings.CHUNK_OVERLAP_SENTENCES,
            )
            for i, sub_text in enumerate(sub_texts):
                chunks.append(Chunk(
                    text=sub_text,
                    doc_name=doc_name,
                    doc_file=doc_file,
                    section_number=section_number,
                    section_title=section_title,
                    preamble=preamble_text,
                    chunk_id=f"{doc_file}_section_{section_number}_part_{i}",
                ))

    # Add preamble as its own chunk if it has meaningful content
    if len(preamble_text) > 50:
        preamble_chunk = Chunk(
            text=preamble_text,
            doc_name=doc_name,
            doc_file=doc_file,
            section_number="0",
            section_title="Preamble",
            preamble=preamble_text,
        )
        chunks.insert(0, preamble_chunk)

    return chunks


def chunk_all_documents(data_dir: Path = None) -> list[Chunk]:
    """
    Load and chunk all .txt contract files from the data directory.

    Files are sorted for deterministic processing order.
    """
    data_dir = data_dir or settings.DATA_DIR
    txt_files = sorted(data_dir.glob("*.txt"))

    if not txt_files:
        raise FileNotFoundError(f"No .txt files found in {data_dir}")

    all_chunks = []
    for filepath in txt_files:
        all_chunks.extend(chunk_document(filepath))

    return all_chunks
