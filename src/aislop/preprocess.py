"""Markdown-aware text preprocessing, prose extraction, and language detection."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from aislop.models import Language

# Fenced code blocks (``` or ~~~)
_FENCED_CODE_RE = re.compile(r"^(?:```|~~~).*?^(?:```|~~~)[^\n]*$", re.MULTILINE | re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`[^`\n]+`")

# Structural Markdown patterns (evaluated ONLY outside fenced code blocks)
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+(.+?)\s*$", re.MULTILINE)
_BULLET_LINE_RE = re.compile(r"^\s*(?:[-*+]|[・●◆▪▸▶✅🔹※★☆])\s+(.+)$", re.MULTILINE)
_NUMBERED_LINE_RE = re.compile(r"^\s*\d+[.)．]\s+(.+)$", re.MULTILINE)
_TABLE_LINE_RE = re.compile(r"^\s*\|.+\|\s*$", re.MULTILINE)
_BLOCKQUOTE_LINE_RE = re.compile(r"^\s*>\s*(.+)$", re.MULTILINE)
_HR_LINE_RE = re.compile(r"^\s*(?:---+|\*\*\*+|___+)\s*$", re.MULTILINE)

# Bold spans and "- **Label**: explanation" LLM formatting tell
_BOLD_SPAN_RE = re.compile(r"\*\*([^*\n]+)\*\*")
_BOLD_COLON_ITEM_RE = re.compile(
    r"^\s*(?:[-*+]|[・●◆]|\d+[.)．])\s*\*\*[^*\n]{1,40}\*\*\s*[:：\-—]",
    re.MULTILINE,
)

# Em-dash and Emoji (explicitly excluding U+FE00-U+FE0F variation selectors!)
_EM_DASH_RE = re.compile(r"[—–―]")
_EMOJI_RE = re.compile(
    "[\U0001F300-\U0001F9FF\U00002702-\U000027B0\U0001FA00-\U0001FAFF"
    "\U00002600-\U000026FF\U0001F000-\U0001F02F]"
)

# Japanese / Latin character scripts
_JA_KANA_RE = re.compile(r"[\u3040-\u309F\u30A0-\u30FF]")
_CJK_RE = re.compile(r"[\u4E00-\u9FFF]")
_EN_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")

# English abbreviations to protect during sentence splitting
_EN_ABBREV_RE = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|vs|etc|Fig|Eq|No|Vol|pp|al|e\.g|i\.e)\.",
    re.IGNORECASE,
)


@dataclass
class ParsedDocument:
    """Structured decomposition of an input text separating layout from pure prose."""

    raw_text: str
    stripped_code_text: str
    language: Language
    line_offsets: list[int]
    headings: list[str] = field(default_factory=list)
    bullet_items: list[str] = field(default_factory=list)
    numbered_items: list[str] = field(default_factory=list)
    bold_spans: list[str] = field(default_factory=list)
    bold_colon_items: int = 0
    em_dash_count: int = 0
    emoji_count: int = 0
    prose_paragraphs: list[str] = field(default_factory=list)
    prose_sentences: list[str] = field(default_factory=list)
    prose_paragraph_sent_counts: list[int] = field(default_factory=list)
    char_count: int = 0
    prose_char_count: int = 0
    word_count: int = 0

    def line_number_at(self, char_index: int) -> int:
        """1-based line number for a character offset in stripped_code_text / raw_text."""
        lo, hi = 0, len(self.line_offsets) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if self.line_offsets[mid] <= char_index:
                lo = mid + 1
            else:
                hi = mid - 1
        return max(1, hi + 1)


def detect_language(text: str) -> Language:
    """Detect whether text is primarily Japanese ('ja') or English ('en')."""
    cleaned = _FENCED_CODE_RE.sub(" ", text)
    kana_count = len(_JA_KANA_RE.findall(cleaned))
    cjk_count = len(_CJK_RE.findall(cleaned))
    latin_words = len(_EN_WORD_RE.findall(cleaned))
    if kana_count >= 5 or (kana_count + cjk_count) > latin_words * 0.5:
        return "ja"
    return "en"


def _mask_fenced_code(text: str) -> str:
    """Replace fenced code blocks with newline-preserving spaces so line numbers stay exact."""

    def _repl(match: re.Match[str]) -> str:
        block = match.group(0)
        return "".join("\n" if ch == "\n" else " " for ch in block)

    return _FENCED_CODE_RE.sub(_repl, text)


def _strip_markdown_inline(text: str) -> str:
    """Strip inline Markdown markers (links, bold, inline code) to get clean prose."""
    text = _INLINE_CODE_RE.sub(lambda m: m.group(0)[1:-1], text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\*\*([^*\n]+)\*\*", r"\1", text)
    text = re.sub(r"(?<!\*)\*([^*\n]+)\*(?!\*)", r"\1", text)
    return text.strip()


def split_sentences(paragraph: str, language: Language) -> list[str]:
    """Split a pure prose paragraph into sentences without splitting on code/headings."""
    cleaned = _strip_markdown_inline(paragraph)
    if not cleaned:
        return []

    if language == "ja":
        # Replace newlines inside a single paragraph with nothing for JA prose
        compact = re.sub(r"\s*\n\s*", "", cleaned)
        # Split after 。！？!? while keeping closing quotes/brackets attached
        parts = re.split(r"(?<=[。！？!?])(?![」』）)】\]])", compact)
        expanded: list[str] = []
        for part in parts:
            # Also split after 。」 or ！」
            sub = re.split(r"(?<=[。！？!?][」』）)】\]])", part)
            expanded.extend(sub)
        return [s.strip() for s in expanded if len(s.strip()) >= 2]

    # English sentence splitting
    compact = re.sub(r"\s+", " ", cleaned)
    protected = _EN_ABBREV_RE.sub(lambda m: m.group(0).replace(".", "<DOT>"), compact)
    raw_sents = re.split(r"(?<=[.!?])\s+(?=[A-Z\"'(\[])", protected)
    return [
        s.replace("<DOT>", ".").strip()
        for s in raw_sents
        if len(s.replace("<DOT>", ".").strip()) >= 3
    ]


def parse_document(text: str, language: Language | None = None) -> ParsedDocument:
    """Parse raw text/Markdown into structural metrics and pure prose sentences."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lang = language or detect_language(normalized)
    masked = _mask_fenced_code(normalized)

    line_offsets = [0]
    for idx, ch in enumerate(masked):
        if ch == "\n":
            line_offsets.append(idx + 1)

    headings = [m.group(1).strip() for m in _HEADING_RE.finditer(masked)]
    bullet_items = [m.group(1).strip() for m in _BULLET_LINE_RE.finditer(masked)]
    numbered_items = [m.group(1).strip() for m in _NUMBERED_LINE_RE.finditer(masked)]
    bold_spans = [m.group(1).strip() for m in _BOLD_SPAN_RE.finditer(masked)]
    bold_colon_items = len(_BOLD_COLON_ITEM_RE.findall(masked))
    em_dash_count = len(_EM_DASH_RE.findall(masked))
    emoji_count = len(_EMOJI_RE.findall(masked))

    # Extract prose-only blocks (excluding headings, lists, tables, blockquotes, horizontal rules)
    prose_lines: list[str] = []
    for line in masked.split("\n"):
        stripped = line.strip()
        if not stripped:
            prose_lines.append("")
            continue
        if (
            _HEADING_RE.match(line)
            or _BULLET_LINE_RE.match(line)
            or _NUMBERED_LINE_RE.match(line)
            or _TABLE_LINE_RE.match(line)
            or _BLOCKQUOTE_LINE_RE.match(line)
            or _HR_LINE_RE.match(line)
        ):
            prose_lines.append("")
            continue
        prose_lines.append(line)

    prose_joined = "\n".join(prose_lines)
    raw_paragraphs = [p.strip() for p in re.split(r"\n\s*\n", prose_joined) if p.strip()]

    prose_paragraphs: list[str] = []
    prose_sentences: list[str] = []
    prose_paragraph_sent_counts: list[int] = []

    for para in raw_paragraphs:
        sents = split_sentences(para, lang)
        if sents:
            prose_paragraphs.append(_strip_markdown_inline(para))
            prose_sentences.extend(sents)
            prose_paragraph_sent_counts.append(len(sents))

    # Fallback: if the entire document is bullet points with zero prose paragraphs,
    # also collect sentences from list items for sentence-level rhythm inspection
    if not prose_sentences and (bullet_items or numbered_items):
        for item in bullet_items + numbered_items:
            sents = split_sentences(item, lang)
            prose_sentences.extend(sents)

    non_ws_chars = len(re.sub(r"\s+", "", masked))
    prose_chars = sum(len(re.sub(r"\s+", "", s)) for s in prose_sentences)
    en_words = len(_EN_WORD_RE.findall(masked))

    return ParsedDocument(
        raw_text=normalized,
        stripped_code_text=masked,
        language=lang,
        line_offsets=line_offsets,
        headings=headings,
        bullet_items=bullet_items,
        numbered_items=numbered_items,
        bold_spans=bold_spans,
        bold_colon_items=bold_colon_items,
        em_dash_count=em_dash_count,
        emoji_count=emoji_count,
        prose_paragraphs=prose_paragraphs,
        prose_sentences=prose_sentences,
        prose_paragraph_sent_counts=prose_paragraph_sent_counts,
        char_count=non_ws_chars,
        prose_char_count=prose_chars,
        word_count=en_words,
    )
