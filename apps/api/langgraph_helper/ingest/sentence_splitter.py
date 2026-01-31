"""Split documents into sentences using NLTK.

Handles edge cases for llms.txt and llms-full.txt document formats:
- Preserves fenced code blocks as single atomic units
- Filters empty and very short sentences
- Handles markdown headings, bullet points, and multi-paragraph text

Uses NLTK punkt tokenizer (downloaded in Dockerfile).
"""

import logging
import re

from nltk.tokenize import sent_tokenize

logger = logging.getLogger(__name__)

# Regex for fenced code blocks (``` or ~~~, with optional language tag)
_CODE_BLOCK_RE = re.compile(
    r"(```\w*\n.*?\n```|~~~\w*\n.*?\n~~~)",
    re.DOTALL,
)

_CODE_PLACEHOLDER = "__CODE_BLOCK_{index}__"

MIN_SENTENCE_LENGTH = 10

# Lines that look like markdown structural elements (headings, bullets)
_MARKDOWN_LINE_RE = re.compile(
    r"^(?:#{1,6}\s|[-*]\s|\d+\.\s|>\s|!!!\s)",
)


def _ensure_nltk_data() -> None:
    """Ensure NLTK punkt tokenizer data is available.

    In Docker the Dockerfile pre-downloads the data.  For local dev
    this will attempt an automatic download if the data is missing.
    """
    try:
        from nltk.data import find

        find("tokenizers/punkt_tab")
    except LookupError:
        import nltk

        logger.warning("NLTK punkt data not found, downloading...")
        nltk.download("punkt_tab", quiet=True)
        nltk.download("punkt", quiet=True)


def extract_code_blocks(text: str) -> tuple[str, list[str]]:
    """Extract fenced code blocks and replace with placeholders.

    Finds all ``` ... ``` (and ~~~ ... ~~~) blocks and replaces them
    with unique placeholders so NLTK does not split on periods inside
    code.

    Args:
        text: Input text potentially containing fenced code blocks.

    Returns:
        Tuple of (text_with_placeholders, list_of_code_blocks).
        Placeholders are formatted as ``__CODE_BLOCK_{index}__``.
    """
    blocks: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        idx = len(blocks)
        blocks.append(match.group(0))
        return _CODE_PLACEHOLDER.format(index=idx)

    cleaned = _CODE_BLOCK_RE.sub(_replace, text)
    return cleaned, blocks


def _restore_code_blocks(sentences: list[str], blocks: list[str]) -> list[str]:
    """Replace placeholder tokens with original code block content.

    Args:
        sentences: List of sentences that may contain placeholders.
        blocks: The original code block strings.

    Returns:
        Sentences with placeholders restored to code block content.
    """
    if not blocks:
        return sentences

    restored: list[str] = []
    for sentence in sentences:
        for idx, block in enumerate(blocks):
            placeholder = _CODE_PLACEHOLDER.format(index=idx)
            if placeholder in sentence:
                sentence = sentence.replace(placeholder, block)
        restored.append(sentence)
    return restored


def _is_markdown_line(line: str) -> bool:
    """Check if a line is a markdown structural element.

    Matches headings (``# ...``), bullet points (``- ...``, ``* ...``),
    numbered lists (``1. ...``), blockquotes (``> ...``), and
    admonition markers (``!!! ...``).
    """
    return bool(_MARKDOWN_LINE_RE.match(line.lstrip()))


def _split_markdown_blocks(text: str) -> list[str]:
    """Pre-split text on markdown structural boundaries.

    NLTK ``sent_tokenize`` doesn't understand markdown structure —
    headings and bullet points without periods get merged into one
    blob.  This function splits the text into blocks first:

    * Each markdown structural line (heading, bullet, etc.) becomes
      its own block.
    * Consecutive prose lines are joined and kept as one block for
      NLTK to process.

    Args:
        text: Text with code-block placeholders already applied.

    Returns:
        List of text blocks, each either a single structural line
        or a prose paragraph.
    """
    blocks: list[str] = []
    prose_lines: list[str] = []

    def _flush_prose() -> None:
        if prose_lines:
            joined = " ".join(prose_lines)
            if joined.strip():
                blocks.append(joined)
            prose_lines.clear()

    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            # Blank line ends any prose accumulation
            _flush_prose()
            continue
        if _is_markdown_line(stripped):
            _flush_prose()
            blocks.append(stripped)
        else:
            prose_lines.append(stripped)

    _flush_prose()
    return blocks


def split_into_sentences(text: str, min_length: int = MIN_SENTENCE_LENGTH) -> list[str]:
    """Split text into sentences using NLTK sent_tokenize.

    Handles markdown-like document formats by:

    1. Extracting and preserving fenced code blocks as atomic units
    2. Pre-splitting on markdown structural boundaries (headings, bullets)
    3. Applying NLTK ``sent_tokenize`` to prose paragraphs
    4. Reinserting code blocks at their original positions
    5. Filtering empty or very short sentences

    Args:
        text: The input text to split (plain text or markdown).
        min_length: Minimum character length for a sentence to be kept.
            Defaults to 10.  Set to 0 to keep all non-empty sentences.

    Returns:
        Ordered list of sentences extracted from the text.
        Code blocks are preserved as single entries.
    """
    if not text or not text.strip():
        return []

    _ensure_nltk_data()

    # 1. Protect code blocks from sentence splitting
    cleaned_text, code_blocks = extract_code_blocks(text)

    # 2. Pre-split on markdown structure, then use NLTK for prose
    blocks = _split_markdown_blocks(cleaned_text)
    raw_sentences: list[str] = []
    for block in blocks:
        if _is_markdown_line(block):
            raw_sentences.append(block)
        else:
            raw_sentences.extend(sent_tokenize(block))

    # 3. Restore code blocks
    sentences = _restore_code_blocks(raw_sentences, code_blocks)

    # 4. Strip whitespace and filter
    result: list[str] = []
    for s in sentences:
        stripped = s.strip()
        if not stripped:
            continue
        if len(stripped) < min_length:
            continue
        result.append(stripped)

    logger.debug("Split text into %d sentences (min_length=%d)", len(result), min_length)
    return result
