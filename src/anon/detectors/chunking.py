"""Sentence-aligned chunking of long documents, shared by GLiNER and the LLM detector.

Tokens are counted with GLiNER's word splitter (a word, or a single punctuation mark),
which is also a reasonable, model-independent length measure for LLM prompts.
"""

from __future__ import annotations

import re

SENTENCE_END = re.compile(r"(?<=[.!?;:])\s+|\n+")
# Same pattern as gliner.data_processing.tokenizer.WhitespaceTokenSplitter.
TOKEN = re.compile(r"\w+(?:[-_]\w+)*|\S")


def token_chunks(text: str, max_tokens: int) -> list[tuple[int, int]]:
    """Split text into (start, end) character ranges of at most max_tokens tokens,
    cutting at sentence boundaries where possible."""
    sentences, pos = [], 0
    for m in SENTENCE_END.finditer(text):
        sentences.append((pos, m.start()))
        pos = m.end()
    sentences.append((pos, len(text)))

    pieces = []  # (start, end, n_tokens); long sentences are cut by tokens
    for start, end in sentences:
        tokens = [(start + t.start(), start + t.end()) for t in TOKEN.finditer(text[start:end])]
        for i in range(0, len(tokens), max_tokens):
            group = tokens[i : i + max_tokens]
            pieces.append((group[0][0], group[-1][1], len(group)))

    chunks: list[tuple[int, int]] = []
    cur_start, cur_end, cur_tokens = None, None, 0
    for start, end, n in pieces:
        if cur_start is not None and cur_tokens + n > max_tokens:
            chunks.append((cur_start, cur_end))
            cur_start, cur_tokens = None, 0
        if cur_start is None:
            cur_start = start
        cur_end, cur_tokens = end, cur_tokens + n
    if cur_start is not None:
        chunks.append((cur_start, cur_end))
    return chunks
