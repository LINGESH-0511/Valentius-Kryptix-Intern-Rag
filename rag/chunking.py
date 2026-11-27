import re
from bisect import bisect_right
from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    text: str
    source: str
    page: int
    number: int
    tokens: int


def split_text(text, tokenizer, source, page=0, size=350, overlap=60):
    if not 0 <= overlap < size or size < 1:
        raise ValueError('Require 0 <= overlap < chunk size.')
    text = text.strip()
    if not text:
        return []
    offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                        truncation=False, verbose=False)['offset_mapping']
    offsets = [(a, b) for a, b in offsets if b > a]
    if not offsets:
        return []
    ends = [b for _, b in offsets]
    # Prefer paragraph or sentence boundaries close to the token limit.
    boundaries = sorted({bisect_right(ends, m.end()) for m in
                         re.finditer(r'\n\s*\n|(?<=[.!?])\s+', text)})
    output = []
    start = 0
    while start < len(offsets):
        limit = min(start + size, len(offsets))
        end = limit
        if limit < len(offsets):
            pos = bisect_right(boundaries, limit) - 1
            if pos >= 0 and boundaries[pos] >= start + max(overlap + 1, int(size * .8)):
                end = boundaries[pos]
        piece = text[offsets[start][0]:offsets[end - 1][1]].strip()
        output.append(Chunk(piece, source, page, len(output) + 1, end - start))
        if end == len(offsets):
            break
        start = end - overlap
    return output
