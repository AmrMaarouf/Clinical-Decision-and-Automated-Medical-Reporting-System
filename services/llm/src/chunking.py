"""Split long Transcripts into overlapping chunks and merge partial Extractions."""
from typing import Optional

from mica_schemas import Dropped, Extraction, ExtractionMeta, Transcript

from .grounding import LIST_FIELDS
from .normalize import ar_normalize

DEFAULT_MAX_SEGMENTS = 40
DEFAULT_MAX_CHARS = 6000
DEFAULT_OVERLAP = 4


def _seg_chars(seg) -> int:
    return len(f"[{seg.id}] ({seg.role}): {seg.text}\n")


def chunk_transcript(
    tr: Transcript,
    max_segments: int = DEFAULT_MAX_SEGMENTS,
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Transcript]:
    """Split a Transcript into overlapping windows while preserving segment IDs."""
    segs = tr.segments
    if not segs:
        return [tr]

    chunks: list[Transcript] = []
    start = 0
    n = len(segs)

    while start < n:
        end = start
        chars = 0
        while end < n and (end - start) < max_segments:
            cost = _seg_chars(segs[end])
            if end > start and (chars + cost) > max_chars:
                break
            chars += cost
            end += 1

        chunks.append(tr.model_copy(update={"segments": segs[start:end]}))
        if end >= n:
            break
        start = max(start + 1, end - overlap)

    return chunks


def _item_key(field: str, item) -> tuple:
    label = item.name if hasattr(item, "name") else item.value
    return (field, ar_normalize(label), item.segment_id)


def merge_extractions(
    partials: list[Extraction],
    case_id: str,
    meta: Optional[ExtractionMeta] = None,
) -> Extraction:
    """Merge grounded partial Extractions, deduplicating overlap items."""
    chief = next((p.chief_complaint for p in partials if p.chief_complaint is not None), None)

    merged_lists: dict[str, list] = {f: [] for f in LIST_FIELDS}
    seen_items: set[tuple] = set()
    for part in partials:
        for field in LIST_FIELDS:
            for item in getattr(part, field):
                key = _item_key(field, item)
                if key not in seen_items:
                    seen_items.add(key)
                    merged_lists[field].append(item)

    merged_dropped: list[Dropped] = []
    seen_drops: set[tuple] = set()
    for part in partials:
        for d in part.dropped:
            key = (d.field, ar_normalize(d.quote or ""), d.reason)
            if key not in seen_drops:
                seen_drops.add(key)
                merged_dropped.append(d)

    not_mentioned: list[str] = []
    if chief is None:
        not_mentioned.append("chief_complaint")
    for field in LIST_FIELDS:
        if not merged_lists[field]:
            not_mentioned.append(field)

    return Extraction(
        case_id=case_id,
        chief_complaint=chief,
        **merged_lists,
        not_mentioned=not_mentioned,
        dropped=merged_dropped,
        meta=meta,
    )