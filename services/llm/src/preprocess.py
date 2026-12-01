"""Lightweight, deterministic ASR transcript preprocessing.

Cleans speech-recognition artifacts (invisible Unicode marks, non-speech tags,
Whisper word-repetition loops, stray speaker prefixes, and empty segments)
while preserving segment IDs so grounding stays aligned with the transcript.
"""
import re
from typing import Mapping, Optional

from mica_schemas import Transcript

# Invisible / bidirectional control characters that break substring grounding.
_INVISIBLE_RE = re.compile(r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff]")

# Non-speech stage markers emitted by Whisper/ASR models.
_NOISE_TAG_RE = re.compile(
    r"[\[\(]\s*(?:"
    r"موسيقى|تصفيق|ضحك|صمت|تشويش|غير\s+واضح|صوت\s+خلفية|"
    r"music|applause|laughter|silence|noise|inaudible|crosstalk|background\s+noise"
    r")\s*[\]\)]",
    flags=re.IGNORECASE,
)

# Stray speaker prefixes occasionally hallucinated inside segment text.
_SPEAKER_PREFIX_RE = re.compile(
    r"^(?:المريضة|المريض|الدكتورة|الدكتور|الطبيبة|الطبيب|doctor|patient)\s*[:：]\s*",
    flags=re.IGNORECASE,
)

# Three or more consecutive identical non-space tokens (Whisper repetition loop).
_REPEAT_LOOP_RE = re.compile(
    r"(?<!\S)([^\s.,،؛؟!?]+)(?:\s+\1){2,}(?=[.,،؛؟!?]?(?:\s|$))"
)

# Punctuation-only segments carry no clinical information.
_PUNCT_ONLY_RE = re.compile(r"^[\W_]+$")


def clean_segment_text(
    text: str,
    typo_map: Optional[Mapping[str, str]] = None,
) -> str:
    """Clean ASR noise from one segment without altering clinical wording."""
    if not text:
        return ""
    cleaned = _INVISIBLE_RE.sub("", text)
    cleaned = _NOISE_TAG_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    cleaned = _SPEAKER_PREFIX_RE.sub("", cleaned).strip()
    cleaned = _REPEAT_LOOP_RE.sub(r"\1", cleaned)
    if typo_map:
        for wrong, right in typo_map.items():
            pattern = re.compile(rf"(?<!\S){re.escape(wrong)}(?!\S)")
            cleaned = pattern.sub(right, cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def preprocess_transcript(
    tr: Transcript,
    typo_map: Optional[Mapping[str, str]] = None,
) -> Transcript:
    """Return a cleaned copy of Transcript with original segment IDs preserved."""
    cleaned_segments = []
    for seg in tr.segments:
        text = clean_segment_text(seg.text, typo_map=typo_map)
        if not text or _PUNCT_ONLY_RE.fullmatch(text):
            continue
        cleaned_segments.append(seg.model_copy(update={"text": text}))
    return tr.model_copy(update={"segments": cleaned_segments})