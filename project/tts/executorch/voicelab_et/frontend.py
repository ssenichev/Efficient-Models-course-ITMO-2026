"""Unpadded phoneme chunks and explicit, bounded host-side alignment."""
import numpy as np


def chunk_phonemes(phonemes, max_tokens):
    """Split without dropping text. Bound includes the two Kokoro boundary IDs."""
    if max_tokens < 4:
        raise ValueError("max_tokens must be >= 4")
    remaining = phonemes.strip()
    result = []
    limit = max_tokens - 2
    while remaining:
        end = min(len(remaining), limit)
        if end < len(remaining):
            boundary = remaining.rfind(" ", 0, end + 1)
            if boundary > 0:
                end = boundary
        result.append(remaining[:end])
        remaining = remaining[end:].lstrip()
    return result


def token_ids(phonemes, vocab):
    ids = [vocab[c] for c in phonemes if c in vocab]
    if not ids:
        raise ValueError("No supported phonemes in input")
    return np.asarray([[0, *ids, 0]], dtype=np.int64)


def alignment(duration, max_frames):
    duration = np.asarray(duration, dtype=np.int64).reshape(-1)
    if len(duration) < 3 or np.any(duration < 1):
        raise ValueError("Invalid predicted durations")
    frames = sum(int(x) for x in duration)
    if frames < 2 or frames > max_frames:
        raise ValueError(f"Predicted {frames} frames exceeds limit {max_frames}; use shorter text")
    ends = np.cumsum(duration)
    starts = ends - duration
    frame = np.arange(frames)
    return ((frame[None, :] >= starts[:, None]) & (frame[None, :] < ends[:, None])).astype(np.float32)[None]


class EnglishFrontend:
    def __init__(self):
        from misaki import en, espeak
        self.g2p = en.G2P(trf=False, british=False, fallback=espeak.EspeakFallback(british=False))

    def __call__(self, text):
        if not text.strip():
            raise ValueError("Empty text")
        if any("\u0400" <= c <= "\u04ff" for c in text):
            raise ValueError("This configuration supports English text")
        phonemes, _ = self.g2p(text)
        if not phonemes.strip():
            raise ValueError("G2P returned no phonemes")
        return phonemes
