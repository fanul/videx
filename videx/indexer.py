"""Index pipeline: scenes -> whisper -> vision -> DB."""
import os
import cv2
import numpy as np

from .scenes import detect_scenes
from .transcribe import transcribe, text_for_range
from .vision import grab_frame, analyze_frame, zero_shot, _load, _preprocess
from .db import DB


def _embed_text(text: str) -> bytes | None:
    """CLIP text embedding as float32 bytes (for future Qdrant)."""
    if not text.strip():
        return None
    import torch
    _load()
    from .vision import _tokenizer, _clip
    with torch.no_grad():
        tok = _tokenizer([text[:300]])
        feat = _clip.encode_text(tok)
        feat /= feat.norm(dim=-1, keepdim=True)
    return feat[0].numpy().astype(np.float32).tobytes()


def index_video(path: str, db: DB, whisper_model: str | None = None) -> int:
    whisper_model = whisper_model or os.environ.get("WHISPER_MODEL", "base")
    vid = db.add_video(path)
    db.set_status(vid, "processing")
    try:
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
        cap.release()

        scenes = detect_scenes(path)
        segments = transcribe(path, whisper_model)

        for sc in scenes:
            mid = (sc.start + sc.end) / 2
            frame = grab_frame(path, mid)
            va = analyze_frame(frame)
            transcript = text_for_range(segments, sc.start, sc.end)
            embed_text = transcript or va.get("description") or " ".join(t for t, _ in va["tags"])
            db.add_scene(vid, {
                "idx": sc.index, "start": sc.start, "end": sc.end,
                "transcript": transcript,
                "tags": va["tags"], "emotion": va["emotion"],
                "emotion_conf": va["emotion_conf"], "score": va["score"],
                "description": va.get("description", ""),
                "embedding": _embed_text(embed_text),
            })
        db.set_status(vid, "done", duration=duration)
    except Exception as e:
        db.set_status(vid, "error", error=str(e))
    return vid
