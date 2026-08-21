"""Whisper transcription, segment-aligned to scenes."""
import whisper

_model = None

def get_model(name: str = "base"):
    global _model
    if _model is None:
        _model = whisper.load_model(name)
    return _model


def transcribe(video_path: str, model_name: str = "base") -> list[dict]:
    """Returns whisper segments: [{start, end, text}]."""
    model = get_model(model_name)
    result = model.transcribe(video_path)
    return [{"start": s["start"], "end": s["end"], "text": s["text"].strip()} for s in result["segments"]]


def text_for_range(segments: list[dict], start: float, end: float) -> str:
    return " ".join(s["text"] for s in segments if s["end"] > start and s["start"] < end).strip()
