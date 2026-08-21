"""Vision provider: OpenAI-compatible chat API (gpt-4o, gemini, qwen-vl, dll).

Env:
  VISION_PROVIDER   = "openai" | "local"   (default: openai kalau VISION_API_KEY ada, else local)
  VISION_API_KEY    = API key
  VISION_BASE_URL   = default https://api.openai.com/v1  (Gemini: https://generativelanguage.googleapis.com/v1beta/openai/)
  VISION_MODEL      = default gpt-4o-mini
"""
import base64
import io
import json
import os
import urllib.request
from PIL import Image

_SYSTEM = """You are a video scene tagger. Reply ONLY with compact JSON:
{"tags":[[tag,0-1],...top3], "emotion": one of happy|sad|angry|calm|exciting|tense|neutral,
 "emotion_conf": 0-1, "score": 0-10 aesthetic quality, "description": short phrase}"""


def _to_b64(img: Image.Image, max_side: int = 512) -> str:
    img = img.copy()
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode()


def analyze_with_api(img: Image.Image) -> dict:
    key = os.environ["VISION_API_KEY"]
    base = os.environ.get("VISION_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    model = os.environ.get("VISION_MODEL", "gpt-4o-mini")
    body = {
        "model": model,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": _SYSTEM},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_to_b64(img)}"}},
            ],
        }],
        "temperature": 0,
        "response_format": {"type": "json_object"},
    }
    req = urllib.request.Request(
        f"{base}/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        payload = json.loads(r.read())
    text = payload["choices"][0]["message"]["content"]
    data = json.loads(text)
    return {
        "tags": [(str(t[0]), float(t[1])) for t in data.get("tags", [])][:3],
        "emotion": str(data.get("emotion", "neutral")).lower(),
        "emotion_conf": float(data.get("emotion_conf", 0.5)),
        "score": float(data.get("score", 5.0)),
        "description": str(data.get("description", "")),
    }


def use_api() -> bool:
    p = os.environ.get("VISION_PROVIDER", "").lower()
    if p:
        return p == "openai"
    return bool(os.environ.get("VISION_API_KEY"))
