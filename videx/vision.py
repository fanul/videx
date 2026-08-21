"""Visual tagging with CLIP zero-shot + emotion/aesthetic heuristics."""
import cv2
import numpy as np
from PIL import Image

_clip = None
_preprocess = None
_tokenizer = None

# ponytail: fixed tag vocabulary; expand when real footage shows gaps
TAGS = [
    "a person talking", "a crowd of people", "landscape scenery", "city street",
    "indoor room", "food on a table", "a vehicle", "an animal", "sports action",
    "text on screen", "product close-up", "nature close-up", "night scene",
    "beach or ocean", "mountain", "building exterior", "hands working",
    "computer screen", "concert or stage", "rain or snow",
]
EMOTIONS = ["happy", "sad", "angry", "calm", "exciting", "tense", "neutral"]


def _load():
    global _clip, _preprocess, _tokenizer
    if _clip is None:
        import open_clip, torch
        # ponytail: CPU + small model; swap to ViT-L/14 on GPU box
        _clip, _, _preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
        _clip.eval()
        _tokenizer = open_clip.get_tokenizer("ViT-B-32")


def grab_frame(video_path: str, t: float) -> Image.Image:
    cap = cv2.VideoCapture(video_path)
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"no frame at {t}s")
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def zero_shot(img: Image.Image, labels: list[str], top: int = 3) -> list[tuple[str, float]]:
    import torch
    _load()
    image = _preprocess(img).unsqueeze(0)
    text = _tokenizer(labels)
    with torch.no_grad():
        feats_i = _clip.encode_image(image)
        feats_t = _clip.encode_text(text)
        feats_i /= feats_i.norm(dim=-1, keepdim=True)
        feats_t /= feats_t.norm(dim=-1, keepdim=True)
        probs = (100.0 * feats_i @ feats_t.T).softmax(dim=-1)[0]
    idx = probs.topk(min(top, len(labels))).indices.tolist()
    return [(labels[i], round(float(probs[i]), 4)) for i in idx]


def aesthetic_score(img: Image.Image) -> float:
    """Lazy proxy: sharpness + colorfulness + brightness balance -> 0..10."""
    arr = np.asarray(img.resize((256, 256)))
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    sharp = cv2.Laplacian(gray, cv2.CV_64F).var()
    sharp_n = min(sharp / 500.0, 1.0)
    (b, g, r) = arr[:, :, 0].astype(float), arr[:, :, 1].astype(float), arr[:, :, 2].astype(float)
    rg, yb = r - g, 0.5 * (r + g) - b
    colorful = np.sqrt(rg.std() ** 2 + yb.std() ** 2) + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    col_n = min(colorful / 100.0, 1.0)
    bright = gray.mean() / 255.0
    bright_n = 1.0 - abs(bright - 0.55) * 2  # peak around mid-bright
    return round(10 * (0.45 * sharp_n + 0.35 * col_n + 0.20 * max(bright_n, 0)), 2)


def analyze_frame(img: Image.Image) -> dict:
    from .provider import use_api, analyze_with_api
    if use_api():
        try:
            return analyze_with_api(img)
        except Exception:
            pass  # fall through to local CLIP
    tags = zero_shot(img, TAGS, top=3)
    emotions = zero_shot(img, [f"a {e} scene" for e in EMOTIONS], top=1)
    return {
        "tags": tags,
        "emotion": emotions[0][0].replace("a ", "").replace(" scene", ""),
        "emotion_conf": emotions[0][1],
        "score": aesthetic_score(img),
    }
