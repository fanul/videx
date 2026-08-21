# videx

AI video indexer: scene detection → whisper transcript → CLIP zero-shot tags/emotion/aesthetic score → SQLite (Qdrant-ready). Web GUI included.

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
uvicorn videx.app:app --host 0.0.0.0 --port 8765
# open http://localhost:8765
```

## Pipeline

1. **scenes** — PySceneDetect `ContentDetector`
2. **transcript** — whisper `base` (set `whisper_model` in `indexer.index_video`)
3. **vision** — CLIP ViT-B/32 zero-shot for tags & emotion; aesthetic score = sharpness+colorfulness+brightness (ponytail heuristic)
4. **storage** — SQLite; per-scene CLIP text embedding stored as BLOB, ready to bulk-upload to Qdrant when needed

## API

- `POST /api/index?path=...` — index NAS/local file (background)
- `POST /api/upload` — multipart upload + index
- `GET /api/videos` / `/api/videos/{id}/scenes`
- `GET /api/search?q=&emotion=&min_score=`

## Sources

Local/NAS paths only. Google Drive: mount via `rclone mount` then index the mount path — no extra code.

## Self-check

```bash
python -m videx.scenes path/to/video.mp4   # prints scene count
```
