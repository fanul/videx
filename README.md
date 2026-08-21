# videx

AI video indexer: scene detection → whisper transcript → CLIP zero-shot tags/emotion/aesthetic score → SQLite (Qdrant-ready). Web GUI included.

## Setup

```bash
pip install -r requirements.txt
```

## Run (local)

```bash
uvicorn videx.app:app --host 0.0.0.0 --port 8765
# open http://localhost:8765
```

## Run (Docker)

```bash
docker compose up --build
# GUI at http://localhost:8765
# NAS accessible read-only di container path /nas
# Index via: POST /api/index?path=/nas/Project/Life/video.mp4
```

## Pipeline

1. **scenes** — PySceneDetect `ContentDetector`
2. **transcript** — whisper `base` (env `WHISPER_MODEL`)
3. **vision** — dua provider, dipilih otomatis:
   - **API** (default kalau `VISION_API_KEY` ada) — OpenAI-compatible vision model (`gpt-4o-mini`, Gemini, Qwen-VL, dll). Return tags + emotion + score + description dalam satu call. Set `VISION_BASE_URL` / `VISION_MODEL` untuk provider lain.
   - **Local CLIP** — fallback; ViT-B/32 zero-shot, heuristic aesthetic score.
4. **storage** — SQLite di `/data/videx.db` (env `VIDEX_DB`); per-scene CLIP text embedding stored as BLOB, ready to bulk-upload to Qdrant when needed

## API

- `POST /api/index?path=...` — index file yang bisa diakses container (background)
- `POST /api/upload` — multipart upload + index
- `GET /api/videos` / `/api/videos/{id}/scenes`
- `GET /api/search?q=&emotion=&min_score=`

## Sources

Local/NAS paths only. Google Drive: mount via `rclone mount` di host lalu bind-mount ke container — tanpa kode tambahan.

## Self-check

```bash
python -m videx.scenes path/to/video.mp4   # prints scene count
```
