"""FastAPI app: upload/index/list/search + static GUI."""
import asyncio
import os
from pathlib import Path

from fastapi import FastAPI, BackgroundTasks, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .db import DB
from .indexer import index_video

app = FastAPI(title="videx")
db = DB()
UPLOAD_DIR = Path(os.environ.get("VIDEX_UPLOADS") or Path.home() / ".local" / "share" / "videx" / "uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

_jobs: dict[int, str] = {}


def _run_index(vid_path: str, key: int):
    _jobs[key] = "running"
    try:
        index_video(vid_path, db)
        _jobs[key] = "done"
    except Exception as e:
        _jobs[key] = f"error: {e}"


@app.post("/api/index")
async def api_index(path: str, bg: BackgroundTasks):
    """Index a video already on disk (NAS path)."""
    if not Path(path).is_file():
        return {"ok": False, "error": f"not found: {path}"}
    vid = db.add_video(path)
    bg.add_task(_run_index, path, vid)
    return {"ok": True, "video_id": vid}


@app.post("/api/upload")
async def api_upload(file: UploadFile, bg: BackgroundTasks):
    dest = UPLOAD_DIR / file.filename
    dest.write_bytes(await file.read())
    vid = db.add_video(str(dest))
    bg.add_task(_run_index, str(dest), vid)
    return {"ok": True, "video_id": vid}


@app.get("/api/videos")
def api_videos():
    return db.list_videos()


@app.get("/api/videos/{vid}/scenes")
def api_scenes(vid: int):
    return db.get_scenes(vid)


@app.get("/api/search")
def api_search(q: str = "", min_score: float = 0, emotion: str = ""):
    return db.search_scenes(q=q, min_score=min_score, emotion=emotion)


@app.get("/api/status/{vid}")
def api_status(vid: int):
    return {"job": _jobs.get(vid, "unknown")}


web = Path(__file__).parent.parent / "web"
app.mount("/", StaticFiles(directory=web, html=True), name="web")
