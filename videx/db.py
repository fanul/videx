"""SQLite store for videos + scenes. Vector search deferred to Qdrant."""
import json
import os
import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS videos (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  path TEXT UNIQUE NOT NULL,
  duration REAL,
  status TEXT DEFAULT 'pending',  -- pending|processing|done|error
  error TEXT,
  created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS scenes (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  video_id INTEGER NOT NULL REFERENCES videos(id) ON DELETE CASCADE,
  idx INTEGER NOT NULL,
  start REAL NOT NULL,
  end REAL NOT NULL,
  transcript TEXT,
  tags TEXT,        -- JSON [[tag,conf],...]
  emotion TEXT,
  emotion_conf REAL,
  score REAL,
  description TEXT,
  embedding BLOB,   -- numpy float32 bytes; qdrant later
  UNIQUE(video_id, idx)
);
CREATE INDEX IF NOT EXISTS idx_scenes_video ON scenes(video_id);
CREATE INDEX IF NOT EXISTS idx_scenes_score ON scenes(score DESC);
"""


class DB:
    def __init__(self, path: str | None = None):
        # ponytail: SQLite on CIFS (NAS) can't lock; keep DB local
        if path is None:
            path = os.environ.get("VIDEX_DB") or str(Path.home() / ".local" / "share" / "videx" / "videx.db")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        # lazy migration for existing DBs
        cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(scenes)")}
        if "description" not in cols:
            self.conn.execute("ALTER TABLE scenes ADD COLUMN description TEXT")
            self.conn.commit()

    def add_video(self, path: str) -> int:
        cur = self.conn.execute(
            "INSERT INTO videos(path) VALUES(?) ON CONFLICT(path) DO NOTHING RETURNING id", (path,))
        row = cur.fetchone()
        if row:
            self.conn.commit()
            return row["id"]
        return self.conn.execute("SELECT id FROM videos WHERE path=?", (path,)).fetchone()["id"]

    def set_status(self, vid: int, status: str, duration: float | None = None, error: str | None = None):
        self.conn.execute(
            "UPDATE videos SET status=?, duration=COALESCE(?,duration), error=? WHERE id=?",
            (status, duration, error, vid))
        self.conn.commit()

    def add_scene(self, vid: int, s: dict):
        self.conn.execute(
            """INSERT OR REPLACE INTO scenes(video_id,idx,start,end,transcript,tags,emotion,emotion_conf,score,description,embedding)
               VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
            (vid, s["idx"], s["start"], s["end"], s.get("transcript", ""),
             json.dumps(s.get("tags", [])), s.get("emotion"), s.get("emotion_conf"),
             s.get("score"), s.get("description"), s.get("embedding")))
        self.conn.commit()

    def list_videos(self):
        return [dict(r) for r in self.conn.execute(
            """SELECT v.*, (SELECT COUNT(*) FROM scenes s WHERE s.video_id=v.id) AS scene_count
               FROM videos v ORDER BY v.id DESC""")]

    def get_scenes(self, vid: int):
        rows = self.conn.execute(
            "SELECT * FROM scenes WHERE video_id=? ORDER BY idx", (vid,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["tags"] = json.loads(d["tags"] or "[]")
            d.pop("embedding", None)
            out.append(d)
        return out

    def search_scenes(self, q: str = "", min_score: float = 0, emotion: str = "", limit: int = 50):
        """Lazy text/tag filter. Vector search later via Qdrant."""
        sql = """SELECT s.*, v.path AS video_path FROM scenes s JOIN videos v ON v.id=s.video_id
                 WHERE s.score>=? AND (s.transcript LIKE ? OR s.tags LIKE ?)"""
        args = [min_score, f"%{q}%", f"%{q}%"]
        if emotion:
            sql += " AND s.emotion=?"
            args.append(emotion)
        sql += " ORDER BY s.score DESC LIMIT ?"
        args.append(limit)
        rows = self.conn.execute(sql, args).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["tags"] = json.loads(d["tags"] or "[]")
            d.pop("embedding", None)
            out.append(d)
        return out
