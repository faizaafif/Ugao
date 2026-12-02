"""SQLite storage (replaces Supabase PostgreSQL and Supabase Auth). One file: data/ugao.db.

Tables
    users       id, name, email (unique, lower case), password_hash (scrypt), created_at
    sessions    token_hash (SHA-256 of the login token; the token itself is never stored), user_id,
                created_at, expires_at
    farms       id, user_id -> users, name, location, lat, lon, created_at
    crops       id, farm_id -> farms, crop, variety, planted_on, notes, created_at
    detections  id, user_id -> users, farm_id -> farms (optional), crop_id -> crops (optional), crop,
                prediction, confidence, is_healthy, unclear, severity_percent, severity_label,
                risk_score, risk_level, created_at, data (the full result as JSON)
    chat_messages  id, user_id -> users, detection_id -> detections (NULL for the app-wide chat),
                role (user or assistant), content, language (en/hi/mr), source (llm; refused = not a
                farming question; fallback = model unavailable; stopped = answer interrupted), created_at

Every function that reads or changes user data takes the owner's user_id and only touches that
user's rows, so one account can never see or delete another account's data. Guests (not logged in)
have no rows at all: their results live only in their browser session.
Deleting a user deletes everything they own; deleting a farm deletes its crops and keeps its
detections (farm_id set to NULL); deleting a detection deletes its chat.
"""
import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

from backend import config

SCHEMA_VERSION = 3  # 2: chat_messages, 3: users, sessions and user_id columns
SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    expires_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS farms (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER REFERENCES users(id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    location TEXT NOT NULL,
    lat REAL,
    lon REAL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS crops (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    farm_id INTEGER NOT NULL REFERENCES farms(id) ON DELETE CASCADE,
    crop TEXT NOT NULL,
    variety TEXT,
    planted_on TEXT,
    notes TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER REFERENCES users(id) ON DELETE CASCADE,
    farm_id INTEGER REFERENCES farms(id) ON DELETE SET NULL,
    crop_id INTEGER REFERENCES crops(id) ON DELETE SET NULL,
    crop TEXT NOT NULL,
    prediction TEXT NOT NULL,
    confidence REAL NOT NULL,
    is_healthy INTEGER NOT NULL,
    unclear INTEGER NOT NULL,
    severity_percent REAL,
    severity_label TEXT,
    risk_score REAL NOT NULL,
    risk_level TEXT NOT NULL,
    created_at TEXT NOT NULL,
    data TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chat_messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER REFERENCES users(id) ON DELETE CASCADE,
    detection_id INTEGER REFERENCES detections(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content TEXT NOT NULL,
    language TEXT NOT NULL,
    source TEXT,
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_crops_farm ON crops(farm_id);
CREATE INDEX IF NOT EXISTS idx_sessions_user ON sessions(user_id);
"""
# indexes on user_id are created after the migration below has added the column to old databases
INDEXES = """
CREATE INDEX IF NOT EXISTS idx_farms_user ON farms(user_id);
CREATE INDEX IF NOT EXISTS idx_detections_user ON detections(user_id, created_at);
CREATE INDEX IF NOT EXISTS idx_detections_farm ON detections(farm_id, created_at);
CREATE INDEX IF NOT EXISTS idx_chat_user ON chat_messages(user_id, detection_id, id);
"""

_init_lock = threading.Lock()
_initialised = set()


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _add_column(conn, table, column, decl):
    cols = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
    if column not in cols:
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")


def init(path=None):
    path = path or config.db_path()
    with _init_lock:
        if path in _initialised and os.path.exists(path):
            return
        os.makedirs(os.path.dirname(path), exist_ok=True)
        conn = sqlite3.connect(path)
        try:
            conn.execute("PRAGMA journal_mode=WAL")   # lets several app sessions read and write at once
            conn.executescript(SCHEMA)
            # upgrade databases made before accounts existed (schema 1-2)
            for table in ("farms", "detections", "chat_messages"):
                _add_column(conn, table, "user_id", "INTEGER REFERENCES users(id) ON DELETE CASCADE")
            conn.executescript(INDEXES)
            conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            conn.commit()
        finally:
            conn.close()
        _initialised.add(path)


@contextmanager
def connect():
    """A connection for one request or one operation; commits on success."""
    path = config.db_path()
    init(path)
    conn = sqlite3.connect(path, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys=ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ------------------------------------------------------------------ users and sessions
def create_user(name, email, password_hash):
    """Create an account. The first account also receives any data saved before accounts existed."""
    with connect() as c:
        first = c.execute("SELECT COUNT(*) FROM users").fetchone()[0] == 0
        cur = c.execute("INSERT INTO users (name, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
                        (name, email, password_hash, now_iso()))
        uid = cur.lastrowid
        if first:
            for table in ("farms", "detections", "chat_messages"):
                c.execute(f"UPDATE {table} SET user_id = ? WHERE user_id IS NULL", (uid,))
        return _user(c.execute("SELECT * FROM users WHERE id = ?", (uid,)).fetchone())


def _user(row):
    return {k: row[k] for k in ("id", "name", "email", "created_at")} if row else None


def get_user(user_id):
    with connect() as c:
        return _user(c.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone())


def get_user_with_hash(email):
    with connect() as c:
        row = c.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
        return ({**_user(row), "password_hash": row["password_hash"]}) if row else None


def password_hash_of(user_id):
    with connect() as c:
        row = c.execute("SELECT password_hash FROM users WHERE id = ?", (user_id,)).fetchone()
        return row["password_hash"] if row else None


def update_user(user_id, name=None, password_hash=None):
    with connect() as c:
        if name is not None:
            c.execute("UPDATE users SET name = ? WHERE id = ?", (name, user_id))
        if password_hash is not None:
            c.execute("UPDATE users SET password_hash = ? WHERE id = ?", (password_hash, user_id))
        return _user(c.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone())


def delete_user(user_id):
    """Delete an account and everything it owns. Returns the image paths to remove from disk."""
    with connect() as c:
        images = [json.loads(r["data"]).get("images") for r in
                  c.execute("SELECT data FROM detections WHERE user_id = ?", (user_id,))]
        c.execute("DELETE FROM chat_messages WHERE user_id = ?", (user_id,))
        c.execute("DELETE FROM detections WHERE user_id = ?", (user_id,))
        c.execute("DELETE FROM farms WHERE user_id = ?", (user_id,))
        c.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
        c.execute("DELETE FROM users WHERE id = ?", (user_id,))
        return [i for i in images if i]


def create_session(token_hash, user_id, days):
    now = datetime.now(timezone.utc)
    with connect() as c:
        c.execute("DELETE FROM sessions WHERE expires_at < ?", (now.isoformat(timespec="seconds"),))
        c.execute("INSERT INTO sessions (token_hash, user_id, created_at, expires_at) VALUES (?, ?, ?, ?)",
                  (token_hash, user_id, now.isoformat(timespec="seconds"),
                   (now + timedelta(days=days)).isoformat(timespec="seconds")))


def session_user(token_hash):
    with connect() as c:
        row = c.execute("SELECT u.* FROM sessions s JOIN users u ON u.id = s.user_id "
                        "WHERE s.token_hash = ? AND s.expires_at > ?", (token_hash, now_iso())).fetchone()
        return _user(row)


def delete_session(token_hash):
    with connect() as c:
        c.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))


def delete_user_sessions(user_id, keep_hash=None):
    with connect() as c:
        c.execute("DELETE FROM sessions WHERE user_id = ? AND token_hash != ?", (user_id, keep_hash or ""))


# ------------------------------------------------------------------ farms
def create_farm(user_id, name, location, lat=None, lon=None):
    with connect() as c:
        cur = c.execute("INSERT INTO farms (user_id, name, location, lat, lon, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                        (user_id, name, location, lat, lon, now_iso()))
        return _farm(c, cur.lastrowid, user_id)


def _farm(conn, farm_id, user_id):
    row = conn.execute("SELECT * FROM farms WHERE id = ? AND user_id = ?", (farm_id, user_id)).fetchone()
    return dict(row) if row else None


def get_farm(user_id, farm_id):
    with connect() as c:
        return _farm(c, farm_id, user_id)


def list_farms(user_id):
    with connect() as c:
        return [dict(r) for r in c.execute("SELECT * FROM farms WHERE user_id = ? ORDER BY name COLLATE NOCASE",
                                           (user_id,))]


def update_farm(user_id, farm_id, **fields):
    allowed = {k: v for k, v in fields.items() if k in ("name", "location", "lat", "lon")}
    with connect() as c:
        if allowed:
            sets = ", ".join(f"{k} = ?" for k in allowed)
            c.execute(f"UPDATE farms SET {sets} WHERE id = ? AND user_id = ?", (*allowed.values(), farm_id, user_id))
        return _farm(c, farm_id, user_id)


def delete_farm(user_id, farm_id):
    with connect() as c:
        return c.execute("DELETE FROM farms WHERE id = ? AND user_id = ?", (farm_id, user_id)).rowcount > 0


# ------------------------------------------------------------------ crops (owned through their farm)
def create_crop(user_id, farm_id, crop, variety=None, planted_on=None, notes=None):
    with connect() as c:
        if not _farm(c, farm_id, user_id):
            return None
        cur = c.execute("INSERT INTO crops (farm_id, crop, variety, planted_on, notes, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?)", (farm_id, crop, variety, planted_on, notes, now_iso()))
        return dict(c.execute("SELECT * FROM crops WHERE id = ?", (cur.lastrowid,)).fetchone())


def get_crop(user_id, crop_id):
    with connect() as c:
        row = c.execute("SELECT c.* FROM crops c JOIN farms f ON f.id = c.farm_id WHERE c.id = ? AND f.user_id = ?",
                        (crop_id, user_id)).fetchone()
        return dict(row) if row else None


def list_crops(user_id, farm_id):
    with connect() as c:
        return [dict(r) for r in c.execute(
            "SELECT c.* FROM crops c JOIN farms f ON f.id = c.farm_id WHERE c.farm_id = ? AND f.user_id = ? "
            "ORDER BY c.id", (farm_id, user_id))]


def delete_crop(user_id, crop_id):
    with connect() as c:
        return c.execute("DELETE FROM crops WHERE id = ? AND farm_id IN (SELECT id FROM farms WHERE user_id = ?)",
                         (crop_id, user_id)).rowcount > 0


# ------------------------------------------------------------------ detections
def insert_detection(user_id, record):
    """Insert a detection record (see backend.detection) for a user and return its new id."""
    sev = record["severity"]
    with connect() as c:
        cur = c.execute(
            "INSERT INTO detections (user_id, farm_id, crop_id, crop, prediction, confidence, is_healthy, unclear, "
            "severity_percent, severity_label, risk_score, risk_level, created_at, data) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (user_id, record.get("farm_id"), record.get("crop_id"), record["crop"], record["prediction"],
             record["confidence"], int(record["is_healthy"]), int(record["unclear"]),
             sev["percent"] if sev["leaf_found"] else None, sev["label"],
             record["risk"]["score"], record["risk"]["level"], record["created_at"], json.dumps(record)))
        return cur.lastrowid


def _record(row):
    rec = json.loads(row["data"])
    rec["id"], rec["farm_id"], rec["crop_id"] = row["id"], row["farm_id"], row["crop_id"]
    return rec


def get_detection(user_id, detection_id):
    with connect() as c:
        row = c.execute("SELECT * FROM detections WHERE id = ? AND user_id = ?", (detection_id, user_id)).fetchone()
        return _record(row) if row else None


def _detection_filter(user_id, farm_id=None, crop=None):
    where, args = ["user_id = ?"], [user_id]
    if farm_id is not None:
        where.append("farm_id = ?")
        args.append(farm_id)
    if crop:
        where.append("crop = ?")
        args.append(crop)
    return "WHERE " + " AND ".join(where), args


def list_detections(user_id, farm_id=None, crop=None, limit=50, offset=0):
    where, args = _detection_filter(user_id, farm_id, crop)
    with connect() as c:
        total = c.execute(f"SELECT COUNT(*) FROM detections {where}", args).fetchone()[0]
        rows = c.execute(f"SELECT * FROM detections {where} ORDER BY created_at DESC, id DESC LIMIT ? OFFSET ?",
                         (*args, limit, offset)).fetchall()
        return total, [_record(r) for r in rows]


def delete_detections(user_id, detection_ids):
    """Delete some of a user's detections. Returns the image paths of the deleted rows."""
    ids = [int(i) for i in detection_ids]
    if not ids:
        return []
    marks = ",".join("?" * len(ids))
    with connect() as c:
        rows = c.execute(f"SELECT data FROM detections WHERE user_id = ? AND id IN ({marks})", (user_id, *ids)).fetchall()
        c.execute(f"DELETE FROM detections WHERE user_id = ? AND id IN ({marks})", (user_id, *ids))
        return [json.loads(r["data"]).get("images") for r in rows if json.loads(r["data"]).get("images")]


def delete_all_detections(user_id, farm_id=None, crop=None):
    """Delete all of a user's detections (optionally only those of one farm and/or crop)."""
    where, args = _detection_filter(user_id, farm_id, crop)
    with connect() as c:
        rows = c.execute(f"SELECT data FROM detections {where}", args).fetchall()
        c.execute(f"DELETE FROM detections {where}", args)
        return [json.loads(r["data"]).get("images") for r in rows if json.loads(r["data"]).get("images")]


# ------------------------------------------------------------------ chat
def add_chat_message(user_id, detection_id, role, content, language, source=None):
    with connect() as c:
        cur = c.execute("INSERT INTO chat_messages (user_id, detection_id, role, content, language, source, created_at) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)", (user_id, detection_id, role, content, language, source, now_iso()))
        return dict(c.execute("SELECT * FROM chat_messages WHERE id = ?", (cur.lastrowid,)).fetchone())


def list_chat_messages(user_id, detection_id=None, limit=100):
    """A user's messages for one detection's chat (or the app-wide chat when detection_id is None), oldest first."""
    cond = "detection_id IS NULL" if detection_id is None else "detection_id = ?"
    args = (user_id,) if detection_id is None else (user_id, detection_id)
    with connect() as c:
        rows = c.execute(f"SELECT * FROM (SELECT * FROM chat_messages WHERE user_id = ? AND {cond} "
                         "ORDER BY id DESC LIMIT ?) ORDER BY id", (*args, limit)).fetchall()
        return [dict(r) for r in rows]


def delete_chat_messages(user_id, detection_id=None):
    cond = "detection_id IS NULL" if detection_id is None else "detection_id = ?"
    args = (user_id,) if detection_id is None else (user_id, detection_id)
    with connect() as c:
        return c.execute(f"DELETE FROM chat_messages WHERE user_id = ? AND {cond}", args).rowcount


# ------------------------------------------------------------------ dashboard
def dashboard(user_id, farm_id=None, days=30, crop=None):
    """Totals, risk levels, most common conditions and a daily risk trend for a user (optionally for
    one farm and/or one crop)."""
    where, args = _detection_filter(user_id, farm_id, crop)
    with connect() as c:
        total = c.execute(f"SELECT COUNT(*) FROM detections {where}", args).fetchone()[0]
        healthy = c.execute(f"SELECT COUNT(*) FROM detections {where} AND is_healthy = 1", args).fetchone()[0]
        levels = {r[0]: r[1] for r in c.execute(
            f"SELECT risk_level, COUNT(*) FROM detections {where} GROUP BY risk_level", args)}
        top = [{"prediction": r[0], "count": r[1]} for r in c.execute(
            f"SELECT prediction, COUNT(*) n FROM detections {where} GROUP BY prediction ORDER BY n DESC LIMIT 5", args)]
        since = datetime.now(timezone.utc).timestamp() - days * 86400
        since_iso = datetime.fromtimestamp(since, timezone.utc).isoformat(timespec="seconds")
        trend = [{"date": r[0], "detections": r[1], "avg_risk": round(r[2], 1), "max_risk": round(r[3], 1)}
                 for r in c.execute(
                     f"SELECT substr(created_at, 1, 10) d, COUNT(*), AVG(risk_score), MAX(risk_score) FROM detections "
                     f"{where} AND created_at >= ? GROUP BY d ORDER BY d", (*args, since_iso))]
    return {"total": total, "healthy": healthy, "diseased": total - healthy,
            "risk_levels": {k: levels.get(k, 0) for k in ("Low", "Medium", "High")},
            "top_conditions": top, "trend": trend}
