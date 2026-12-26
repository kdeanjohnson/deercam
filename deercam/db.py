import json
import sqlite3
from contextlib import contextmanager
from datetime import date

from .config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS cameras (
    camera_id TEXT PRIMARY KEY,
    name TEXT,
    lat REAL,                                -- camera location, for the map and sunrise/sunset
    lon REAL,
    location_source TEXT                     -- gps (reported by Reveal) | manual (pin placed by the user)
);

CREATE TABLE IF NOT EXISTS photos (
    photo_id TEXT PRIMARY KEY,
    camera_id TEXT NOT NULL,
    taken_utc TEXT NOT NULL,
    minutes_since_midnight INTEGER,
    path TEXT,
    weather_json TEXT,
    meta_json TEXT,
    detected INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_photos_taken ON photos(taken_utc);
CREATE INDEX IF NOT EXISTS idx_photos_gallery ON photos(taken_utc DESC, photo_id DESC);

CREATE TABLE IF NOT EXISTS photo_favorites (
    user_id INTEGER NOT NULL,
    photo_id TEXT NOT NULL REFERENCES photos(photo_id) ON DELETE CASCADE,
    PRIMARY KEY (user_id, photo_id)
);

-- One row per animal box MegaDetector finds. Everything downstream (sex, rack, buck id)
-- hangs off the detection, since one photo can hold several deer.
CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    photo_id TEXT NOT NULL REFERENCES photos(photo_id),
    x1 REAL, y1 REAL, x2 REAL, y2 REAL,      -- normalized 0..1
    conf REAL,
    crop_path TEXT,
    status TEXT NOT NULL DEFAULT 'new',      -- new | too_small | analyzed | error
    species TEXT,                            -- deer | other | unknown
    animal TEXT,                             -- a person's label for a non-deer animal (wildlife.KINDS), over the AI's
    sex TEXT,                                -- buck | doe | fawn | unknown
    analysis_json TEXT,
    embedding BLOB,
    buck_id INTEGER REFERENCES bucks(id),
    match_status TEXT,                       -- auto | confirmed | review | rejected | untracked (a buck nobody's naming)
    match_confidence REAL,
    match_reason TEXT
);
CREATE INDEX IF NOT EXISTS idx_det_photo ON detections(photo_id);
CREATE INDEX IF NOT EXISTS idx_det_buck ON detections(buck_id);

CREATE TABLE IF NOT EXISTS bucks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL UNIQUE,
    notes TEXT,
    generic INTEGER NOT NULL DEFAULT 0,      -- 1 = auto-grouped with a placeholder name
    status TEXT NOT NULL DEFAULT 'alive',    -- alive | harvested | dead
    status_date TEXT,                        -- YYYY-MM-DD; no sightings are matched to him after this
    status_note TEXT,                        -- who/where/score, how he was found
    tag TEXT,                                -- target (hit list) | watch | pass (let him walk)
    created_utc TEXT DEFAULT CURRENT_TIMESTAMP
);

-- Per-season notes on a buck's rack. Antlers regrow every year, so a feature like a missing brow
-- tine only means something within its season; bucks.notes holds what carries over (body, habits).
CREATE TABLE IF NOT EXISTS buck_seasons (
    buck_id INTEGER NOT NULL REFERENCES bucks(id) ON DELETE CASCADE,
    season INTEGER NOT NULL,
    notes TEXT,
    PRIMARY KEY (buck_id, season)
);
"""

# Columns added after the first release, for databases created before them.
MIGRATIONS = [
    ("bucks", "generic", "INTEGER NOT NULL DEFAULT 0"),
    ("bucks", "status", "TEXT NOT NULL DEFAULT 'alive'"),
    ("bucks", "status_date", "TEXT"),
    ("bucks", "status_note", "TEXT"),
    ("bucks", "tag", "TEXT"),
    ("bucks", "cover_id", "INTEGER"),  # the detection picked as his profile picture; only counts while it's still his
    ("cameras", "lat", "REAL"),
    ("cameras", "heading", "REAL"),  # which way the camera faces, degrees clockwise from north; null = unknown
    # where the hunter sits to watch this camera's spot (the trip planner checks the wind against it); null = not set
    ("cameras", "stand_lat", "REAL"),
    ("cameras", "stand_lon", "REAL"),
    ("cameras", "lon", "REAL"),
    ("cameras", "location_source", "TEXT"),
    ("detections", "animal", "TEXT"),
    ("detections", "reviewed_at", "TEXT"),  # when a person last decided what this animal is (UTC ISO)
    ("detections", "reviewed_by", "INTEGER"),  # and which user
    ("photos", "hd_id", "TEXT"),
    # where the head and antlers are in a buck crop (heads.py): JSON [x1, y1, x2, y2, score] as fractions
    # of the crop, [] when none was found, NULL until looked for
    ("detections", "head_box", "TEXT"),
    # one age estimate per buck per season (age.py)
    ("buck_seasons", "age_class", "TEXT"),        # 1.5 | 2.5 | 3.5 | 4.5 | 5.5_plus | unknown
    ("buck_seasons", "age_confidence", "TEXT"),   # low | medium | high
    ("buck_seasons", "age_reason", "TEXT"),
    ("buck_seasons", "age_cues", "TEXT"),         # JSON: neck, chest_and_belly, legs_and_body, face, rack
    ("buck_seasons", "age_photos", "INTEGER"),    # his photos that season when it was made
    ("buck_seasons", "age_at", "TEXT"),
    # one rough Boone and Crockett range per buck per season (score.py)
    ("buck_seasons", "score_low", "INTEGER"),      # gross inches; NULL with score_photos set = couldn't tell
    ("buck_seasons", "score_high", "INTEGER"),
    ("buck_seasons", "score_confidence", "TEXT"),  # low | medium | high | unknown
    ("buck_seasons", "score_reason", "TEXT"),
    ("buck_seasons", "score_cues", "TEXT"),        # JSON: points, spread, beams, tines, mass
    ("buck_seasons", "score_photos", "INTEGER"),   # his photos that season when it was made
    ("buck_seasons", "score_at", "TEXT"),  # Reveal's id for the HD copy shown in place of this photo (sync._place_hd)
]


def _move_rack_notes(conn):
    """Before seasons, bucks.notes held rack features. Move them to the seasons the buck was seen in."""
    for b in conn.execute("SELECT id, notes FROM bucks WHERE notes IS NOT NULL AND notes<>''").fetchall():
        seasons = {r[0] for r in conn.execute(
            """SELECT DISTINCT season(p.taken_utc) FROM detections d JOIN photos p USING(photo_id)
               WHERE d.buck_id=?""", (b["id"],))} or {settings.current_season()}
        for season in seasons:
            conn.execute("INSERT OR IGNORE INTO buck_seasons(buck_id, season, notes) VALUES(?,?,?)",
                         (b["id"], season, b["notes"]))
        conn.execute("UPDATE bucks SET notes=NULL WHERE id=?", (b["id"],))


# One-off data changes, run in order and tracked with PRAGMA user_version.
DATA_MIGRATIONS = [_move_rack_notes]


def connect() -> sqlite3.Connection:
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    # WAL + busy timeout so the review UI can write while a pipeline run is mid-transaction.
    conn = sqlite3.connect(settings.db_path, timeout=30, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA foreign_keys = ON")
    # season(taken_utc) -> the antler year a photo belongs to, usable in any query
    conn.create_function("season", 1, lambda ts: settings.season_of(ts) if ts else None, deterministic=True)
    conn.executescript(SCHEMA)
    for table, column, decl in MIGRATIONS:
        if column not in {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")
    conn.execute("CREATE INDEX IF NOT EXISTS idx_photos_hd ON photos(hd_id)")
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    for i, migrate in enumerate(DATA_MIGRATIONS[version:], version + 1):
        migrate(conn)
        conn.execute(f"PRAGMA user_version = {i}")
        conn.commit()
    return conn


def pins_file():
    return settings.data_dir / "camera_locations.json"


def save_pins(conn) -> None:
    """Copy hand-placed camera pins to their own small file, so they survive a rebuilt database."""
    pins = {r["camera_id"]: {"name": r["name"], "lat": r["lat"], "lon": r["lon"]}
                            | ({"stand": [r["stand_lat"], r["stand_lon"]]} if r["stand_lat"] is not None else {})
            for r in conn.execute("SELECT * FROM cameras WHERE location_source='manual'")}
    pins_file().write_text(json.dumps(pins, indent=2, ensure_ascii=False), encoding="utf-8")


def restore_pins(conn) -> None:
    """Put back saved pins for cameras that have no location (e.g. after the database was recreated)."""
    if not pins_file().exists():
        return
    for camera_id, pin in json.loads(pins_file().read_text(encoding="utf-8")).items():
        conn.execute("INSERT OR IGNORE INTO cameras(camera_id, name) VALUES(?, ?)", (camera_id, pin.get("name")))
        conn.execute("""UPDATE cameras SET lat=?, lon=?, location_source='manual'
                        WHERE camera_id=? AND (lat IS NULL OR location_source='gps')""",
                     (pin["lat"], pin["lon"], camera_id))
        if pin.get("stand"):
            conn.execute("UPDATE cameras SET stand_lat=?, stand_lon=? WHERE camera_id=? AND stand_lat IS NULL",
                         (*pin["stand"], camera_id))


def backup(keep: int = 14) -> None:
    """One snapshot of the database per day in DATA_DIR/backups, keeping the newest `keep`."""
    folder = settings.data_dir / "backups"
    folder.mkdir(exist_ok=True)
    target = folder / f"deercam-{date.today().isoformat()}.db"
    if target.exists() or not settings.db_path.exists():
        return
    src = sqlite3.connect(settings.db_path, timeout=30)
    try:
        dst = sqlite3.connect(target)
        src.backup(dst)
        dst.close()
    finally:
        src.close()
    for old in sorted(folder.glob("deercam-*.db"))[:-keep]:
        old.unlink()


@contextmanager
def session():
    conn = connect()
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def dumps(obj) -> str:
    return json.dumps(obj, separators=(",", ":"))
