-- Esquema de Sentinel NVR (SQLite WAL)
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    role TEXT DEFAULT 'admin',
    is_active INTEGER DEFAULT 1,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS system_settings (
    key TEXT PRIMARY KEY,
    value_json TEXT NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS cameras (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    enabled INTEGER DEFAULT 1,
    rtsp_url TEXT NOT NULL,
    ptz_json TEXT NOT NULL,
    detection_json TEXT NOT NULL,
    updated_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS events (
    event_id TEXT PRIMARY KEY,
    camera_id TEXT NOT NULL,
    camera_name TEXT NOT NULL,
    event_type TEXT NOT NULL,
    timestamp REAL NOT NULL,
    max_confidence REAL NOT NULL,
    person_count INTEGER NOT NULL,
    detected_names_json TEXT,
    snapshot_path TEXT,
    clip_path TEXT,
    clip_status TEXT DEFAULT 'disabled',
    video_meta_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_ts ON events(timestamp DESC);

CREATE TABLE IF NOT EXISTS face_profiles (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    category TEXT NOT NULL,
    notes TEXT DEFAULT '',
    lives_in_house INTEGER DEFAULT 0,
    relation_tag TEXT DEFAULT '',
    auto_learn INTEGER DEFAULT 1,
    created_at REAL NOT NULL,
    last_seen REAL NOT NULL,
    seen_count INTEGER DEFAULT 0
);

CREATE TABLE IF NOT EXISTS face_embeddings (
    id TEXT PRIMARY KEY,
    profile_id TEXT NOT NULL,
    embedding_blob BLOB NOT NULL,
    thumbnail_path TEXT NOT NULL,
    quality_score REAL,
    source TEXT DEFAULT 'auto',
    created_at REAL NOT NULL,
    FOREIGN KEY(profile_id) REFERENCES face_profiles(id) ON DELETE CASCADE
);