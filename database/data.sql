-- Datos Iniciales de Fábrica (Se ignoran si ya existen)

-- 1. Usuario inicial (Contraseña por defecto: TuPasswordLocal2026)
-- Hash generado mediante PBKDF2-HMAC-SHA256 (salt='sentinel', iter=100000)
INSERT OR IGNORE INTO users (id, username, password_hash, role, is_active, created_at)
VALUES (
    1,
    'admin',
    'aed629394253868204cede2a095211de7228e93f6a05046a3596c6c8f0a15d29',
    'admin',
    1,
    strftime('%s', 'now')
);

-- 2. Configuración global del sistema
INSERT OR IGNORE INTO system_settings (key, value_json, updated_at)
VALUES (
    'global_config',
    '{
        "auth": {"enabled": true, "session_secret": "cambia-esta-clave-local-98765", "session_max_age_hours": 24},
        "inference": {"model_path": "yolo11n.pt", "width": 640, "height": 360, "loop_delay_sec": 0.02, "face_recognition": {"enabled": true, "cosine_threshold": 0.40}},
        "storage": {"max_storage_gb": 30.0, "cleanup_high_watermark": 0.90, "cleanup_low_watermark": 0.80},
        "notifications": {"webhook_enabled": false, "webhook_url": "", "telegram_enabled": false, "telegram_bot_token": "", "telegram_chat_id": ""}
    }',
    strftime('%s', 'now')
);

-- 3. Cámara inicial V380 Pro
INSERT OR IGNORE INTO cameras (id, name, enabled, rtsp_url, ptz_json, detection_json, updated_at)
VALUES (
    'cam_v380_01',
    'Cámara Principal V380 Pro',
    1,
    'rtsp://admin:12345@192.168.1.82:554/live/ch00_1',
    '{"enabled": true, "host": "192.168.1.82", "port": 8899, "user": "admin", "password": "12345", "auto_tracking": true, "home_preset": "1", "home_return_sec": 20}',
    '{"classes": [0], "min_confidence": 0.55, "cooldown_seconds": 10, "record_clip": true, "post_detection_sec": 10, "max_clip_duration_sec": 300, "roi_polygon": [], "notify_only_unknown": true, "detect_motion": false, "min_motion_area": 1500}',
    strftime('%s', 'now')
);
