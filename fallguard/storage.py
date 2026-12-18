import json
import sqlite3
from contextlib import closing, contextmanager
from pathlib import Path


class Store:
    def __init__(self, path):
        self.path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript('''
            CREATE TABLE IF NOT EXISTS events(id TEXT PRIMARY KEY, payload TEXT NOT NULL,
                bell TEXT NOT NULL DEFAULT 'pending', telegram TEXT NOT NULL DEFAULT 'pending');
            CREATE TABLE IF NOT EXISTS profiles(id INTEGER PRIMARY KEY, name TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS gait(id INTEGER PRIMARY KEY, profile INTEGER NOT NULL,
                payload TEXT NOT NULL, FOREIGN KEY(profile) REFERENCES profiles(id));
            CREATE TABLE IF NOT EXISTS settings(key TEXT PRIMARY KEY, payload TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY, payload TEXT NOT NULL);
            ''')

    @contextmanager
    def connect(self):
        with closing(sqlite3.connect(self.path, timeout=15)) as db, db:
            db.execute('PRAGMA foreign_keys=ON')
            yield db

    def setting(self, key, default=None):
        with self.connect() as db:
            row = db.execute('SELECT payload FROM settings WHERE key=?', (key,)).fetchone()
        return default if row is None else json.loads(row[0])

    def save_setting(self, key, value):
        with self.connect() as db:
            db.execute('INSERT INTO settings(key,payload) VALUES(?,?) '
                       'ON CONFLICT(key) DO UPDATE SET payload=excluded.payload',
                       (key, json.dumps(value, ensure_ascii=False)))

    def save_session(self, session):
        with self.connect() as db:
            db.execute('INSERT OR IGNORE INTO sessions(id,payload) VALUES(?,?)',
                       (session['id'], json.dumps(session, ensure_ascii=False)))

    def sessions(self):
        with self.connect() as db:
            return [json.loads(row[0]) for row in db.execute('SELECT payload FROM sessions ORDER BY rowid DESC LIMIT 100')]

    def event(self, event):
        with self.connect() as db:
            cur = db.execute('INSERT OR IGNORE INTO events(id,payload) VALUES(?,?)',
                             (event['id'], json.dumps(event, ensure_ascii=False)))
            return cur.rowcount == 1

    def delivery(self, event_id, channel, status):
        if channel not in ('bell', 'telegram'):
            raise ValueError('Unknown channel')
        with self.connect() as db:
            db.execute(f'UPDATE events SET {channel}=? WHERE id=?', (status, event_id))

    def update_followup(self, event_id, followup, *, queue_reminder=False):
        with self.connect() as db:
            db.execute("UPDATE events SET payload=json_set(payload, '$.followup', json(?)) WHERE id=?",
                       (json.dumps(followup, ensure_ascii=False), event_id))
            if queue_reminder:
                row = db.execute("""
                    UPDATE events SET payload=json_set(payload, '$.telegram_followup', 'pending')
                    WHERE id=? AND json_extract(payload, '$.alert_mode')='repo_risk'
                        AND json_type(payload, '$.telegram_followup') IS NULL
                    RETURNING payload
                """, (event_id,)).fetchone()
                return json.loads(row[0]) if row else None

    def followup_delivery(self, event_id, status):
        with self.connect() as db:
            db.execute("UPDATE events SET payload=json_set(payload, '$.telegram_followup', ?) WHERE id=?",
                       (status, event_id))

    def events(self):
        with self.connect() as db:
            return [dict(json.loads(p), bell=b, telegram=t) for p, b, t in
                    db.execute('SELECT payload,bell,telegram FROM events ORDER BY rowid DESC LIMIT 200')]

    def profiles(self):
        with self.connect() as db:
            return [dict(id=i, name=n) for i, n in db.execute('SELECT id,name FROM profiles')]

    def add_profile(self, name):
        if not name.strip() or len(name) > 120:
            raise ValueError('Invalid name')
        with self.connect() as db:
            return db.execute('INSERT INTO profiles(name) VALUES(?)', (name.strip(),)).lastrowid

    def save_gait(self, profile, result):
        with self.connect() as db:
            db.execute('INSERT INTO gait(profile,payload) VALUES(?,?)', (profile, json.dumps(result, ensure_ascii=False)))

    def gait(self):
        with self.connect() as db:
            return [dict(profile=p, **json.loads(r)) for p, r in db.execute('SELECT profile,payload FROM gait ORDER BY id DESC')]
