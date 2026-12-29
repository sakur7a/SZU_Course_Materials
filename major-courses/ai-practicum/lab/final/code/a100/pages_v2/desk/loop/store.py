"""Small durable SQLite store. Feedback events and queue jobs have different lifetimes."""
import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from .common import now, digest


class Store:
    def __init__(self,root):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)
        self.path=self.root/'loop.sqlite3'
        with self.connect() as db:
            db.executescript('''
            CREATE TABLE IF NOT EXISTS images(id TEXT PRIMARY KEY,path TEXT NOT NULL,width INTEGER,height INTEGER);
            CREATE TABLE IF NOT EXISTS predictions(id TEXT PRIMARY KEY,image_id TEXT NOT NULL,model_version TEXT NOT NULL,payload TEXT NOT NULL,created TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS feedback(id TEXT PRIMARY KEY,prediction_id TEXT NOT NULL,payload TEXT NOT NULL,created TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS queue(image_id TEXT PRIMARY KEY,prediction_id TEXT NOT NULL,status TEXT NOT NULL DEFAULT 'pending',task_id INTEGER,error TEXT,attempts INTEGER NOT NULL DEFAULT 0,generation INTEGER NOT NULL DEFAULT 1);
            CREATE TABLE IF NOT EXISTS deployments(id INTEGER PRIMARY KEY AUTOINCREMENT,model_version TEXT NOT NULL,created TEXT NOT NULL,action TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS annotation_sessions(id TEXT PRIMARY KEY,image_id TEXT NOT NULL,condition TEXT NOT NULL,started REAL NOT NULL,elapsed REAL,annotation TEXT);
            ''')

    @contextmanager
    def connect(self):
        db=sqlite3.connect(self.path,timeout=30);db.row_factory=sqlite3.Row
        try:
            yield db;db.commit()
        except Exception:
            db.rollback();raise
        finally: db.close()

    def image(self,image_id):
        with self.connect() as db:
            row=db.execute('SELECT * FROM images WHERE id=?',(image_id,)).fetchone()
            if not row: raise KeyError(image_id)
            return dict(row)

    def add_image(self,image_id,path,width,height):
        with self.connect() as db:
            db.execute('INSERT OR IGNORE INTO images VALUES(?,?,?,?)',(image_id,str(path),width,height))

    def prediction(self,image_id,model_version,regions):
        import uuid
        payload={'regions':regions}; prediction_id=uuid.uuid4().hex
        with self.connect() as db:
            db.execute('INSERT INTO predictions VALUES(?,?,?,?,?)',(prediction_id,image_id,model_version,json.dumps(payload),now()))
        return {'prediction_id':prediction_id,'image_id':image_id,'model_version':model_version,**payload}

    def feedback(self,prediction_id,payload):
        event_id=digest({'prediction_id':prediction_id,**payload})
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            prediction=db.execute('SELECT * FROM predictions WHERE id=?',(prediction_id,)).fetchone()
            if not prediction: raise KeyError(prediction_id)
            inserted=db.execute('INSERT OR IGNORE INTO feedback VALUES(?,?,?,?)',(event_id,prediction_id,json.dumps(payload),now())).rowcount
            if not payload['correct']:
                db.execute('INSERT OR IGNORE INTO queue(image_id,prediction_id) VALUES(?,?)',(prediction['image_id'],prediction_id))
                # A new error after completion creates a new review need, using the next LS task generation.
                if inserted:
                    db.execute("UPDATE queue SET status='pending',error=NULL,task_id=NULL,generation=generation+1,prediction_id=? WHERE image_id=? AND status='completed'",(prediction_id,prediction['image_id']))
                    db.execute("UPDATE queue SET status='pending' WHERE image_id=? AND status='awaiting_annotation'",(prediction['image_id'],))
        return {'feedback_id':event_id,'image_id':prediction['image_id']}

    def stats(self):
        with self.connect() as db:
            counts={r['status']:r['n'] for r in db.execute('SELECT status,count(*) n FROM queue GROUP BY status')}
            return {k:counts.get(k,0) for k in ['pending','awaiting_annotation','completed','failed']}

    def latest_prediction(self,image_id):
        with self.connect() as db:
            row=db.execute('SELECT * FROM predictions WHERE image_id=? ORDER BY rowid DESC LIMIT 1',(image_id,)).fetchone()
            if not row: raise KeyError(image_id)
            return dict(row)

    def active_version(self):
        with self.connect() as db:
            row=db.execute('SELECT model_version FROM deployments ORDER BY id DESC LIMIT 1').fetchone()
            return row[0] if row else None

    def activate(self,version,action='deploy'):
        with self.connect() as db:
            db.execute('INSERT INTO deployments(model_version,created,action) VALUES(?,?,?)',(version,now(),action))

    def previous_version(self):
        with self.connect() as db:
            active=self.active_version()
            row=db.execute('SELECT model_version FROM deployments WHERE model_version!=? ORDER BY id DESC LIMIT 1',(active,)).fetchone()
            if not row: raise ValueError('No previous deployment')
            return row[0]
