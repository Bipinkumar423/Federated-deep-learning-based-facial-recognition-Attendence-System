"""
DATABASE MODULE v5
Tables: users, students, attendance, ip_cameras
Roles: admin, fa
"""
import sqlite3, os, hashlib
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), 'attendance.db')

DEPARTMENTS = ['CSE', 'ECE', 'MECH', 'EEE']
SLOTS       = ['Slot1', 'Slot2', 'Slot3']
SUBJECTS    = {
    'Slot1': ['Machine Learning', 'Data Structures', 'Mathematics'],
    'Slot2': ['DBMS', 'Computer Networks', 'Operating Systems'],
    'Slot3': ['Web Development', 'Software Engineering', 'Cloud Computing'],
}

def get_conn():
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    return c

def _hash(p): return hashlib.sha256(p.encode()).hexdigest()

def init_db():
    conn = get_conn(); c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL, password TEXT NOT NULL,
        role TEXT NOT NULL CHECK(role IN ('admin','fa')),
        full_name TEXT NOT NULL, dept TEXT,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP)''')
    c.execute('''CREATE TABLE IF NOT EXISTS students (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL, roll_no TEXT UNIQUE NOT NULL,
        department TEXT NOT NULL, slot TEXT NOT NULL, subject TEXT NOT NULL,
        face_path TEXT, registered INTEGER DEFAULT 0, added_by TEXT,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP)''')
    c.execute('''CREATE TABLE IF NOT EXISTS attendance (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        student_id INTEGER NOT NULL, name TEXT NOT NULL, roll_no TEXT NOT NULL,
        department TEXT NOT NULL, slot TEXT NOT NULL, subject TEXT NOT NULL,
        date TEXT NOT NULL, time TEXT NOT NULL, status TEXT DEFAULT 'Present',
        FOREIGN KEY(student_id) REFERENCES students(id),
        UNIQUE(student_id, date, slot, subject))''')
    c.execute('''CREATE TABLE IF NOT EXISTS ip_cameras (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        label TEXT NOT NULL, department TEXT NOT NULL,
        slot TEXT NOT NULL, subject TEXT NOT NULL, url TEXT NOT NULL,
        created_at TEXT DEFAULT CURRENT_TIMESTAMP,
        UNIQUE(department, slot, subject))''')
    if not c.execute('SELECT 1 FROM users').fetchone():
        c.execute("INSERT INTO users(username,password,role,full_name) VALUES(?,?,?,?)",
                  ('admin', _hash('admin123'), 'admin', 'Administrator'))
        c.execute("INSERT INTO users(username,password,role,full_name,dept) VALUES(?,?,?,?,?)",
                  ('fa1', _hash('fa123'), 'fa', 'Faculty Assistant', 'CSE'))
        print("[DB] Default: admin/admin123  fa1/fa123")
    conn.commit(); conn.close()
    print("[DB] Ready.")

# ── Auth ──────────────────────────────────────────────────────────────────────
def verify_user(username, password):
    conn = get_conn()
    row  = conn.execute('SELECT * FROM users WHERE username=? AND password=?',
                        (username, _hash(password))).fetchone()
    conn.close()
    return dict(row) if row else None

def get_all_users():
    conn = get_conn()
    rows = conn.execute('SELECT id,username,role,full_name,dept,created_at FROM users').fetchall()
    conn.close(); return [dict(r) for r in rows]

def add_user(username, password, role, full_name, dept=''):
    conn = get_conn()
    try:
        conn.execute('INSERT INTO users(username,password,role,full_name,dept) VALUES(?,?,?,?,?)',
                     (username, _hash(password), role, full_name, dept))
        conn.commit(); return True, 'Created.'
    except sqlite3.IntegrityError: return False, 'Username exists.'
    finally: conn.close()

def delete_user(uid):
    conn = get_conn()
    conn.execute('DELETE FROM users WHERE id=?', (uid,))
    conn.commit(); conn.close()

# ── Students ──────────────────────────────────────────────────────────────────
def add_student(name, roll_no, department, slot, subject, added_by=''):
    conn = get_conn()
    try:
        conn.execute('INSERT INTO students(name,roll_no,department,slot,subject,added_by) VALUES(?,?,?,?,?,?)',
                     (name, roll_no, department, slot, subject, added_by))
        conn.commit()
        sid = conn.execute('SELECT last_insert_rowid()').fetchone()[0]
        conn.close(); return True, 'Added.', sid
    except sqlite3.IntegrityError:
        conn.close(); return False, 'Roll number already exists.', None

def get_student_by_id(sid):
    conn = get_conn()
    row  = conn.execute('SELECT * FROM students WHERE id=?', (sid,)).fetchone()
    conn.close(); return dict(row) if row else None

def update_face_path(sid, face_path):
    conn = get_conn()
    conn.execute('UPDATE students SET face_path=?, registered=1 WHERE id=?', (face_path, sid))
    conn.commit(); conn.close()

def get_all_students():
    conn = get_conn()
    rows = conn.execute('SELECT * FROM students ORDER BY department,slot,subject,name').fetchall()
    conn.close(); return [dict(r) for r in rows]

def get_students_by_class(department, slot, subject):
    conn = get_conn()
    rows = conn.execute(
        'SELECT * FROM students WHERE department=? AND slot=? AND subject=? AND registered=1',
        (department, slot, subject)).fetchall()
    conn.close(); return [dict(r) for r in rows]

def delete_student(sid):
    conn = get_conn()
    conn.execute('DELETE FROM students WHERE id=?', (sid,))
    conn.execute('DELETE FROM attendance WHERE student_id=?', (sid,))
    conn.commit(); conn.close()

# ── Attendance ────────────────────────────────────────────────────────────────
def mark_attendance(student_id, name, roll_no, department, slot, subject):
    today = datetime.now().strftime('%Y-%m-%d')
    now   = datetime.now().strftime('%H:%M:%S')
    conn  = get_conn()
    try:
        conn.execute('INSERT INTO attendance(student_id,name,roll_no,department,slot,subject,date,time) VALUES(?,?,?,?,?,?,?,?)',
                     (student_id, name, roll_no, department, slot, subject, today, now))
        conn.commit(); return True, f'Marked {name}'
    except sqlite3.IntegrityError: return False, f'{name} already marked.'
    finally: conn.close()

def delete_attendance(att_id):
    conn = get_conn()
    conn.execute('DELETE FROM attendance WHERE id=?', (att_id,))
    conn.commit(); conn.close()

def delete_attendance_bulk(department=None, slot=None, subject=None, date=None):
    conn = get_conn()
    q = 'DELETE FROM attendance WHERE 1=1'
    a = []
    if department: q += ' AND department=?'; a.append(department)
    if slot:       q += ' AND slot=?';       a.append(slot)
    if subject:    q += ' AND subject=?';    a.append(subject)
    if date:       q += ' AND date=?';       a.append(date)
    conn.execute(q, a); conn.commit(); conn.close()

def get_attendance(department=None, slot=None, subject=None, date=None):
    conn = get_conn()
    q = 'SELECT * FROM attendance WHERE 1=1'; a = []
    if department: q += ' AND department=?'; a.append(department)
    if slot:       q += ' AND slot=?';       a.append(slot)
    if subject:    q += ' AND subject=?';    a.append(subject)
    if date:       q += ' AND date=?';       a.append(date)
    q += ' ORDER BY date DESC, time DESC'
    rows = conn.execute(q, a).fetchall()
    conn.close(); return [dict(r) for r in rows]

def get_attendance_summary():
    conn = get_conn()
    rows = conn.execute(
        'SELECT department,slot,subject,date,COUNT(*) as count FROM attendance GROUP BY department,slot,subject,date ORDER BY date DESC'
    ).fetchall()
    conn.close(); return [dict(r) for r in rows]

# ── IP Cameras ────────────────────────────────────────────────────────────────
def upsert_camera(label, department, slot, subject, url):
    conn = get_conn()
    conn.execute('''INSERT INTO ip_cameras(label,department,slot,subject,url) VALUES(?,?,?,?,?)
                    ON CONFLICT(department,slot,subject) DO UPDATE SET url=excluded.url, label=excluded.label''',
                 (label, department, slot, subject, url))
    conn.commit(); conn.close()

def get_camera(department, slot, subject):
    conn = get_conn()
    row  = conn.execute('SELECT * FROM ip_cameras WHERE department=? AND slot=? AND subject=?',
                        (department, slot, subject)).fetchone()
    conn.close(); return dict(row) if row else None

def get_all_cameras():
    conn = get_conn()
    rows = conn.execute('SELECT * FROM ip_cameras ORDER BY department,slot').fetchall()
    conn.close(); return [dict(r) for r in rows]

def delete_camera(cid):
    conn = get_conn()
    conn.execute('DELETE FROM ip_cameras WHERE id=?', (cid,))
    conn.commit(); conn.close()
