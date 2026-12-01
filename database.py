import sqlite3
from datetime import datetime

DB_PATH = "resume_screener.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS candidates (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            name        TEXT,
            email       TEXT,
            phone       TEXT,
            skills      TEXT,
            education   TEXT,
            score       REAL,
            job_domain  TEXT,
            filename    TEXT,
            screened_at TEXT
        )
    """)
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            job_domain  TEXT,
            job_desc    TEXT,
            total       INTEGER,
            top_score   REAL,
            avg_score   REAL,
            created_at  TEXT
        )
    """)
    conn.commit()
    conn.close()

def save_candidate(name, email, phone, skills, education, score, job_domain, filename):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO candidates (name, email, phone, skills, education, score, job_domain, filename, screened_at)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        name, email, phone,
        ", ".join(skills),
        ", ".join(education),
        score, job_domain, filename,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))
    conn.commit()
    conn.close()

def save_session(job_domain, job_desc, total, top_score, avg_score):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        INSERT INTO sessions (job_domain, job_desc, total, top_score, avg_score, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        job_domain, job_desc, total, top_score, avg_score,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))
    conn.commit()
    conn.close()

def get_all_candidates():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM candidates ORDER BY score DESC")
    rows = cursor.fetchall()
    conn.close()
    return rows

def get_all_sessions():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM sessions ORDER BY created_at DESC")
    rows = cursor.fetchall()
    conn.close()
    return rows

def search_candidates(keyword):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT * FROM candidates
        WHERE name LIKE ? OR skills LIKE ? OR job_domain LIKE ?
        ORDER BY score DESC
    """, (f"%{keyword}%", f"%{keyword}%", f"%{keyword}%"))
    rows = cursor.fetchall()
    conn.close()
    return rows

def delete_all_candidates():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("DELETE FROM candidates")
    conn.commit()
    conn.close()

def get_candidates_by_domain(domain):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        SELECT * FROM candidates
        WHERE job_domain = ?
        ORDER BY score DESC
    """, (domain,))
    rows = cursor.fetchall()
    conn.close()
    return rows

def update_candidate_score(candidate_id, new_score):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("""
        UPDATE candidates SET score = ? WHERE id = ?
    """, (new_score, candidate_id))
    conn.commit()
    conn.close()