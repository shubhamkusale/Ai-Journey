import sqlite3
DB_PATH = "notes.db"

def get_connection():
    return sqlite3.connect(DB_PATH)

def row_to_note(row):
    return {"id": row[0], "text": row[1]}

def create_table():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("CREATE TABLE IF NOT EXISTS notes (id INTEGER PRIMARY KEY AUTOINCREMENT, text TEXT NOT NULL)")
    conn.commit()
    conn.close()

def add_note(text):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("INSERT INTO notes (text) VALUES (?)", (text,))
    conn.commit()
    note_id = cur.lastrowid
    conn.close()
    return note_id

def get_note(note_id):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT id, text FROM notes WHERE id = ?", (note_id,))
    row = cur.fetchone()
    conn.close()
    if row is None:
        return None
    return row_to_note(row)

def list_notes(limit):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT id, text FROM notes ORDER BY id LIMIT ?", (limit,))
    rows = cur.fetchall()
    conn.close()
    notes = []
    for row in rows:
        notes.append(row_to_note(row))
    return notes

def search_notes(word):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT id, text FROM notes WHERE text LIKE ? ORDER BY id", ("%" + word + "%",))
    rows = cur.fetchall()
    conn.close()
    notes = []
    for row in rows:
        notes.append(row_to_note(row))
    return notes

def update_note(note_id, text):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("UPDATE notes SET text = ? WHERE id = ?", (text, note_id))
    conn.commit()
    changed = cur.rowcount
    conn.close()
    return changed > 0

def delete_note(note_id):
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("DELETE FROM notes WHERE id = ?", (note_id,))
    conn.commit()
    changed = cur.rowcount
    conn.close()
    return changed > 0