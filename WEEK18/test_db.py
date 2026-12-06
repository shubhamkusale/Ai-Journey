import os
import db

TEST_DB = "test_notes.db"

def setup_function():
    db.DB_PATH = TEST_DB
    if os.path.exists(TEST_DB):
        os.remove(TEST_DB)
    db.create_table()

def test_add_note_returns_id():
    note_id = db.add_note("buy milk")
    assert note_id == 1

def test_get_note_returns_dictionary():
    note_id = db.add_note("buy milk")
    assert db.get_note(note_id) == {"id": note_id, "text": "buy milk"}

def test_get_missing_note_returns_none():
    assert db.get_note(999) is None

def test_delete_note():
    note_id = db.add_note("buy milk")
    assert db.delete_note(note_id) is True
    assert db.get_note(note_id) is None