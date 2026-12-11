import os
from fastapi.testclient import TestClient
import db
from main import app

TEST_DB = "test_api.db"
client = TestClient(app)

def setup_function():
    db.DB_PATH = TEST_DB
    if os.path.exists(TEST_DB):
        os.remove(TEST_DB)
    db.create_table()

def test_create_note_returns_201():
    r = client.post("/notes", json={"text": "buy milk"})
    assert r.status_code == 201
    assert r.json()["text"] == "buy milk"

def test_get_missing_note_returns_404():
    r = client.get("/notes/999")
    assert r.status_code == 404

def test_search_finds_note():
    client.post("/notes", json={"text": "buy milk"})
    r = client.get("/notes/search", params={"word": "milk"})
    assert r.status_code == 200
    assert len(r.json()) == 1