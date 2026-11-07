from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import db

app = FastAPI()
db.create_table()

class NoteIn(BaseModel):
    text: str = Field(min_length=1, max_length=500)

class Note(BaseModel):
    id: int
    text: str

@app.get("/notes", response_model=list[Note])
def list_notes(limit: int = 10):
    return db.list_notes(limit)

@app.get("/notes/search", response_model=list[Note])
def search_notes(word: str):
    return db.search_notes(word)

@app.get("/notes/{note_id}", response_model=Note)
def get_note(note_id: int):
    note = db.get_note(note_id)
    if note is None:
        raise HTTPException(status_code=404, detail="Note not found")
    return note

@app.post("/notes", response_model=Note, status_code=201)
def create_note(body: NoteIn):
    note_id = db.add_note(body.text)
    return {"id": note_id, "text": body.text}

@app.put("/notes/{note_id}", response_model=Note)
def replace_note(note_id: int, body: NoteIn):
    found = db.update_note(note_id, body.text)
    if not found:
        raise HTTPException(status_code=404, detail="Note not found")
    return {"id": note_id, "text": body.text}

@app.delete("/notes/{note_id}", status_code=204)
def delete_note(note_id: int):
    found = db.delete_note(note_id)
    if not found:
        raise HTTPException(status_code=404, detail="Note not found")