# Memory Service v3

A small notes API built with FastAPI and SQLite. Notes are stored in a real
database, so they survive restarts. This is the base "memory" layer I'm using
for my AI projects.

## Features
- Create, read, update and delete notes
- List notes with a limit
- Search notes by a word
- Input validation (1 to 500 characters) with clear error codes
- Automated tests that use a separate throwaway database

## API

| Method | Path | What it does | Success code |
| --- | --- | --- | --- |
| GET | /notes?limit=10 | list notes | 200 |
| GET | /notes/search?word=milk | notes containing a word | 200 |
| GET | /notes/{id} | one note | 200 |
| POST | /notes | create a note | 201 |
| PUT | /notes/{id} | replace a note's text | 200 |
| DELETE | /notes/{id} | delete a note | 204 |

Errors: `404` if a note does not exist, `422` if the input is invalid.

## Run it
```
python -m pip install -r requirements.txt
uvicorn main:app --reload
```
Open http://127.0.0.1:8000/docs to try every endpoint.

## Test it
```
python -m pytest
```

## How it is organised
- `main.py`: the FastAPI doors. They contain no SQL.
- `db.py`: the only file that talks to SQLite.
- `test_db.py`, `test_api.py`: tests for each layer.

## What I learned
- Why a database beats a JSON file (safe concurrent writes, fast lookups)
- Parameterised SQL (`?` placeholders) to avoid SQL injection
- Keeping data access in one layer so the database can be swapped later
- Testing with a separate database so real data is never touched

## Limits and next steps
- SQLite only, no login yet
- Search matches text, not meaning
- Next: semantic search with embeddings and Qdrant, then a `/ask` endpoint
  that answers from stored notes with citations