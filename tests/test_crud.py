import os
os.environ["DATABASE_URL"] = "sqlite:///./test.db"
from fastapi.testclient import TestClient
from app.main import app


def test_crud_roundtrip():
    with TestClient(app) as c:
        r = c.post("/api/transcriptions", json={"title": "t", "text": "namaste hello"})
        assert r.status_code == 201
        tid = r.json()["id"]
        assert c.get(f"/api/transcriptions/{tid}").json()["text"] == "namaste hello"
        assert any(x["id"] == tid for x in c.get("/api/transcriptions?q=namaste").json())
        assert c.put(f"/api/transcriptions/{tid}", json={"text": "updated"}).json()["text"] == "updated"
        assert c.delete(f"/api/transcriptions/{tid}").status_code == 204
        assert c.get(f"/api/transcriptions/{tid}").status_code == 404


def test_ws_without_key_reports_error():
    os.environ.pop("GEMINI_API_KEY", None)
    with TestClient(app) as c, c.websocket_connect("/ws/transcribe") as ws:
        assert ws.receive_json()["type"] == "error"


def test_join_chunks_adds_space_after_punctuation():
    from app.main import join_chunks
    assert join_chunks("Hello, namaste.", "मेरा नाम") == "Hello, namaste. मेरा नाम"
    assert join_chunks("हर्षिता", "नमस्ते") == "हर्षितानमस्ते"
    assert join_chunks("Hi.", " there") == "Hi. there"


def test_clean_text_falls_back_to_raw_on_error():
    import asyncio
    from app.main import clean_text

    class Boom:
        class aio:
            class models:
                @staticmethod
                async def generate_content(**kw):
                    raise RuntimeError("no network")

    text, err = asyncio.run(clean_text(Boom(), "raw text"))
    assert text == "raw text" and err


def test_clean_text_returns_model_output():
    import asyncio
    from app.main import clean_text

    class Resp:
        text = " Clean text. "

    class Ok:
        class aio:
            class models:
                @staticmethod
                async def generate_content(**kw):
                    c = kw["contents"]
                    assert "Devanagari" in c and "English (Latin) letters" in c
                    return Resp()

    text, err = asyncio.run(clean_text(Ok(), "raw"))
    assert text == "Clean text." and err is None

def test_timestamps_are_utc_tagged():
    with TestClient(app) as c:
        tid = c.post("/api/transcriptions", json={"title": "tz", "text": "x"}).json()["id"]
        created = c.get(f"/api/transcriptions/{tid}").json()["created_at"]
        assert created.endswith("Z") or created.endswith("+00:00")
        c.delete(f"/api/transcriptions/{tid}")
