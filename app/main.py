import asyncio
import json
import logging
import os
import re
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import List, Optional, Tuple
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import select
from sqlalchemy.orm import Session

from .db import SessionLocal, Transcription, get_db, init_db

log = logging.getLogger("stt")
STATIC = Path(__file__).resolve().parent.parent / "static"
MODEL = os.getenv("GEMINI_LIVE_MODEL", "gemini-3.8-live")


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_db()
    yield


app = FastAPI(title="Speech to Text", lifespan=lifespan)


# ---------- helpers ----------
def make_title(text: str, limit: int = 60) -> str:
    """Build a title without cutting a word (or a Devanagari character cluster) in half."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    cut = text[:limit]
    if text[limit] != " ":  # we are in the middle of a word: drop the partial word
        cut = cut.rsplit(" ", 1)[0] if " " in cut else cut
    return cut.rstrip(" ,;:") + "…"


# ---------- schemas ----------
class TranscriptionIn(BaseModel):
    title: str = Field("", max_length=200)
    text: str = Field("", max_length=100_000)


class TranscriptionUpdate(BaseModel):
    title: Optional[str] = Field(None, max_length=200)
    text: Optional[str] = Field(None, max_length=100_000)


class TranscriptionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)
    id: int
    title: str
    text: str
    created_at: datetime
    updated_at: datetime

    @field_validator("created_at", "updated_at")
    @classmethod
    def _assume_utc(cls, v: datetime) -> datetime:
        # SQLite drops tzinfo on read; everything is stored as UTC, so tag it so the browser shows local time
        return v.replace(tzinfo=timezone.utc) if v.tzinfo is None else v


# ---------- CRUD ----------
@app.get("/api/transcriptions", response_model=List[TranscriptionOut])
def list_transcriptions(q: Optional[str] = None, db: Session = Depends(get_db)):
    stmt = select(Transcription).order_by(Transcription.created_at.desc())
    if q:
        like = f"%{q}%"
        stmt = stmt.where(Transcription.text.ilike(like) | Transcription.title.ilike(like))
    return db.scalars(stmt).all()


@app.post("/api/transcriptions", response_model=TranscriptionOut, status_code=201)
def create_transcription(body: TranscriptionIn, db: Session = Depends(get_db)):
    row = Transcription(title=body.title, text=body.text)
    db.add(row)
    db.commit()
    return row


def _get_or_404(db: Session, tid: int) -> Transcription:
    row = db.get(Transcription, tid)
    if not row:
        raise HTTPException(404, "Transcription not found")
    return row


@app.get("/api/transcriptions/{tid}", response_model=TranscriptionOut)
def get_transcription(tid: int, db: Session = Depends(get_db)):
    return _get_or_404(db, tid)


@app.put("/api/transcriptions/{tid}", response_model=TranscriptionOut)
def update_transcription(tid: int, body: TranscriptionUpdate, db: Session = Depends(get_db)):
    row = _get_or_404(db, tid)
    if body.title is not None:
        row.title = body.title
    if body.text is not None:
        row.text = body.text
    db.commit()
    return row


@app.delete("/api/transcriptions/{tid}", status_code=204)
def delete_transcription(tid: int, db: Session = Depends(get_db)):
    db.delete(_get_or_404(db, tid))
    db.commit()


@app.get("/api/health")
def health():
    return {"ok": True, "model": MODEL, "clean_models": CLEAN_MODELS, "has_key": bool(os.getenv("GEMINI_API_KEY"))}


# ---------- real-time transcription ----------
SENTENCE_END = tuple(".?!,;:\u0964")  # includes the Hindi danda


def join_chunks(prev: str, new: str) -> str:
    """Append a transcript chunk. Chunks carry their own spacing, but sometimes a new
    sentence arrives glued to the previous punctuation ("namaste.hello"): add a space then."""
    if prev and new and prev.endswith(SENTENCE_END) and not new[0].isspace():
        return prev + " " + new
    return prev + new


def _live_config():
    from google.genai import types

    # gemini-3.8-live replies with audio; we only want the transcript of what the user says,
    # so we enable input transcription and tell the model to stay silent.
    return types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        input_audio_transcription=types.AudioTranscriptionConfig(),
        system_instruction="You are a silent transcriber. Never answer or speak. Do nothing except listen.",
    )


# Primary clean-up model first, then fallbacks (comma separated in .env if you want to change them).
CLEAN_MODELS = [
    m.strip()
    for m in (
        os.getenv("GEMINI_CLEAN_MODEL", "gemini-3.5-flash-lite")
        + ","
        + os.getenv("GEMINI_CLEAN_FALLBACKS", "gemini-3.8-flash")
    ).split(",")
    if m.strip()
]

CLEAN_SYSTEM = """You are a transcript editor for Hindi-English (Hinglish) speech. You only fix script, spacing and \
punctuation. You never translate, summarise, explain, answer or add anything. Output ONLY the cleaned text."""

CLEAN_PROMPT = """Below is a raw automatic speech transcript from a speaker who speaks Hindi and English, often mixed \
inside one sentence. The raw text may lack punctuation, have words glued together, and may write words in the wrong \
script.

Rewrite it so it is clean and easy to read, following these rules strictly:
1. Every HINDI word must be written in Hindi (Devanagari) script, EVEN IF the raw text shows it in English letters. \
Examples: 'mera naam' -> मेरा नाम, 'rehti hoon' -> रहती हूं, 'ke roop mein' -> के रूप में, 'kaam kar rahi hoon' -> \
काम कर रही हूं, 'final year mein' -> final year में, 'naya task' -> नया task, 'apna kaam' -> अपना काम.
2. Every ENGLISH word or term must be written in English (Latin) letters, EVEN IF the raw text shows it in \
Devanagari. Examples: कंप्यूटर साइंस इंजीनियरिंग -> Computer Science engineering, इंटर्न -> intern, कंपनी -> company, \
सॉफ्टवेयर -> software, बेस्ड -> based, डेवलप -> develop, फ्रंट-एंड -> Front-end, रिएक्ट -> React.
3. Names of people and places are written in English (Latin) letters, the usual English way (Harshita, Bangalore, \
Mumbai), even inside a Hindi sentence.
4. Add punctuation and sentence breaks: use '।' to end Hindi sentences and '.' or '?' for English ones. Capitalise \
English sentence starts and proper nouns. Fix spacing between glued words.
5. Keep the speaker's words and meaning exactly. Never translate Hindi into English or English into Hindi.
6. The raw text can contain mis-heard words. If a Devanagari word is clearly an English word or number that was \
mis-transcribed, restore the English word from context (e.g. 'मुझे श्री प्रोजेक्ट' -> 'मुझे three project', \
'टू टेक्निकल राउंड्स' -> 'two technical rounds', 'वन कोडिंग असेसमेंट' -> 'one coding assessment'). Numbers and times \
use digits or English words (10:30 a.m., 15th December, three, two).
{extra}
Example input:
hello mera naam हर्षिता hai main कंप्यूटर साइंस की student hoon abhi main ek company mein R&D intern ke roop mein kaam kar rahi hoon
Example output:
Hello, मेरा नाम Harshita है। मैं Computer Science की student हूं। अभी मैं एक company में R&D intern के रूप में काम कर रही हूं।

Raw transcript:
{text}"""

# Romanised-Hindi words that must never survive the clean-up (they are not English words).
ROMAN_HINDI = set("""
mera meri mere naam hai hain hoon hoo mein rehti rehta rahti rahta rahi raha rahe roop abhi kaam aur nahi nahin
kya kyun kyon kyunki hum tum aap bahut accha acha achha lekin toh yeh woh karna karti karta karte karo kar kal aaj
mujhe tumhe humein unhe usko isko naya nayi naye kuch kaise bata batao sakte sakta sakti kiya kiye liya gaya gayi
wala wali apna apni apne phir bhi sirf matlab theek zyada ghar kaun kitna kitni chahiye padhna jaana jana aana
dekhna bolna samajh haan saath baad pehle agar jaise kisi koi subah shaam raat yahan wahan hota hoti hote hoga
hogi tha thi ab jab tab uske iska iske uska unka isliye kyonki shuru khatam pura poora dobara hamesha kabhi
abhi tak liye mujhko tumko hamara hamare tumhara aapka aapke aapko
""".split())
# very short words: only counted when at least two of them appear
ROMAN_WEAK = {"ke", "ki", "ka", "ko", "se", "ne", "par", "pe"}
_WORD = re.compile(r"[A-Za-z']+")
_DEVA = re.compile(r"[\u0900-\u097F]+")

# English words that models like to write in Devanagari. Finding one in the output means a script mistake.
DEVA_ENGLISH = set("""
इंटरव्यू इंटरव्यूज मीटिंग टाइम मॉर्निंग मोर्निंग प्रोजेक्ट प्रोजेक्ट्स कंप्लीट कम्प्लीट टेक्निकल राउंड राउंड्स राउंड्स
असेसमेंट क्लियर कोडिंग वन टू थ्री श्री फोर फाइव ऑफिस कॉलेज कंपनी कम्पनी इंटर्न इंटर्नशिप सॉफ्टवेयर कंप्यूटर साइंस
इंजीनियरिंग इंजीनियर प्रोग्रामिंग लैंग्वेज वेब डेवलपमेंट इंटरेस्टिंग इंटरेस्ट फ्रंट एंड बैक टेस्टिंग प्लेसमेंट
प्रिपरेशन एप्टीट्यूड एप्टिट्यूड प्रैक्टिस ईवनिंग पाइथन पायथन जावा इयर फाइनल स्टूडेंट टीम मैनेजर एप्लिकेशन डेटाबेस
रिज्यूमे जॉब एक्सपीरियंस स्किल्स स्किल इंटरव्यू असाइनमेंट डिप्लॉय डिप्लॉयमेंट गिटहब कोड रिपॉजिटरी
बेस्ड बेसड बेस्ट डेवलप डेवलपर डेवलप्ड डेवलपिंग फ्रंटएंड बैकएंड फ्रंट-एंड बैक-एंड रिएक्ट रिऐक्ट एपीआई आर्किटेक्चर रेस्ट
सर्वर क्लाइंट डेटा सिस्टम ऐप एप वेबसाइट वेबसाइट्स फीचर फीचर्स बग बग्स फिक्स टेस्ट टूल टूल्स फ्रेमवर्क लाइब्रेरी
मॉड्यूल कंपोनेंट कम्पोनेंट इंटीग्रेशन इंटीग्रेट इम्प्लीमेंट इम्प्लीमेंटेशन ऑप्टिमाइज परफॉर्मेंस सिक्योरिटी ऑथेंटिकेशन
लॉगिन डैशबोर्ड डिज़ाइन डिजाइन यूज़र यूजर कस्टमर क्लाउड नेटवर्क मोबाइल लैपटॉप बजट बैटरी बैकअप स्टार्ट स्टॉप
ऑप्शन सजेस्ट रिव्यू रिपोर्ट मीटिंग्स शेड्यूल डेडलाइन टास्क टास्क्स अपडेट अपडेट्स चेक कन्फर्म कंफर्म ओके प्रॉब्लम
सॉल्यूशन इश्यू इश्यूज़ सपोर्ट सर्विस सर्विसेज़ प्लान टार्गेट गोल रिज़ल्ट रिजल्ट सेशन कनेक्शन इंटरनेट वाईफाई
""".split())


def find_issues(text: str):
    """Return ([romanised Hindi words found], [english words written in Devanagari])."""
    words = [w.lower() for w in _WORD.findall(text)]
    strong = sorted({w for w in words if w in ROMAN_HINDI})
    weak = [w for w in words if w in ROMAN_WEAK]
    roman = strong if (strong or len(weak) >= 2) else []
    if not strong and len(weak) >= 2:
        roman = sorted(set(weak))
    deva = sorted({w for w in _DEVA.findall(text) if w in DEVA_ENGLISH})
    return roman, deva


def _strict_extra(roman: list, deva: list) -> str:
    msg = "\nIMPORTANT: your previous attempt had script mistakes. Fix them:\n"
    if roman:
        msg += (
            "- These Hindi words are still in English letters: " + ", ".join(roman) + ". Write EVERY Hindi word in "
            "Devanagari (e.g. kaam -> काम, naya -> नया). Only real English words and names may stay in Latin letters.\n"
        )
    if deva:
        msg += (
            "- These English words were written in Devanagari: " + ", ".join(deva) + ". Write each one in English "
            "(Latin) letters, restoring the original English word from context.\n"
        )
    return msg


def has_devanagari(text: str) -> bool:
    return bool(_DEVA.search(text))


async def _run_clean(client, model: str, text: str, extra: str = "") -> str:
    from google.genai import types

    resp = await asyncio.wait_for(
        client.aio.models.generate_content(
            model=model,
            contents=CLEAN_PROMPT.format(text=text, extra=extra),
            config=types.GenerateContentConfig(system_instruction=CLEAN_SYSTEM, temperature=0),
        ),
        timeout=25,
    )
    return (resp.text or "").strip()


async def clean_text(client, text: str) -> Tuple[str, Optional[str]]:
    """Tidy the transcript with a regular Gemini model, then verify the scripts and retry up to twice.
    Returns (text, warning). On total failure returns the raw text and an error message."""
    global _good_model
    last_err: Optional[str] = None
    best = None
    for model in _models():
        try:
            out = await _run_clean(client, model, text)
            if not out:
                raise ValueError("empty response")
            for attempt in (1, 2):  # verify: fix leftover script mistakes on the already-cleaned text
                roman, deva = find_issues(out)
                if not roman and not deva:
                    break
                log.warning("%s script issues (roman=%s, deva_english=%s), retry %d", model, roman, deva, attempt)
                retry = await _run_clean(client, model, out, _strict_extra(roman, deva))
                if retry:
                    out = retry
            if len(out) > max(40, len(text) * 3) or len(out) < len(text) * 0.3:
                raise ValueError("result length looks wrong")
            best = out
            _good_model = model
            roman, _ = find_issues(out)
            return out, ("some Hindi words stayed in English letters" if roman else None)
        except Exception as e:
            last_err = f"{model}: {e}"
            log.exception("clean-up with %s failed", model)
    if best:
        return best, last_err
    return text, last_err or "clean-up failed"


@app.post("/api/transcriptions/{tid}/clean", response_model=TranscriptionOut)
async def reclean_transcription(tid: int, db: Session = Depends(get_db)):
    """Re-run the clean-up on a saved entry (used by the Re-clean button)."""
    row = _get_or_404(db, tid)
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(500, "GEMINI_API_KEY is not set on the server")
    from google import genai

    cleaned, err = await clean_text(genai.Client(api_key=api_key), row.text)
    if cleaned == row.text and err:
        raise HTTPException(502, err)
    row.text = cleaned
    row.title = make_title(cleaned)
    db.commit()
    return row


LIVE_PROMPT = """You convert a short live speech-transcript segment from a Hindi-English (Hinglish) speaker.
Rules:
- Hindi words -> Devanagari (mera naam -> मेरा नाम, kal jana hai -> कल जाना है).
- English words -> English (Latin) letters, even if written in Devanagari (ऑफिस -> office, बेस्ड -> based, डेवलप -> develop).
- Names of people and places -> Latin letters (Harshita, Bangalore).
- Keep the words and meaning exactly. Never translate, answer or add anything.
- Fix spacing, add light punctuation (। for Hindi, . or ? for English). The segment may be cut off mid-sentence, \
so do not force an ending.
- If a Devanagari word is clearly a mis-heard English word or number, restore it from context (श्री project -> three project).
Output ONLY the converted segment.

Text that is already converted (context only, do NOT repeat it):
{context}

Segment to convert:
{segment}"""


_good_model: Optional[str] = None  # the first clean-up model that actually worked; tried first from then on


def _models() -> List[str]:
    if _good_model and _good_model in CLEAN_MODELS:
        return [_good_model] + [m for m in CLEAN_MODELS if m != _good_model]
    return list(CLEAN_MODELS)


async def live_convert(client, context: str, segment: str) -> Tuple[Optional[str], Optional[str]]:
    """Fast conversion used while the user is still speaking. Tries every clean-up model in turn.
    Returns (converted_text, None) or (None, error_message)."""
    global _good_model
    from google.genai import types

    last_err: Optional[str] = None
    for model in _models():
        try:
            resp = await asyncio.wait_for(
                client.aio.models.generate_content(
                    model=model,
                    contents=LIVE_PROMPT.format(context=context or "(nothing yet)", segment=segment),
                    config=types.GenerateContentConfig(temperature=0),
                ),
                timeout=8,
            )
            out = (resp.text or "").strip()
            if not out:
                raise ValueError("empty response")
            if len(out) > max(40, len(segment) * 3):
                raise ValueError("result length looks wrong")
            _good_model = model
            return out, None
        except Exception as e:
            last_err = f"{model}: {e}"
            log.warning("live conversion with %s failed: %s", model, e)
    return None, last_err


@app.websocket("/ws/transcribe")
async def transcribe(ws: WebSocket):
    """Browser sends raw PCM16 mono 16 kHz binary frames; a text frame {"type":"stop"} ends the session.
    Server sends JSON: {type: interim|final|saved|clean|status|error, ...}. The Gemini key never leaves the server.

    The browser connection is decoupled from the Gemini connection: if Gemini drops mid-speech we reconnect
    and keep going, buffering audio meanwhile, so the recording does not stop by itself."""
    await ws.accept()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        await ws.send_json({"type": "error", "message": "GEMINI_API_KEY is not set on the server"})
        await ws.close()
        return

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    finals: List[str] = []
    audio_q: asyncio.Queue = asyncio.Queue()  # bytes from the browser; None = browser asked to stop
    stop_requested = asyncio.Event()
    new_chunk = asyncio.Event()
    live = {"converted": "", "done": 0, "warned": False}  # converted text so far, and how many raw chunks it covers
    MAX_RECONNECTS = 8

    async def safe_send(payload: dict) -> bool:
        try:
            await ws.send_json(payload)
            return True
        except Exception:
            return False

    async def read_browser():
        """Read audio / stop messages from the browser and queue them."""
        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break
                if msg.get("bytes"):
                    audio_q.put_nowait(msg["bytes"])
                elif msg.get("text"):
                    try:
                        if json.loads(msg["text"]).get("type") == "stop":
                            break
                    except ValueError:
                        pass
        except Exception:
            log.exception("browser reader failed")
        finally:
            stop_requested.set()
            audio_q.put_nowait(None)

    async def send_audio(session):
        """Forward queued audio to the current Gemini session. Returns when the browser has stopped."""
        while True:
            data = await audio_q.get()
            if data is None:
                try:
                    await session.send_realtime_input(audio_stream_end=True)
                except Exception:
                    pass
                return
            await session.send_realtime_input(audio=types.Blob(data=data, mime_type="audio/pcm;rate=16000"))

    async def recv(session):
        """Collect transcript chunks from the current Gemini session. Raises if the session dies."""
        empty = 0
        while True:  # receive() ends after each model turn, so loop for the whole session
            got = False
            async for resp in session.receive():
                got = True
                sc = resp.server_content
                if not sc:
                    continue
                interim = getattr(sc, "interim_input_transcription", None)
                if interim and interim.text:
                    await safe_send({"type": "interim", "text": interim.text})
                if sc.input_transcription and sc.input_transcription.text:
                    # chunks carry their own spacing, so keep them as-is
                    finals.append(sc.input_transcription.text)
                    await safe_send({"type": "final", "text": sc.input_transcription.text})
                    new_chunk.set()
            if got:
                empty = 0
            else:  # a closed session returns immediately; don't spin forever
                empty += 1
                if empty > 20:
                    raise ConnectionError("Gemini session closed")
                await asyncio.sleep(0.1)

    async def live_clean_worker():
        """While the user speaks: after every short pause, convert the new words to the right scripts."""
        while True:
            await new_chunk.wait()
            await asyncio.sleep(0.3)  # debounce: let a few more chunks arrive
            new_chunk.clear()
            n = len(finals)
            seg = ""
            for c in finals[live["done"]:n]:
                seg = join_chunks(seg, c)
            seg = seg.strip()
            if not seg:
                live["done"] = n
                continue
            out, err = await live_convert(client, live["converted"][-300:], seg)
            if out is None:
                if err and not live["warned"]:
                    live["warned"] = True
                    if not await safe_send({"type": "live_error", "message": err}):
                        return
                continue  # keep the raw tail; the next chunk triggers another try
            live["converted"] = (live["converted"] + " " + out).strip() if live["converted"] else out
            live["done"] = n
            if not await safe_send({"type": "live_clean", "text": live["converted"], "done": n}):
                return

    reader_task = asyncio.create_task(read_browser())
    live_task = asyncio.create_task(live_clean_worker())

    finished = False
    reconnects = 0
    first_connect = True
    try:
        while not finished:
            started = time.monotonic()
            try:
                async with client.aio.live.connect(model=MODEL, config=_live_config()) as session:
                    await safe_send({"type": "ready"} if first_connect else {"type": "status", "text": "Reconnected"})
                    first_connect = False
                    sender = asyncio.create_task(send_audio(session))
                    receiver = asyncio.create_task(recv(session))
                    done, _ = await asyncio.wait({sender, receiver}, return_when=asyncio.FIRST_COMPLETED)

                    if sender in done and not sender.cancelled() and sender.exception() is None:
                        # the browser stopped normally: give Gemini a moment to flush the last words
                        finished = True
                        try:
                            await asyncio.wait_for(asyncio.shield(receiver), timeout=1.5)
                        except Exception:
                            pass
                        receiver.cancel()
                        await asyncio.gather(sender, receiver, return_exceptions=True)
                    else:
                        # Gemini dropped the session while the user is still talking
                        for t in (sender, receiver):
                            t.cancel()
                        results = await asyncio.gather(sender, receiver, return_exceptions=True)
                        err = next((r for r in results if isinstance(r, Exception)), None)
                        raise err or ConnectionError("Gemini session ended")
            except WebSocketDisconnect:
                break
            except Exception as e:
                log.exception("Gemini live session failed: %r", e)
                if stop_requested.is_set():
                    break  # user already pressed Stop; just save what we have
                if time.monotonic() - started > 20:
                    reconnects = 0  # it ran for a while, so this is a fresh problem
                reconnects += 1
                if reconnects > MAX_RECONNECTS:
                    await safe_send({"type": "error", "message": f"Lost connection to the speech service: {e}"})
                    break
                await safe_send({"type": "status", "text": "Connection hiccup, reconnecting…"})
                await asyncio.sleep(min(0.5 * reconnects, 3))
    finally:
        live_task.cancel()
        reader_task.cancel()

    full = ""
    for chunk in finals:
        full = join_chunks(full, chunk)
    full = full.strip()
    log.info("session ended: %d chunks, %d chars", len(finals), len(full))
    if full:
        # 1) save the raw text straight away so it is never lost
        with SessionLocal() as db:
            row = Transcription(title=make_title(full), text=full)
            db.add(row)
            db.commit()
            row_id = row.id
        await safe_send({"type": "saved", "id": row_id})
        await safe_send({"type": "status", "text": "Saved. Cleaning up the text…"})
        # 2) fix scripts / punctuation and update the same row
        cleaned, err = await clean_text(client, full)
        if cleaned != full:
            with SessionLocal() as db:
                row = db.get(Transcription, row_id)
                if row:
                    row.text = cleaned
                    row.title = make_title(cleaned)
                    db.commit()
        await safe_send({"type": "clean", "text": cleaned, "id": row_id, "warning": err})
    else:
        await safe_send({"type": "empty"})
    try:
        await ws.close()
    except Exception:
        pass


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")