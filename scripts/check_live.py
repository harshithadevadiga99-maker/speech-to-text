"""Tries Gemini Live model names with your key and prints which ones connect.
Run from the project folder (venv active):  python scripts/check_live.py
"""
import asyncio, os
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
key = os.getenv("GEMINI_API_KEY")
print("Key loaded:", bool(key), "| .env model setting:", os.getenv("GEMINI_LIVE_MODEL"))
client = genai.Client(api_key=key)

CANDIDATES = [
    "gemini-3.8-live",
    "gemini-3.1-flash-live-preview",
    "gemini-3.5-transcribe-live",
    "gemini-live-2.5-flash-preview",
    "gemini-2.5-flash-native-audio-preview-12-2025",
    "gemini-2.5-flash-native-audio-latest",
]

async def try_model(name):
    cfg = types.LiveConnectConfig(
        response_modalities=["AUDIO"],
        input_audio_transcription=types.AudioTranscriptionConfig(),
    )
    try:
        async with client.aio.live.connect(model=name, config=cfg):
            return "OK - connected"
    except Exception as e:
        return "FAILED - " + str(e)[:150]

async def main():
    for m in CANDIDATES:
        print(f"{m:50s} {await try_model(m)}")

asyncio.run(main())
