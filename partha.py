# ai_friend.py
"""
Simple local AI friend:
 - Records short audio from microphone with PyAudio
 - Uses Vosk for offline STT
 - Sends text to Ollama (local) via /api/chat
 - Speaks reply using pyttsx3

Requirements:
  pip install requests pyaudio pyttsx3 vosk soundfile

Before running:
 - Have Ollama installed & serve or run the model (llama3.2:1b)
 - Ensure Vosk model is downloaded and set VOSK_MODEL_PATH to it
"""

import queue
import threading
import requests
import json
import sys
import time

import soundfile as sf
import pyttsx3
import pyaudio
from vosk import Model, KaldiRecognizer

# === Config ===
OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "llama3.2:1b"   # adjust if necessary
VOSK_MODEL_PATH = r"C:\Users\srira\Desktop\partha\vosk-model-small-en-us-0.15"
 # path to a Vosk model directory (download separately)
RATE = 16000
CHUNK = 4000  # ~0.25s chunks
RECORD_SECONDS = 8  # default recording length when you press Enter

# === Init TTS ===
tts = pyttsx3.init()
tts.setProperty("rate", 170)

# === Init Vosk model ===
try:
    vosk_model = Model(VOSK_MODEL_PATH)
except Exception as e:
    print("Failed to load Vosk model. Download one from https://alphacephei.com/vosk/models and set VOSK_MODEL_PATH.")
    raise

# === Audio utilities ===
audio = pyaudio.PyAudio()

def record_audio_seconds(seconds=RECORD_SECONDS):
    """Record fixed-length audio from default mic and return bytes (WAV PCM16)."""
    stream = audio.open(format=pyaudio.paInt16, channels=1, rate=RATE,
                        input=True, frames_per_buffer=CHUNK)
    print(f"Recording for {seconds} seconds... speak now.")
    frames = []
    for _ in range(int(RATE / CHUNK * seconds)):
        data = stream.read(CHUNK, exception_on_overflow=False)
        frames.append(data)
    stream.stop_stream()
    stream.close()
    wav_data = b"".join(frames)
    return wav_data

def transcribe_vosk(pcm_bytes):
    """Run Vosk on raw PCM16 bytes; returns best text result."""
    rec = KaldiRecognizer(vosk_model, RATE)
    rec.SetWords(False)
    rec.FinalResult()  # reset
    rec.AcceptWaveform(b"")  # ensure clean start

    # feed in chunks
    offset = 0
    step = CHUNK
    text = ""
    while offset < len(pcm_bytes):
        end = min(offset + step, len(pcm_bytes))
        piece = pcm_bytes[offset:end]
        rec.AcceptWaveform(piece)
        offset = end

    final = rec.FinalResult()
    try:
        j = json.loads(final)
        text = j.get("text", "")
    except Exception:
        text = ""
    return text.strip()

# === Ollama call ===
def ask_ollama(system_prompt, conversation_messages):
    """
    conversation_messages: list of dicts like [{"role":"user","content":"..."} , ...]
    """
    payload = {
        "model": MODEL_NAME,
        "messages": conversation_messages,
        "system": system_prompt,
        "stream": False
    }
    try:
        r = requests.post(OLLAMA_URL, json=payload, timeout=60)
        r.raise_for_status()
    except Exception as e:
        print("Error calling Ollama:", e)
        return None

    data = r.json()
    # Ollama chat response format: final assistant text may be in data["choices"][0]["message"]["content"]
    # but different versions vary; handle common shapes:
    text = None
    if "choices" in data and len(data["choices"])>0:
        msg = data["choices"][0].get("message", {})
        text = msg.get("content") or data["choices"][0].get("text")
    if text is None:
        # fallback to top-level 'text' if present
        text = data.get("text")
    if not text:
        # as last resort, stringify the response
        text = json.dumps(data)[:1000]
    return text

# === Conversation loop ===
def run_conversation():
    print("=== AI Friend Ready ===")
    print("Press Enter to record your question (will record for fixed seconds). Ctrl+C to exit.")
    conversation = []
    system_prompt = "You are a friendly AI friend. Keep answers helpful and concise."

    while True:
        try:
            input("Press Enter to speak...")
            pcm = record_audio_seconds(RECORD_SECONDS)
            print("Transcribing...")
            user_text = transcribe_vosk(pcm)
            if not user_text:
                print("[No speech detected or transcription empty]")
                continue
            print("You:", user_text)

            # append to conversation and call Ollama chat
            conversation.append({"role":"user","content":user_text})
            reply = ask_ollama(system_prompt, conversation)
            if not reply:
                print("[No reply from model]")
                continue

            print("AI friend:", reply)
            conversation.append({"role":"assistant","content":reply})

            # speak the reply
            tts.say(reply)
            tts.runAndWait()

        except KeyboardInterrupt:
            print("Exiting.")
            break
        except Exception as e:
            print("Error in loop:", e)
            time.sleep(1)

if __name__ == "__main__":
    run_conversation()
