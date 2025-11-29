# pip installs (if needed):
# pip install faster-whisper sounddevice

import sounddevice as sd
import numpy as np
from faster_whisper import WhisperModel
import threading
from queue import Queue
import time

SUPPORTED_LANGS = {
    # Indic + English (extend as needed)
    "as": "Assamese", "bn": "Bengali", "gu": "Gujarati", "hi": "Hindi",
    "kn": "Kannada", "ml": "Malayalam", "mr": "Marathi", "ne": "Nepali",
    "or": "Odia", "pa": "Punjabi", "sa": "Sanskrit", "si": "Sinhala",
    "ta": "Tamil", "te": "Telugu", "ur": "Urdu",
    "en": "English"
}

def choose_language():
    codes = sorted(SUPPORTED_LANGS.keys())
    print(f"\nAvailable languages: {len(codes)}")
    print("0) Auto-detect")
    for i, c in enumerate(codes, 1):
        print(f"{i}) {SUPPORTED_LANGS[c]} [{c}]")
    sel = input("Select option: ").strip()
    if sel == "0":
        return None  # auto-detect
    try:
        idx = int(sel) - 1
        if 0 <= idx < len(codes):
            return codes[idx]
    except:
        pass
    print("Invalid choice, defaulting to Auto-detect")
    return None

class RealtimeSpeakerTranscriber:
    def __init__(self, model_size="small", language=None,
                 sample_rate=16000, block_ms=300, chunk_seconds=2.0,
                 overlap_seconds=0.5, compute_type="int8"):
        """
        language: ISO code or None for auto-detect
        compute_type: 'int8' for CPU speed or 'float32' for max stability
        """
        self.model = WhisperModel(
            model_size,
            device="cpu",
            compute_type=compute_type
        )
        self.language = language
        self.sample_rate = sample_rate
        self.blocksize = int(sample_rate * (block_ms / 1000.0))
        self.audio_queue = Queue(maxsize=20)
        self.is_running = False
        self.win_samples = int(sample_rate * chunk_seconds)
        self.keep_samples = int(sample_rate * overlap_seconds)

    def audio_callback(self, indata, frames, time_info, status):
        if status:
            print(f"[Audio] {status}")
        try:
            self.audio_queue.put_nowait(indata[:, 0].copy())
        except:
            pass

    def transcription_worker(self):
        buf = np.array([], dtype=np.float32)
        while self.is_running:
            try:
                chunk = self.audio_queue.get(timeout=1)
                buf = np.concatenate([buf, chunk.astype(np.float32)])
                if buf.size >= self.win_samples:
                    segments, _ = self.model.transcribe(
                        buf,
                        language=self.language,          # None => auto-detect; code => native transcription
                        task="transcribe",               # ensure native-language output
                        beam_size=3,                     # balanced accuracy/latency
                        best_of=1,
                        temperature=0.0,
                        vad_filter=True,                 # skip silence for faster, cleaner output
                        vad_parameters={"min_silence_duration_ms": 200},
                        condition_on_previous_text=True
                    )
                    text = " ".join(s.text for s in segments) if segments else ""
                    if text.strip():
                        print(text, flush=True)
                    buf = buf[-self.keep_samples:]
            except:
                continue

    def start_listening(self, device_index=None):
        self.is_running = True
        threading.Thread(target=self.transcription_worker, daemon=True).start()
        lang_label = self.language if self.language else "auto"
        print(f"Listening (lang={lang_label}, model=small, int8)... Press Ctrl+C to stop.")
        try:
            with sd.InputStream(
                device=device_index,
                channels=1,
                samplerate=self.sample_rate,
                callback=self.audio_callback,
                blocksize=self.blocksize
            ):
                while self.is_running:
                    sd.sleep(100)
        except KeyboardInterrupt:
            self.is_running = False
            print("Stopped.")

if __name__ == "__main__":
    lang = choose_language()
    transcriber = RealtimeSpeakerTranscriber(
        model_size="small",     # better accuracy than 'base' with modest CPU cost
        language=lang,          # None => auto-detect; code => native captions
        compute_type="int8",    # CPU speed; use "float32" if you prefer stability
        block_ms=200,           # smaller blocks => lower latency
        chunk_seconds=1.8,      # shorter window => faster flush
        overlap_seconds=0.5
    )
    transcriber.start_listening()
