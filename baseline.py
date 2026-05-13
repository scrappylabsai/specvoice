"""
SPECVOICE — Phase 0: serial baseline pipeline.

Pipeline: WAV input → Silero VAD → Faster-Whisper ASR → Ollama LLM → Piper TTS → WAV output.
Measures per-stage latency to establish baseline before adding speculation.

Input is file-driven (no live mic) for reproducible measurements.
"""
import asyncio
import io
import json
import time
import wave
from pathlib import Path

import httpx
import numpy as np
import torch
from faster_whisper import WhisperModel
from piper import PiperVoice
from silero_vad import load_silero_vad, get_speech_timestamps

MOTHER = "http://192.168.4.139:11434"
LLM_MODEL = "qwen3.5:0.8b"
WHISPER_MODEL = "small.en"
PIPER_VOICE_PATH = "models/en_US-lessac-medium.onnx"
SAMPLE_RATE = 16000


class Timer:
    def __init__(self):
        self.t0 = time.perf_counter()
        self.marks = []

    def mark(self, name):
        self.marks.append((name, time.perf_counter() - self.t0))

    def report(self):
        abs_ms = {n: round(t * 1000, 1) for n, t in self.marks}
        delta_ms = {}
        prev = 0.0
        for n, t in self.marks:
            delta_ms[n] = round((t - prev) * 1000, 1)
            prev = t
        return {
            "abs_ms": abs_ms,
            "delta_ms": delta_ms,
            "total_ms": round(self.marks[-1][1] * 1000, 1),
        }


def load_wav_as_pcm16(path: str) -> np.ndarray:
    """Load a WAV file as int16 mono at 16kHz. Resamples if needed."""
    with wave.open(path, "rb") as r:
        rate = r.getframerate()
        nch = r.getnchannels()
        sw = r.getsampwidth()
        frames = r.readframes(r.getnframes())
    assert sw == 2, f"expected 16-bit PCM, got sampwidth={sw}"
    audio = np.frombuffer(frames, dtype=np.int16)
    if nch > 1:
        audio = audio.reshape(-1, nch).mean(axis=1).astype(np.int16)
    if rate != SAMPLE_RATE:
        new_len = int(len(audio) * SAMPLE_RATE / rate)
        idx = np.linspace(0, len(audio) - 1, new_len).astype(np.int64)
        audio = audio[idx]
    return audio


def synthesize_test_wav(text: str, voice: PiperVoice, out_path: str):
    """Use Piper to render a test input WAV at 16kHz mono int16."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        voice.synthesize_wav(text, w)
    buf.seek(0)
    with wave.open(buf, "rb") as r:
        rate = r.getframerate()
        nch = r.getnchannels()
        frames = r.readframes(r.getnframes())
    audio = np.frombuffer(frames, dtype=np.int16)
    if nch > 1:
        audio = audio.reshape(-1, nch).mean(axis=1).astype(np.int16)
    if rate != SAMPLE_RATE:
        new_len = int(len(audio) * SAMPLE_RATE / rate)
        idx = np.linspace(0, len(audio) - 1, new_len).astype(np.int64)
        audio = audio[idx]
    with wave.open(out_path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(audio.tobytes())


async def run_pipeline(wav_path: str, asr: WhisperModel, vad, voice: PiperVoice) -> dict:
    timer = Timer()
    timer.mark("start")

    pcm = load_wav_as_pcm16(wav_path)
    audio_f32 = pcm.astype(np.float32) / 32768.0
    audio_duration_ms = len(pcm) * 1000 / SAMPLE_RATE
    timer.mark("audio_loaded")

    speech_ts = get_speech_timestamps(
        torch.from_numpy(audio_f32), vad, sampling_rate=SAMPLE_RATE
    )
    timer.mark("vad_done")

    segments, _info = asr.transcribe(
        audio_f32, language="en", beam_size=1, vad_filter=False
    )
    transcript = " ".join(s.text for s in segments).strip()
    timer.mark("asr_done")

    prompt = f"User said: {transcript}\nReply in one short conversational sentence."
    response_text = ""
    first_token_marked = False
    async with httpx.AsyncClient(timeout=30.0) as client:
        async with client.stream(
            "POST",
            f"{MOTHER}/api/generate",
            json={
                "model": LLM_MODEL,
                "prompt": prompt,
                "stream": True,
                "think": False,
                "options": {"num_predict": 60, "temperature": 0.7},
            },
        ) as resp:
            async for line in resp.aiter_lines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                tok = obj.get("response", "")
                if tok and not first_token_marked:
                    timer.mark("llm_first_token")
                    first_token_marked = True
                response_text += tok
                if obj.get("done"):
                    break
    timer.mark("llm_done")

    out_wav = io.BytesIO()
    with wave.open(out_wav, "wb") as w:
        voice.synthesize_wav(response_text.strip(), w)
    tts_bytes = out_wav.getvalue()
    timer.mark("tts_done")

    out_path = Path("results") / (Path(wav_path).stem + "_reply.wav")
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_bytes(tts_bytes)

    return {
        "input_wav": wav_path,
        "audio_duration_ms": round(audio_duration_ms, 1),
        "vad_segments": len(speech_ts),
        "transcript": transcript,
        "response": response_text.strip(),
        "output_wav": str(out_path),
        "timing": timer.report(),
    }


async def warm_llm():
    async with httpx.AsyncClient(timeout=60.0) as client:
        await client.post(
            f"{MOTHER}/api/generate",
            json={
                "model": LLM_MODEL,
                "prompt": "hi",
                "think": False,
                "stream": False,
                "options": {"num_predict": 5},
            },
        )


async def main():
    print("Loading models...", flush=True)
    t = time.perf_counter()
    asr = WhisperModel(WHISPER_MODEL, device="cuda", compute_type="float16")
    print(f"  faster-whisper '{WHISPER_MODEL}' loaded in {time.perf_counter() - t:.2f}s", flush=True)

    t = time.perf_counter()
    vad = load_silero_vad()
    print(f"  silero VAD loaded in {time.perf_counter() - t:.2f}s", flush=True)

    t = time.perf_counter()
    voice = PiperVoice.load(PIPER_VOICE_PATH)
    print(f"  piper voice loaded in {time.perf_counter() - t:.2f}s", flush=True)

    sample_texts = [
        "Hey, what's the weather like today?",
        "Tell me a quick joke about computers.",
        "What time is it in Tokyo right now?",
    ]
    samples_dir = Path("samples")
    samples_dir.mkdir(exist_ok=True)
    sample_paths = []
    for i, text in enumerate(sample_texts):
        path = samples_dir / f"sample_{i:02d}.wav"
        synthesize_test_wav(text, voice, str(path))
        sample_paths.append((str(path), text))
        print(f"  rendered {path.name}: '{text}'", flush=True)

    print("Warming LLM (first call loads model in Ollama)...", flush=True)
    t = time.perf_counter()
    await warm_llm()
    print(f"  warm took {time.perf_counter() - t:.2f}s", flush=True)

    print("\nWarming whisper (first inference compiles kernels)...", flush=True)
    t = time.perf_counter()
    _segs, _ = asr.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), language="en", beam_size=1)
    list(_segs)
    print(f"  warm took {time.perf_counter() - t:.2f}s", flush=True)

    print("\n=== Running pipeline ===", flush=True)
    results = []
    for path, expected in sample_paths:
        result = await run_pipeline(path, asr, vad, voice)
        result["expected"] = expected
        results.append(result)
        print(f"\n--- {Path(path).name} ---")
        print(f"  expected:   '{expected}'")
        print(f"  transcript: '{result['transcript']}'")
        print(f"  response:   '{result['response']}'")
        print(f"  audio_duration: {result['audio_duration_ms']}ms")
        for k, v in result["timing"]["delta_ms"].items():
            if k != "start":
                print(f"  Δ {k}: {v}ms")
        print(f"  TOTAL pipeline: {result['timing']['total_ms']}ms")

    Path("results").mkdir(exist_ok=True)
    out = Path("results") / f"baseline_{int(time.time())}.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\nSaved: {out}")

    print("\n=== SUMMARY ===")
    keys = ["audio_loaded", "vad_done", "asr_done", "llm_first_token", "llm_done", "tts_done"]
    for k in keys:
        vals = [r["timing"]["delta_ms"].get(k, 0) for r in results]
        mean = sum(vals) / len(vals)
        print(f"  Δ {k:<20s}  mean={mean:6.1f}ms  vals={vals}")
    totals = [r["timing"]["total_ms"] for r in results]
    print(f"  TOTAL pipeline       mean={sum(totals)/len(totals):.1f}ms  vals={totals}")


if __name__ == "__main__":
    asyncio.run(main())
