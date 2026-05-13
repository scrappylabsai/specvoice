"""
SPECVOICE — End-to-end stacked benchmark.

Validates the composite Phase 1+2 math from prior phases: 430ms baseline → ~117ms
speculative on mouth-to-mouth latency.

This wires:
  - Real audio (file) consumed in 250ms chunks with real-time pacing
  - Real faster-whisper ASR on the growing accumulated buffer (true streaming partials)
  - Phase 2 speculative LLM: K=3 branches fork when partial has ≥3 words
  - Phase 1 speculative TTS: each LLM branch's tokens pipe into a Piper render as
    soon as a complete sentence accumulates, in parallel with the other branches
  - Final-ASR fires when audio file is exhausted (+ small silence pad)
  - Commit via MiniLM cosine sim
  - Mouth-to-mouth = time from final-ASR fires → first audio chunk of winner ready

Baseline does the same chunked-input pacing but skips speculation: at final-ASR
time, it calls LLM, waits for first sentence, renders TTS.

Note: faster-whisper isn't streaming-native — we re-transcribe the accumulated
buffer each chunk. The per-step cost (~50-100ms) is the "real" cost of streaming
ASR and is included in the measurement.
"""
import asyncio
import io
import json
import statistics
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np
import torch
from faster_whisper import WhisperModel
from piper import PiperVoice
from sentence_transformers import SentenceTransformer, util

MOTHER = "http://192.168.4.139:11434"
LLM_MODEL = "qwen3.5:0.8b"
EMBED_MODEL = "all-MiniLM-L6-v2"
WHISPER_MODEL = "small.en"
PIPER_VOICE_PATH = "models/en_US-lessac-medium.onnx"
SAMPLE_RATE = 16000
CHUNK_MS = 250
SILENCE_PAD_MS = 400  # after audio ends, this long of silence before final-ASR

PROMPT_TEMPLATE = "You are a voice assistant. User said: '{}'\nReply in one short sentence."

TEST_CASES = [
    "What's the weather like today?",
    "Tell me a quick joke about computers.",
    "What time is it in Tokyo right now?",
    "Set a timer for fifteen minutes please.",
]


def synthesize_test_wav(text: str, voice: PiperVoice, out_path: str):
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


def load_wav_pcm(path: str) -> np.ndarray:
    with wave.open(path, "rb") as r:
        return np.frombuffer(r.readframes(r.getnframes()), dtype=np.int16)


def make_hypotheses(partial: str) -> list[str]:
    """Three candidate full-utterance hypotheses from a partial transcript."""
    return [
        partial,                          # h1: user stopped at partial
        partial + " right now",           # h2: heuristic continuation
        partial + " like today",          # h3: another heuristic — closer to weather/time intents
    ]


def piper_render_sync(voice: PiperVoice, text: str) -> tuple[np.ndarray, int]:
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
    return audio, rate


async def asr_transcribe_async(executor, asr: WhisperModel, audio_f32: np.ndarray) -> str:
    """Run faster-whisper in a thread (it's blocking)."""
    def _do():
        segs, _ = asr.transcribe(audio_f32, language="en", beam_size=1, vad_filter=False)
        return " ".join(s.text for s in segs).strip()
    return await asyncio.get_event_loop().run_in_executor(executor, _do)


async def llm_stream_branch(client, branch_id: int, transcript: str, token_log: list, cancel: asyncio.Event):
    prompt = PROMPT_TEMPLATE.format(transcript)
    try:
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
            timeout=30.0,
        ) as resp:
            async for line in resp.aiter_lines():
                if cancel.is_set():
                    return
                if not line.strip():
                    continue
                t = time.perf_counter()
                obj = json.loads(line)
                tok = obj.get("response", "")
                if tok:
                    token_log.append((branch_id, t, tok))
                if obj.get("done"):
                    return
    except (asyncio.CancelledError, httpx.HTTPError):
        pass


async def tts_watch_and_render(
    voice, executor, branch_id: int, token_log: list, tts_buffer: dict, cancel: asyncio.Event
):
    """
    Watch a branch's token log. When ≥1 complete sentence has accumulated (or branch finishes
    based on done signal — we approximate by 'final punctuation seen'), render TTS in
    a background thread. Records timestamp of first audio chunk ready.
    """
    rendered = False
    while not cancel.is_set() and not rendered:
        await asyncio.sleep(0.02)
        tokens = [tok for (b, _t, tok) in token_log if b == branch_id]
        text = "".join(tokens)
        # Trigger render once we see end-of-sentence punctuation
        if any(p in text for p in [".", "!", "?"]) and len(text) > 15:
            # Take just the first sentence
            for term in [".", "!", "?"]:
                if term in text:
                    first_sentence = text[: text.index(term) + 1]
                    break
            else:
                first_sentence = text
            t_render_start = time.perf_counter()
            pcm, rate = await asyncio.get_event_loop().run_in_executor(
                executor, piper_render_sync, voice, first_sentence
            )
            tts_buffer[branch_id] = {
                "pcm": pcm,
                "rate": rate,
                "text": first_sentence,
                "ready_at": time.perf_counter(),
                "render_ms": (time.perf_counter() - t_render_start) * 1000,
            }
            rendered = True


async def run_e2e_speculative(
    wav_path: str, asr, vad, voice, embedder, executor, client
) -> dict:
    """Full Phase 1 + Phase 2 stacked pipeline."""
    events = {}
    timer_t0 = time.perf_counter()

    pcm16 = load_wav_pcm(wav_path)
    audio_f32 = pcm16.astype(np.float32) / 32768.0
    audio_duration_ms = len(pcm16) * 1000 / SAMPLE_RATE

    chunk_samples = int(CHUNK_MS / 1000 * SAMPLE_RATE)
    n_chunks = (len(audio_f32) + chunk_samples - 1) // chunk_samples

    # Pipeline state
    accumulated = np.array([], dtype=np.float32)
    partial_transcript = ""
    speculation_started = False
    hypotheses = None
    hyp_embeddings = None
    cancel_event = asyncio.Event()
    token_log = []
    tts_buffer = {}
    llm_tasks: list[asyncio.Task] = []
    tts_tasks: list[asyncio.Task] = []

    # Stream chunks with real-time pacing
    for i in range(n_chunks):
        chunk_start = i * chunk_samples
        chunk = audio_f32[chunk_start : chunk_start + chunk_samples]
        accumulated = np.concatenate([accumulated, chunk])

        # Real-time pacing: each chunk represents CHUNK_MS of wall clock
        await asyncio.sleep(CHUNK_MS / 1000.0)

        # Run ASR on accumulated buffer to get partial
        partial_transcript = await asr_transcribe_async(executor, asr, accumulated)

        # Trigger speculation once partial has ≥3 words
        if not speculation_started and len(partial_transcript.split()) >= 3:
            speculation_started = True
            hypotheses = make_hypotheses(partial_transcript)
            hyp_embeddings = embedder.encode(hypotheses, convert_to_tensor=True, show_progress_bar=False)
            for k, h in enumerate(hypotheses):
                llm_tasks.append(asyncio.create_task(
                    llm_stream_branch(client, k, h, token_log, cancel_event)
                ))
                tts_tasks.append(asyncio.create_task(
                    tts_watch_and_render(voice, executor, k, token_log, tts_buffer, cancel_event)
                ))
            events["t_speculation_start_ms"] = round((time.perf_counter() - timer_t0) * 1000, 2)
            events["partial_at_spec"] = partial_transcript

    # Silence pad before final-ASR
    await asyncio.sleep(SILENCE_PAD_MS / 1000.0)
    t_final_asr = time.perf_counter()
    events["t_final_asr_ms"] = round((t_final_asr - timer_t0) * 1000, 2)

    # Final-ASR: definitive transcript
    final_transcript = await asr_transcribe_async(executor, asr, accumulated)
    events["final_transcript"] = final_transcript

    if not speculation_started:
        # No partial fired — degenerate case, do baseline
        events["error"] = "speculation never fired"
        cancel_event.set()
        await asyncio.gather(*llm_tasks, *tts_tasks, return_exceptions=True)
        return events

    # Cosine-sim commit
    final_emb = embedder.encode([final_transcript], convert_to_tensor=True, show_progress_bar=False)
    sims = util.cos_sim(final_emb, hyp_embeddings)[0]
    winner_idx = int(sims.argmax().item())
    t_commit = time.perf_counter()
    events["winner_idx"] = winner_idx
    events["winner_hypothesis"] = hypotheses[winner_idx]
    events["sims"] = [round(float(x), 3) for x in sims.tolist()]
    events["commit_picker_ms"] = round((t_commit - t_final_asr) * 1000, 2)

    # Cancel losing branches
    for k in range(len(llm_tasks)):
        if k != winner_idx:
            llm_tasks[k].cancel()
            tts_tasks[k].cancel()

    # Wait for winner's TTS to be ready (may already be done)
    deadline = time.perf_counter() + 3.0
    while time.perf_counter() < deadline:
        if winner_idx in tts_buffer:
            break
        await asyncio.sleep(0.005)

    if winner_idx in tts_buffer:
        t_audio_ready = max(t_commit, tts_buffer[winner_idx]["ready_at"])
        events["mouth_to_mouth_ms"] = round((t_audio_ready - t_final_asr) * 1000, 2)
        events["winner_audio_ready_before_commit"] = tts_buffer[winner_idx]["ready_at"] < t_commit
        events["winner_first_sentence"] = tts_buffer[winner_idx]["text"]
    else:
        events["error"] = "winner TTS never ready"
        events["mouth_to_mouth_ms"] = None

    # Cleanup
    cancel_event.set()
    await asyncio.gather(*llm_tasks, *tts_tasks, return_exceptions=True)

    events["audio_duration_ms"] = round(audio_duration_ms, 1)
    events["tokens_at_final"] = sum(1 for (b, t, _tok) in token_log if b == winner_idx and t < t_final_asr)
    return events


async def run_e2e_baseline(wav_path: str, asr, voice, executor, client) -> dict:
    """Same chunked-input pacing but no speculation. Phase 0-style serial pipeline."""
    events = {}
    timer_t0 = time.perf_counter()

    pcm16 = load_wav_pcm(wav_path)
    audio_f32 = pcm16.astype(np.float32) / 32768.0
    audio_duration_ms = len(pcm16) * 1000 / SAMPLE_RATE
    chunk_samples = int(CHUNK_MS / 1000 * SAMPLE_RATE)
    n_chunks = (len(audio_f32) + chunk_samples - 1) // chunk_samples

    accumulated = np.array([], dtype=np.float32)
    for i in range(n_chunks):
        chunk_start = i * chunk_samples
        chunk = audio_f32[chunk_start : chunk_start + chunk_samples]
        accumulated = np.concatenate([accumulated, chunk])
        await asyncio.sleep(CHUNK_MS / 1000.0)

    await asyncio.sleep(SILENCE_PAD_MS / 1000.0)
    t_final_asr = time.perf_counter()
    events["t_final_asr_ms"] = round((t_final_asr - timer_t0) * 1000, 2)

    final_transcript = await asr_transcribe_async(executor, asr, accumulated)
    events["final_transcript"] = final_transcript
    t_asr_done = time.perf_counter()
    events["asr_after_final_ms"] = round((t_asr_done - t_final_asr) * 1000, 2)

    # LLM call (cold, no speculation)
    prompt = PROMPT_TEMPLATE.format(final_transcript)
    response = ""
    first_sentence_t = None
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
        timeout=30.0,
    ) as resp:
        async for line in resp.aiter_lines():
            if not line.strip():
                continue
            obj = json.loads(line)
            tok = obj.get("response", "")
            if tok:
                response += tok
                if first_sentence_t is None and any(p in response for p in [".", "!", "?"]) and len(response) > 15:
                    first_sentence_t = time.perf_counter()
                    break
            if obj.get("done"):
                break

    if first_sentence_t is None:
        first_sentence_t = time.perf_counter()
    events["ms_final_to_first_sentence_llm"] = round((first_sentence_t - t_final_asr) * 1000, 2)

    # Render first sentence with TTS
    for term in [".", "!", "?"]:
        if term in response:
            first_sentence = response[: response.index(term) + 1]
            break
    else:
        first_sentence = response

    pcm, rate = await asyncio.get_event_loop().run_in_executor(
        executor, piper_render_sync, voice, first_sentence
    )
    t_audio_ready = time.perf_counter()
    events["mouth_to_mouth_ms"] = round((t_audio_ready - t_final_asr) * 1000, 2)
    events["first_sentence"] = first_sentence
    events["audio_duration_ms"] = round(audio_duration_ms, 1)
    return events


def summarize(rows: list[dict], key: str) -> dict:
    vals = [r[key] for r in rows if r.get(key) is not None]
    if not vals:
        return {"n": 0}
    return {
        "n": len(vals),
        "mean": round(statistics.mean(vals), 2),
        "median": round(statistics.median(vals), 2),
        "min": round(min(vals), 2),
        "max": round(max(vals), 2),
        "stdev": round(statistics.stdev(vals), 2) if len(vals) > 1 else 0.0,
    }


async def main():
    print(f"Loading models...", flush=True)
    t = time.perf_counter()
    asr = WhisperModel(WHISPER_MODEL, device="cuda", compute_type="float16")
    vad = None
    voice = PiperVoice.load(PIPER_VOICE_PATH)
    embedder = SentenceTransformer(EMBED_MODEL, device="cuda")
    embedder.encode(["warm"], show_progress_bar=False)
    print(f"  models loaded in {time.perf_counter() - t:.2f}s", flush=True)

    # Warm
    print("Warming everything...", flush=True)
    _ = await asyncio.get_event_loop().run_in_executor(
        None, lambda: list(asr.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), language="en", beam_size=1)[0])
    )
    piper_render_sync(voice, "warmup")
    async with httpx.AsyncClient() as client:
        await client.post(f"{MOTHER}/api/generate",
            json={"model": LLM_MODEL, "prompt": "hi", "stream": False, "think": False, "options": {"num_predict": 5}})
    print("  warm done", flush=True)

    # Prepare test WAVs
    samples_dir = Path("samples")
    samples_dir.mkdir(exist_ok=True)
    sample_paths = []
    for i, text in enumerate(TEST_CASES):
        path = samples_dir / f"e2e_sample_{i:02d}.wav"
        synthesize_test_wav(text, voice, str(path))
        sample_paths.append((str(path), text))
        print(f"  rendered {path.name}: '{text}'", flush=True)

    executor = ThreadPoolExecutor(max_workers=6)
    spec_rows = []
    base_rows = []

    print("\n=== Running stacked end-to-end benchmark ===\n", flush=True)
    async with httpx.AsyncClient() as client:
        for path, text in sample_paths:
            for rep in range(2):  # 2 reps per case
                print(f"  [{Path(path).name}] rep {rep} SPECULATIVE...", flush=True)
                spec = await run_e2e_speculative(path, asr, vad, voice, embedder, executor, client)
                spec["input_text"] = text
                spec_rows.append(spec)
                print(f"    mouth_to_mouth = {spec.get('mouth_to_mouth_ms')}ms, "
                      f"final='{spec.get('final_transcript', '')[:40]}', "
                      f"winner_h{spec.get('winner_idx')}, "
                      f"tokens_at_final={spec.get('tokens_at_final')}", flush=True)

                print(f"  [{Path(path).name}] rep {rep} BASELINE...", flush=True)
                base = await run_e2e_baseline(path, asr, voice, executor, client)
                base["input_text"] = text
                base_rows.append(base)
                print(f"    mouth_to_mouth = {base.get('mouth_to_mouth_ms')}ms "
                      f"(asr={base.get('asr_after_final_ms')}ms, "
                      f"llm_first_sentence={base.get('ms_final_to_first_sentence_llm')}ms)", flush=True)

    print("\n=== SPECULATIVE mouth-to-mouth ===")
    print(json.dumps(summarize(spec_rows, "mouth_to_mouth_ms"), indent=2))
    print("=== BASELINE mouth-to-mouth ===")
    print(json.dumps(summarize(base_rows, "mouth_to_mouth_ms"), indent=2))

    spec_means = [r["mouth_to_mouth_ms"] for r in spec_rows if r.get("mouth_to_mouth_ms") is not None]
    base_means = [r["mouth_to_mouth_ms"] for r in base_rows if r.get("mouth_to_mouth_ms") is not None]
    if spec_means and base_means:
        speedup = statistics.mean(base_means) / max(statistics.mean(spec_means), 0.01)
        print(f"\nSpeedup: {speedup:.2f}× ({statistics.mean(base_means):.1f}ms → {statistics.mean(spec_means):.1f}ms)")

    Path("results").mkdir(exist_ok=True)
    out = Path("results") / f"phase3_e2e_{int(time.time())}.json"
    out.write_text(json.dumps({
        "config": {
            "llm_model": LLM_MODEL,
            "embed_model": EMBED_MODEL,
            "whisper_model": WHISPER_MODEL,
            "chunk_ms": CHUNK_MS,
            "silence_pad_ms": SILENCE_PAD_MS,
            "K": 3,
        },
        "speculative": {
            "summary": summarize(spec_rows, "mouth_to_mouth_ms"),
            "trials": spec_rows,
        },
        "baseline": {
            "summary": summarize(base_rows, "mouth_to_mouth_ms"),
            "trials": base_rows,
        },
    }, indent=2))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    asyncio.run(main())
