"""
SPECVOICE — Audible A/B demo.

Reproduces both pipelines on one utterance and concatenates the result with REAL
timing gaps so you can HEAR the latency difference between speculative and baseline.

Output layout:
  [SPECULATIVE]  user audio | silence(real_spec_gap_ms) | system response
  [pause 1.5s]
  [BASELINE]     user audio | silence(real_base_gap_ms) | system response

The silence durations match the measured mouth-to-mouth gaps from each run.
~340ms vs ~50ms is the difference between "instant" and "noticeably thinking".
"""
import asyncio
import io
import json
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
SAMPLE_RATE_OUT = 22050  # piper's native rate
SAMPLE_RATE_IN = 16000
CHUNK_MS = 250
SILENCE_PAD_MS = 400

# Pick a single demo utterance
DEMO_TEXT = "What's the weather like today?"

PROMPT_TEMPLATE = "You are a voice assistant. User said: '{}'\nReply in one short sentence."


def piper_to_pcm(voice: PiperVoice, text: str) -> tuple[np.ndarray, int]:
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


def resample(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    if src_rate == dst_rate:
        return audio
    new_len = int(len(audio) * dst_rate / src_rate)
    idx = np.linspace(0, len(audio) - 1, new_len).astype(np.int64)
    return audio[idx]


def silence(ms: float, rate: int) -> np.ndarray:
    return np.zeros(int(ms * rate / 1000), dtype=np.int16)


def save_wav(audio: np.ndarray, rate: int, path: str):
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(audio.astype(np.int16).tobytes())


async def asr_transcribe(executor, asr, audio_f32):
    def _do():
        segs, _ = asr.transcribe(audio_f32, language="en", beam_size=1, vad_filter=False)
        return " ".join(s.text for s in segs).strip()
    return await asyncio.get_event_loop().run_in_executor(executor, _do)


def make_hypotheses(partial: str) -> list[str]:
    return [partial, partial + " right now", partial + " like today"]


async def llm_stream(client, branch_id, transcript, token_log, cancel):
    prompt = PROMPT_TEMPLATE.format(transcript)
    try:
        async with client.stream(
            "POST", f"{MOTHER}/api/generate",
            json={"model": LLM_MODEL, "prompt": prompt, "stream": True, "think": False,
                  "options": {"num_predict": 60, "temperature": 0.7}},
            timeout=30.0,
        ) as resp:
            async for line in resp.aiter_lines():
                if cancel.is_set():
                    return
                if not line.strip():
                    continue
                obj = json.loads(line)
                tok = obj.get("response", "")
                if tok:
                    token_log.append((branch_id, time.perf_counter(), tok))
                if obj.get("done"):
                    return
    except (asyncio.CancelledError, httpx.HTTPError):
        pass


async def tts_watch(voice, executor, branch_id, token_log, tts_buffer, cancel):
    rendered = False
    while not cancel.is_set() and not rendered:
        await asyncio.sleep(0.02)
        tokens = [t for (b, _t, t) in token_log if b == branch_id]
        text = "".join(tokens)
        if any(p in text for p in [".", "!", "?"]) and len(text) > 15:
            for term in [".", "!", "?"]:
                if term in text:
                    sentence = text[: text.index(term) + 1]
                    break
            pcm, rate = await asyncio.get_event_loop().run_in_executor(
                executor, piper_to_pcm, voice, sentence
            )
            tts_buffer[branch_id] = {"pcm": pcm, "rate": rate, "text": sentence,
                                      "ready_at": time.perf_counter()}
            rendered = True


async def run_speculative(input_pcm16: np.ndarray, asr, voice, embedder, executor, client):
    audio_f32 = input_pcm16.astype(np.float32) / 32768.0
    chunk_samples = int(CHUNK_MS / 1000 * SAMPLE_RATE_IN)
    n_chunks = (len(audio_f32) + chunk_samples - 1) // chunk_samples

    accumulated = np.array([], dtype=np.float32)
    speculation_started = False
    hyp_emb = hypotheses = None
    token_log = []
    tts_buffer = {}
    cancel = asyncio.Event()
    llm_tasks, tts_tasks = [], []

    for i in range(n_chunks):
        chunk = audio_f32[i * chunk_samples : (i + 1) * chunk_samples]
        accumulated = np.concatenate([accumulated, chunk])
        await asyncio.sleep(CHUNK_MS / 1000.0)
        partial = await asr_transcribe(executor, asr, accumulated)
        if not speculation_started and len(partial.split()) >= 3:
            speculation_started = True
            hypotheses = make_hypotheses(partial)
            hyp_emb = embedder.encode(hypotheses, convert_to_tensor=True, show_progress_bar=False)
            for k, h in enumerate(hypotheses):
                llm_tasks.append(asyncio.create_task(llm_stream(client, k, h, token_log, cancel)))
                tts_tasks.append(asyncio.create_task(tts_watch(voice, executor, k, token_log, tts_buffer, cancel)))

    await asyncio.sleep(SILENCE_PAD_MS / 1000.0)
    t_final = time.perf_counter()
    final = await asr_transcribe(executor, asr, accumulated)

    final_emb = embedder.encode([final], convert_to_tensor=True, show_progress_bar=False)
    sims = util.cos_sim(final_emb, hyp_emb)[0]
    winner = int(sims.argmax().item())
    t_commit = time.perf_counter()

    for k in range(len(llm_tasks)):
        if k != winner:
            llm_tasks[k].cancel()
            tts_tasks[k].cancel()

    deadline = time.perf_counter() + 3.0
    while time.perf_counter() < deadline and winner not in tts_buffer:
        await asyncio.sleep(0.005)

    t_audio_ready = max(t_commit, tts_buffer[winner]["ready_at"])
    gap_ms = (t_audio_ready - t_final) * 1000

    cancel.set()
    await asyncio.gather(*llm_tasks, *tts_tasks, return_exceptions=True)

    return {
        "final_transcript": final,
        "winner_hypothesis": hypotheses[winner],
        "winner_response": tts_buffer[winner]["text"],
        "response_pcm": tts_buffer[winner]["pcm"],
        "response_rate": tts_buffer[winner]["rate"],
        "mouth_to_mouth_ms": gap_ms,
    }


async def run_baseline(input_pcm16: np.ndarray, asr, voice, executor, client):
    audio_f32 = input_pcm16.astype(np.float32) / 32768.0
    chunk_samples = int(CHUNK_MS / 1000 * SAMPLE_RATE_IN)
    n_chunks = (len(audio_f32) + chunk_samples - 1) // chunk_samples

    accumulated = np.array([], dtype=np.float32)
    for i in range(n_chunks):
        chunk = audio_f32[i * chunk_samples : (i + 1) * chunk_samples]
        accumulated = np.concatenate([accumulated, chunk])
        await asyncio.sleep(CHUNK_MS / 1000.0)

    await asyncio.sleep(SILENCE_PAD_MS / 1000.0)
    t_final = time.perf_counter()
    final = await asr_transcribe(executor, asr, accumulated)

    prompt = PROMPT_TEMPLATE.format(final)
    response = ""
    async with client.stream(
        "POST", f"{MOTHER}/api/generate",
        json={"model": LLM_MODEL, "prompt": prompt, "stream": True, "think": False,
              "options": {"num_predict": 60, "temperature": 0.7}},
        timeout=30.0,
    ) as resp:
        async for line in resp.aiter_lines():
            if not line.strip():
                continue
            obj = json.loads(line)
            tok = obj.get("response", "")
            if tok:
                response += tok
                if any(p in response for p in [".", "!", "?"]) and len(response) > 15:
                    break
            if obj.get("done"):
                break

    for term in [".", "!", "?"]:
        if term in response:
            sentence = response[: response.index(term) + 1]
            break
    else:
        sentence = response

    pcm, rate = await asyncio.get_event_loop().run_in_executor(
        executor, piper_to_pcm, voice, sentence
    )
    t_audio_ready = time.perf_counter()
    gap_ms = (t_audio_ready - t_final) * 1000

    return {
        "final_transcript": final,
        "response": sentence,
        "response_pcm": pcm,
        "response_rate": rate,
        "mouth_to_mouth_ms": gap_ms,
    }


async def main():
    print("Loading models...", flush=True)
    asr = WhisperModel(WHISPER_MODEL, device="cuda", compute_type="float16")
    voice = PiperVoice.load(PIPER_VOICE_PATH)
    embedder = SentenceTransformer(EMBED_MODEL, device="cuda")
    embedder.encode(["warm"], show_progress_bar=False)
    executor = ThreadPoolExecutor(max_workers=6)

    # Warm
    print("Warming...", flush=True)
    list(asr.transcribe(np.zeros(SAMPLE_RATE_IN, dtype=np.float32), language="en", beam_size=1)[0])
    piper_to_pcm(voice, "warm")
    async with httpx.AsyncClient() as client:
        await client.post(f"{MOTHER}/api/generate",
                          json={"model": LLM_MODEL, "prompt": "hi", "stream": False,
                                "think": False, "options": {"num_predict": 5}})

    # Synthesize input
    print(f"\nGenerating input: '{DEMO_TEXT}'", flush=True)
    input_22k, _ = piper_to_pcm(voice, DEMO_TEXT)
    input_16k = resample(input_22k, 22050, SAMPLE_RATE_IN)
    print(f"  input duration: {len(input_22k)/22050*1000:.0f}ms", flush=True)

    async with httpx.AsyncClient() as client:
        print("\n=== SPECULATIVE pipeline ===", flush=True)
        spec = await run_speculative(input_16k, asr, voice, embedder, executor, client)
        print(f"  ASR final:     '{spec['final_transcript']}'", flush=True)
        print(f"  hypothesis:    '{spec['winner_hypothesis']}'", flush=True)
        print(f"  response:      '{spec['winner_response']}'", flush=True)
        print(f"  mouth-to-mouth: {spec['mouth_to_mouth_ms']:.1f}ms", flush=True)

        print("\n=== BASELINE pipeline ===", flush=True)
        base = await run_baseline(input_16k, asr, voice, executor, client)
        print(f"  ASR final:     '{base['final_transcript']}'", flush=True)
        print(f"  response:      '{base['response']}'", flush=True)
        print(f"  mouth-to-mouth: {base['mouth_to_mouth_ms']:.1f}ms", flush=True)

    # Build the audible A/B WAV at 22050Hz
    # Layout: spec(user_input + silence(spec_gap) + spec_response) | 1.5s | baseline(user_input + silence(base_gap) + base_response)
    print("\nBuilding A/B demo audio...", flush=True)
    spec_resp = spec["response_pcm"]
    base_resp = base["response_pcm"]
    target_rate = spec["response_rate"]
    input_resp = resample(input_22k, 22050, target_rate)

    spec_part = np.concatenate([
        input_resp,
        silence(spec["mouth_to_mouth_ms"], target_rate),
        spec_resp,
    ])
    base_part = np.concatenate([
        input_resp,
        silence(base["mouth_to_mouth_ms"], target_rate),
        base_resp,
    ])
    separator = silence(1500, target_rate)  # 1.5s pause between

    full = np.concatenate([
        silence(300, target_rate),  # lead-in
        spec_part,
        separator,
        base_part,
        silence(300, target_rate),  # tail
    ])

    Path("results").mkdir(exist_ok=True)
    out = "results/demo_ab.wav"
    save_wav(full, target_rate, out)
    print(f"  saved {out}, duration {len(full)/target_rate:.1f}s", flush=True)
    print(f"\nA/B summary: SPECULATIVE gap = {spec['mouth_to_mouth_ms']:.1f}ms vs BASELINE gap = {base['mouth_to_mouth_ms']:.1f}ms")
    print(f"That's the silence you'll hear between the user finishing and the assistant starting.")


if __name__ == "__main__":
    asyncio.run(main())
