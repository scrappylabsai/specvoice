"""
SPECVOICE — Phase 1: speculative TTS.

Hypothesis: pre-rendering a pivot/recovery utterance in parallel with the primary
response makes interrupt-response latency near-zero (PCM already in memory).

Compares two modes over N trials with randomized interrupt timing:
  - SPECULATIVE: primary + pivot rendered in parallel (K=2). On interrupt, swap.
  - BASELINE:    primary rendered. On interrupt, render pivot, then play.

Outputs:
  - JSON timing distribution (mean / p50 / p95 / p99)
  - Stitched WAV artifacts: hard-cut audio showing the transition for human listening.

This is a controlled measurement — no live mic. The "interrupt" is simulated at
a randomized point during primary playback so we can measure the structural
latency difference between the two strategies.
"""
import asyncio
import io
import json
import random
import statistics
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from piper import PiperVoice

PIPER_VOICE_PATH = "models/en_US-lessac-medium.onnx"

PRIMARY_RESPONSES = [
    "It's a beautiful sunny day today with a perfect temperature of seventy two degrees, perfect for a walk in the park or just relaxing outside on the porch.",
    "The current time in Tokyo is two thirty three in the afternoon, which means it's a great time to grab a late lunch or coffee at one of the city's many cafes.",
    "Sure, here's a quick joke for you: why did the programmer quit his job? Because he didn't get arrays. I know, I know, it's a classic but the puns never get old.",
    "Based on what you described, I'd recommend starting with a simple proof of concept before scaling up. That way you can validate the core assumptions before investing more time.",
]

PIVOT_RESPONSES = [
    "Hold on, what was your question again?",
    "Wait, let me back up for a second.",
    "Actually, I think I misheard you.",
    "Hmm, let me reconsider that.",
]

N_TRIALS = 10
SEED = 42


def piper_render(voice: PiperVoice, text: str) -> tuple[np.ndarray, int]:
    """Render text to int16 PCM via Piper. Returns (samples, sample_rate)."""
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


async def render_async(executor, voice, text):
    """Run Piper render in a thread (Piper itself is sync/CPU-bound)."""
    return await asyncio.get_event_loop().run_in_executor(executor, piper_render, voice, text)


def stitch_hard_cut(primary: np.ndarray, pivot: np.ndarray, rate: int, interrupt_s: float) -> np.ndarray:
    """Hard-cut primary at interrupt time, append pivot. Will audibly click; that's Phase 4's job to fix."""
    cut_sample = min(int(interrupt_s * rate), len(primary))
    return np.concatenate([primary[:cut_sample], pivot])


async def trial_speculative(
    voice: PiperVoice,
    executor: ThreadPoolExecutor,
    primary_text: str,
    pivot_text: str,
    interrupt_s: float,
) -> dict:
    """
    SPECULATIVE mode:
      t=0:                 launch both renders in parallel
      t=primary_done:      'start playing primary'  (T_play_primary)
      t=play_start + I:    interrupt fires           (T_interrupt)
      t=swap:              swap to pivot PCM         (T_play_pivot, near-instant)

    swap_latency = T_play_pivot - T_interrupt.
    """
    t0 = time.perf_counter()
    primary_fut = render_async(executor, voice, primary_text)
    pivot_fut = render_async(executor, voice, pivot_text)

    # gather BOTH in parallel — primary used as "first playable", pivot warms in memory
    (primary_pcm, rate), pivot_result = await asyncio.gather(primary_fut, pivot_fut)
    t_primary_done = time.perf_counter()

    pivot_pcm, _ = pivot_result
    t_pivot_done = time.perf_counter()  # both done by here (gather)

    # "Start playing primary" — in real life audio output device opens here
    t_play_primary = time.perf_counter()

    # Simulate audio playback until interrupt point
    await asyncio.sleep(interrupt_s)
    t_interrupt = time.perf_counter()

    # Swap: pivot already rendered, just hand the buffer to the audio sink
    t_play_pivot = time.perf_counter()

    return {
        "mode": "speculative",
        "interrupt_s": interrupt_s,
        "primary_render_ms": round((t_primary_done - t0) * 1000, 2),
        "pivot_render_ms": round((t_pivot_done - t0) * 1000, 2),
        "play_primary_start_ms": round((t_play_primary - t0) * 1000, 2),
        "interrupt_at_ms": round((t_interrupt - t0) * 1000, 2),
        "swap_latency_ms": round((t_play_pivot - t_interrupt) * 1000, 3),
        "primary_pcm_len": len(primary_pcm),
        "pivot_pcm_len": len(pivot_pcm),
        "sample_rate": rate,
        "_pcm": (primary_pcm, pivot_pcm, rate),
    }


async def trial_baseline(
    voice: PiperVoice,
    executor: ThreadPoolExecutor,
    primary_text: str,
    pivot_text: str,
    interrupt_s: float,
) -> dict:
    """
    BASELINE mode:
      t=0:                 render primary only
      t=primary_done:      start playing primary
      t=interrupt:         fire interrupt
      t=pivot_render_done: render pivot synchronously AFTER interrupt
      t=swap:              swap

    swap_latency = T_play_pivot - T_interrupt  (= time to render pivot).
    """
    t0 = time.perf_counter()
    primary_pcm, rate = await render_async(executor, voice, primary_text)
    t_primary_done = time.perf_counter()

    t_play_primary = time.perf_counter()
    await asyncio.sleep(interrupt_s)
    t_interrupt = time.perf_counter()

    # Render pivot NOW (no speculation)
    pivot_pcm, _ = await render_async(executor, voice, pivot_text)
    t_play_pivot = time.perf_counter()

    return {
        "mode": "baseline",
        "interrupt_s": interrupt_s,
        "primary_render_ms": round((t_primary_done - t0) * 1000, 2),
        "pivot_render_ms": None,
        "play_primary_start_ms": round((t_play_primary - t0) * 1000, 2),
        "interrupt_at_ms": round((t_interrupt - t0) * 1000, 2),
        "swap_latency_ms": round((t_play_pivot - t_interrupt) * 1000, 3),
        "primary_pcm_len": len(primary_pcm),
        "pivot_pcm_len": len(pivot_pcm),
        "sample_rate": rate,
        "_pcm": (primary_pcm, pivot_pcm, rate),
    }


def summarize(rows: list[dict]) -> dict:
    swaps = [r["swap_latency_ms"] for r in rows]
    primary_renders = [r["primary_render_ms"] for r in rows]
    return {
        "n": len(rows),
        "swap_ms": {
            "mean": round(statistics.mean(swaps), 2),
            "median": round(statistics.median(swaps), 2),
            "min": round(min(swaps), 2),
            "max": round(max(swaps), 2),
            "p95": round(statistics.quantiles(swaps, n=20)[-1], 2) if len(swaps) >= 20 else max(swaps),
            "stdev": round(statistics.stdev(swaps), 2) if len(swaps) > 1 else 0,
        },
        "primary_render_ms": {
            "mean": round(statistics.mean(primary_renders), 2),
            "median": round(statistics.median(primary_renders), 2),
        },
    }


def save_artifact_wav(pcm: np.ndarray, rate: int, path: Path):
    path.parent.mkdir(exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.astype(np.int16).tobytes())


async def main():
    random.seed(SEED)
    print(f"Loading Piper voice from {PIPER_VOICE_PATH}...", flush=True)
    t = time.perf_counter()
    voice = PiperVoice.load(PIPER_VOICE_PATH)
    print(f"  loaded in {time.perf_counter() - t:.2f}s", flush=True)

    # Two-thread pool: enough for K=2 parallel TTS without contention
    executor = ThreadPoolExecutor(max_workers=2)

    # Warm Piper (first synthesize includes lazy init)
    print("Warming Piper...", flush=True)
    t = time.perf_counter()
    piper_render(voice, "Warmup utterance.")
    print(f"  warm took {time.perf_counter() - t:.2f}s", flush=True)

    print(f"\nRunning {N_TRIALS} speculative + {N_TRIALS} baseline trials...\n", flush=True)

    spec_rows = []
    base_rows = []
    artifacts_saved = False

    for i in range(N_TRIALS):
        primary_text = random.choice(PRIMARY_RESPONSES)
        pivot_text = random.choice(PIVOT_RESPONSES)
        # Random interrupt time between 200ms and 1500ms into primary playback
        interrupt_s = random.uniform(0.2, 1.5)

        spec = await trial_speculative(voice, executor, primary_text, pivot_text, interrupt_s)
        base = await trial_baseline(voice, executor, primary_text, pivot_text, interrupt_s)

        if not artifacts_saved:
            # Save stitched artifacts from trial 0 for human listening
            results_dir = Path("results")
            p_pcm, v_pcm, rate = spec["_pcm"]
            spec_stitched = stitch_hard_cut(p_pcm, v_pcm, rate, interrupt_s)
            save_artifact_wav(spec_stitched, rate, results_dir / "phase1_speculative_stitched.wav")
            b_p, b_v, b_rate = base["_pcm"]
            base_stitched = stitch_hard_cut(b_p, b_v, b_rate, interrupt_s)
            save_artifact_wav(base_stitched, b_rate, results_dir / "phase1_baseline_stitched.wav")
            save_artifact_wav(p_pcm, rate, results_dir / "phase1_primary_only.wav")
            save_artifact_wav(v_pcm, rate, results_dir / "phase1_pivot_only.wav")
            print(f"  saved artifacts: phase1_*.wav", flush=True)
            artifacts_saved = True

        # Strip non-JSONable PCM before saving
        spec.pop("_pcm", None)
        base.pop("_pcm", None)
        spec_rows.append(spec)
        base_rows.append(base)
        print(
            f"  trial {i:2d}  interrupt={interrupt_s*1000:6.1f}ms  "
            f"spec_swap={spec['swap_latency_ms']:6.2f}ms  "
            f"base_swap={base['swap_latency_ms']:6.2f}ms",
            flush=True,
        )

    spec_summary = summarize(spec_rows)
    base_summary = summarize(base_rows)

    print("\n=== SPECULATIVE ===")
    print(json.dumps(spec_summary["swap_ms"], indent=2))
    print("=== BASELINE ===")
    print(json.dumps(base_summary["swap_ms"], indent=2))

    speedup = base_summary["swap_ms"]["mean"] / max(spec_summary["swap_ms"]["mean"], 0.001)
    win_ms = base_summary["swap_ms"]["mean"] - spec_summary["swap_ms"]["mean"]
    print(f"\nSwap latency speedup: {speedup:.1f}× (saved {win_ms:.1f}ms / interrupt)")
    print(f"Cost: 2× parallel Piper renders during primary generation (primary_render_ms "
          f"spec={spec_summary['primary_render_ms']['mean']}ms vs "
          f"base={base_summary['primary_render_ms']['mean']}ms — same wall time, twice the CPU work)")

    Path("results").mkdir(exist_ok=True)
    out = Path("results") / f"phase1_{int(time.time())}.json"
    out.write_text(json.dumps({
        "n_trials": N_TRIALS,
        "seed": SEED,
        "speculative": {"summary": spec_summary, "trials": spec_rows},
        "baseline": {"summary": base_summary, "trials": base_rows},
        "speedup_x": round(speedup, 2),
        "saved_ms_per_interrupt": round(win_ms, 2),
    }, indent=2))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    asyncio.run(main())
