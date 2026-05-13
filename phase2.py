"""
SPECVOICE — Phase 2: speculative LLM.

Hypothesis: forking K LLM branches at partial-ASR time, then committing the
closest-matching one when ASR finalizes, eliminates the LLM first-token latency
that dominates Phase 0 (199ms of 430ms total).

Setup per trial:
  - A test case = (final_transcript, partial_transcript) — partial is ~60% of final
  - Three hypotheses generated from the partial:
      h1 = partial as-is              (user might have stopped at the partial)
      h2 = partial + heuristic suffix (generic continuation)
      h3 = final transcript           (the "oracle" hypothesis — what a perfect
                                       intent predictor would have produced)
  - SPECULATIVE: start K=3 LLM streams at partial-time. After PARTIAL_TO_FINAL_MS,
    treat as ASR-final, embed final, cosine-sim against hypotheses, commit winner.
    Measure: time from final-time → first token of committed winner that arrives AFTER commit.
  - BASELINE:    wait PARTIAL_TO_FINAL_MS (no speculation). Then start LLM. Measure: time from final-time → first token.

The oracle hypothesis (h3) is included to model the speedup ceiling — what's
achievable when prediction is perfect. Real production uses a small intent
predictor; that work is out of Phase 2 scope.
"""
import asyncio
import json
import statistics
import time
from pathlib import Path

import httpx
import torch
from sentence_transformers import SentenceTransformer, util

MOTHER = "http://192.168.4.139:11434"
LLM_MODEL = "qwen3.5:0.8b"
EMBED_MODEL = "all-MiniLM-L6-v2"

PARTIAL_TO_FINAL_MS = 300
N_TRIALS_PER_CASE = 3

TEST_CASES = [
    {"final": "What's the weather like today?",            "partial": "What's the weather"},
    {"final": "Tell me a quick joke about computers.",     "partial": "Tell me a quick joke"},
    {"final": "What time is it in Tokyo right now?",       "partial": "What time is it"},
    {"final": "Can you remind me to call mom tomorrow?",   "partial": "Can you remind me to"},
    {"final": "How do I make a pot of coffee?",            "partial": "How do I make"},
    {"final": "Set a timer for fifteen minutes please.",   "partial": "Set a timer"},
]

PROMPT_TEMPLATE = "You are a voice assistant. User said: '{}'\nReply in one short sentence."


def make_hypotheses(test_case: dict) -> list[str]:
    """Three candidate full-utterance reconstructions from the partial."""
    partial = test_case["partial"]
    final = test_case["final"]
    return [
        partial,                       # h1: user stopped at partial
        partial + " right now",        # h2: generic continuation
        final,                         # h3: oracle — what a perfect predictor would say
    ]


async def stream_branch(
    client: httpx.AsyncClient,
    branch_id: int,
    transcript: str,
    token_log: list,
    cancel_event: asyncio.Event,
):
    """Run one LLM branch, log each token's arrival timestamp."""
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
                if cancel_event.is_set():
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


async def baseline_call(client: httpx.AsyncClient, transcript: str) -> tuple[float, str]:
    """Standard non-speculative LLM call. Returns (first_token_latency_ms, full_response)."""
    prompt = PROMPT_TEMPLATE.format(transcript)
    t_start = time.perf_counter()
    first_token_t = None
    response = ""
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
            if tok and first_token_t is None:
                first_token_t = time.perf_counter()
            response += tok
            if obj.get("done"):
                break
    first_token_ms = (first_token_t - t_start) * 1000 if first_token_t else float("inf")
    return first_token_ms, response


async def trial_speculative(
    client: httpx.AsyncClient,
    embedder: SentenceTransformer,
    test_case: dict,
) -> dict:
    """One speculative trial. Fork K=3 branches, simulate final-ASR, cosine commit."""
    final = test_case["final"]
    hypotheses = make_hypotheses(test_case)

    # Pre-encode hypotheses (we have all 300ms before final to do this in real time)
    hyp_emb = embedder.encode(hypotheses, convert_to_tensor=True, show_progress_bar=False)

    token_log = []
    cancel_event = asyncio.Event()
    t0 = time.perf_counter()
    tasks = [
        asyncio.create_task(stream_branch(client, i, h, token_log, cancel_event))
        for i, h in enumerate(hypotheses)
    ]

    # Wait until "final ASR" arrives
    await asyncio.sleep(PARTIAL_TO_FINAL_MS / 1000.0)
    t_final = time.perf_counter()

    # Commit decision: embed final, cosine-sim, pick winner
    final_emb = embedder.encode([final], convert_to_tensor=True, show_progress_bar=False)
    sims = util.cos_sim(final_emb, hyp_emb)[0]
    winner_idx = int(sims.argmax().item())
    t_commit = time.perf_counter()

    # Cancel losers immediately (save fleet capacity)
    for i, task in enumerate(tasks):
        if i != winner_idx:
            task.cancel()

    # Brief wait in case the winner branch hasn't yielded its first token yet
    deadline = time.perf_counter() + 1.0
    while time.perf_counter() < deadline:
        if any(b == winner_idx for (b, _t, _tok) in token_log):
            break
        await asyncio.sleep(0.001)

    cancel_event.set()
    tasks[winner_idx].cancel()
    await asyncio.gather(*tasks, return_exceptions=True)

    winner_first_t = next((t for (b, t, _tok) in token_log if b == winner_idx), None)
    winner_tokens_before_final = [tok for (b, t, tok) in token_log if b == winner_idx and t < t_final]
    winner_total = sum(1 for (b, _t, _tok) in token_log if b == winner_idx)
    winner_finished_before_final = (
        winner_total > 0
        and all(t < t_final for (b, t, _tok) in token_log if b == winner_idx)
    )

    # Downstream can consume the winner stream as soon as BOTH:
    #   1. Commit decision is made (t_commit)
    #   2. Winner has produced at least one token
    if winner_first_t is None:
        ms_final_to_first_token = None
    else:
        t_consumable = max(t_commit, winner_first_t)
        ms_final_to_first_token = (t_consumable - t_final) * 1000

    return {
        "mode": "speculative",
        "final": final,
        "partial": test_case["partial"],
        "hypotheses": hypotheses,
        "winner_idx": winner_idx,
        "winner_text": hypotheses[winner_idx],
        "expected_winner_idx": 2,
        "hit": winner_idx == 2,
        "sims": [round(float(x), 4) for x in sims.tolist()],
        "tokens_before_final": len(winner_tokens_before_final),
        "winner_total_tokens": winner_total,
        "winner_finished_before_final": winner_finished_before_final,
        "advance_text": "".join(winner_tokens_before_final)[:120],
        "commit_picker_ms": round((t_commit - t_final) * 1000, 2),
        "ms_final_to_first_token": round(ms_final_to_first_token, 2) if ms_final_to_first_token is not None else None,
    }


async def trial_baseline(
    client: httpx.AsyncClient,
    test_case: dict,
) -> dict:
    """Baseline. Wait the partial-to-final window doing nothing, then call LLM."""
    final = test_case["final"]
    # Pretend the user is still talking — wait the partial window
    await asyncio.sleep(PARTIAL_TO_FINAL_MS / 1000.0)
    first_token_ms, response = await baseline_call(client, final)
    return {
        "mode": "baseline",
        "final": final,
        "ms_final_to_first_token": round(first_token_ms, 2),
        "response_preview": response[:80],
    }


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
    print(f"Loading embedder ({EMBED_MODEL}) on CUDA...", flush=True)
    t = time.perf_counter()
    embedder = SentenceTransformer(EMBED_MODEL, device="cuda")
    embedder.encode(["warmup"], show_progress_bar=False)
    print(f"  loaded in {time.perf_counter() - t:.2f}s", flush=True)

    print("Warming LLM...", flush=True)
    async with httpx.AsyncClient() as client:
        await baseline_call(client, "Hello.")

    print(f"\nRunning {N_TRIALS_PER_CASE} trials × {len(TEST_CASES)} test cases for each mode...\n", flush=True)
    spec_rows = []
    base_rows = []

    async with httpx.AsyncClient() as client:
        for case in TEST_CASES:
            for trial in range(N_TRIALS_PER_CASE):
                spec = await trial_speculative(client, embedder, case)
                base = await trial_baseline(client, case)
                spec_rows.append(spec)
                base_rows.append(base)
                tag = "✓ HIT" if spec["hit"] else "✗ MISS"
                print(
                    f"  [{case['partial'][:25]:25s}] trial {trial}  "
                    f"spec→first_token={spec['ms_final_to_first_token']:6.1f}ms  "
                    f"base→first_token={base['ms_final_to_first_token']:6.1f}ms  "
                    f"advance={spec['tokens_before_final']:2d}tok  {tag}",
                    flush=True,
                )

    print("\n=== SPECULATIVE (ms from final-ASR to first committed token) ===")
    print(json.dumps(summarize(spec_rows, "ms_final_to_first_token"), indent=2))

    print("=== BASELINE (ms from final-ASR to first token) ===")
    print(json.dumps(summarize(base_rows, "ms_final_to_first_token"), indent=2))

    print("=== Commit picker latency (embed final + cosine sim) ===")
    print(json.dumps(summarize(spec_rows, "commit_picker_ms"), indent=2))

    print("=== Advance: tokens already generated before final-ASR ===")
    advances = [r["tokens_before_final"] for r in spec_rows]
    print(json.dumps({
        "mean": round(statistics.mean(advances), 1),
        "median": statistics.median(advances),
        "min": min(advances), "max": max(advances),
    }, indent=2))

    hit_rate = sum(1 for r in spec_rows if r["hit"]) / len(spec_rows)
    print(f"\nHit rate (cosine picked oracle h3): {hit_rate*100:.1f}%")

    spec_mean = statistics.mean([r["ms_final_to_first_token"] for r in spec_rows if r["ms_final_to_first_token"]])
    base_mean = statistics.mean([r["ms_final_to_first_token"] for r in base_rows])
    speedup = base_mean / max(spec_mean, 0.001)
    print(f"\nSpeedup on time-to-first-token after final-ASR: {speedup:.1f}× ({base_mean:.1f}ms → {spec_mean:.1f}ms)")

    Path("results").mkdir(exist_ok=True)
    out = Path("results") / f"phase2_{int(time.time())}.json"
    out.write_text(json.dumps({
        "config": {
            "llm_model": LLM_MODEL,
            "embed_model": EMBED_MODEL,
            "partial_to_final_ms": PARTIAL_TO_FINAL_MS,
            "n_trials_per_case": N_TRIALS_PER_CASE,
            "n_test_cases": len(TEST_CASES),
        },
        "speculative": {
            "summary_ms_to_first_token": summarize(spec_rows, "ms_final_to_first_token"),
            "summary_commit_picker_ms": summarize(spec_rows, "commit_picker_ms"),
            "hit_rate": hit_rate,
            "trials": spec_rows,
        },
        "baseline": {
            "summary_ms_to_first_token": summarize(base_rows, "ms_final_to_first_token"),
            "trials": base_rows,
        },
        "speedup_x": round(speedup, 2),
    }, indent=2))
    print(f"\nSaved: {out}")


if __name__ == "__main__":
    asyncio.run(main())
