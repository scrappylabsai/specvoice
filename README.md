# SPECVOICE

> Speculative execution at the dialog layer for voice agents. Filed under "bubble-gum thinking" — an idea worth chewing on, not necessarily worth swallowing.

A weekend prototype that generalizes token-level speculative decoding (MTP/DFlash) to *whole utterance chunks*. Same shape as CPU branch prediction: fork at uncertainty, commit at resolution, parallel work amortizes serial latency.

## What it does

Voice agent pipelines are serial — VAD → ASR → LLM → TTS. Each stage gates the next. SPECVOICE forks the pipeline at partial-ASR time into K=3 hypothesis branches, runs LLM + TTS in parallel for each, then commits the closest match when ASR finalizes.

```
streaming ASR partials ──► LLM branch 1 ──► Piper TTS render 1
                       ──► LLM branch 2 ──► Piper TTS render 2
                       ──► LLM branch 3 ──► Piper TTS render 3
                                                  │
                       on final-ASR: cosine-sim picks winner
                                                  │
                                            audio out (PCM already in memory)
```

## Measured results

**End-to-end stacked benchmark** (4 utterances × 2 reps, paired conditions):

| Mode | Mouth-to-mouth | stdev | Range |
|------|----------------|-------|-------|
| Speculative | **54.18ms** | 6.2ms | 49-66ms |
| Baseline | 337.21ms | 102ms | 239-559ms |

- **6.2× faster** mean mouth-to-mouth
- **16× less jitter** (the more interesting number — voice UX is jitter-sensitive)

Hardware: one consumer GPU (RTX 5090 Laptop) for whisper + embedder, one server-class GPU (RTX PRO 6000) for the LLM via Ollama. Commodity stack:

| Component | Choice |
|-----------|--------|
| VAD | Silero VAD (CPU) |
| ASR | faster-whisper `small.en` (CUDA) |
| LLM | Ollama `qwen3.5:0.8b` w/ `think:false` |
| TTS | Piper `en_US-lessac-medium` |
| Embedder | sentence-transformers `all-MiniLM-L6-v2` (CUDA) |

## Audible demo

Listen to `demo/demo_ab.wav`. First half is the speculative pipeline (~56ms gap between user finishing and assistant starting). Second half is the baseline (~240ms gap, same hardware, same question). The ~184ms difference is right at the conscious-perception threshold for "is the system thinking."

Phase 1 (TTS-only speculation) interrupt artifact: `demo/phase1_speculative_stitched.wav`. Hard-cut click at the swap point is intentional — prosody-aware stitching is on the want-list, not done.

## Interesting observation: imperfect-hypothesis tolerance

The cosine-sim picker doesn't always select the "right" hypothesis. In one demo run, the partial ASR had transcribed "weather" as "way" mid-stream, so the picked hypothesis was `"What's the way? like today"` — gibberish. But the LLM running on it produced *"It is a lovely day!"* — a fine answer to the actual question.

Speculation tolerates bad hypotheses because adjacent-intent LLM responses still answer the user's actual intent. The picker just selects the closest available; "closest-but-wrong" is usually still useful.

## Honest caveats

This is a prototype, not a production system. Things that aren't here:

- **No real intent predictor.** Hypotheses are heuristic suffixes (`partial + " right now"` etc). Real production needs a small classifier or n-gram LM completion to generate diverse, plausible hypotheses.
- **No live VAD endpoint detection.** Speech-ends-here is a fixed 400ms silence pad. Production needs Silero-VAD-driven endpoints.
- **No prosody-aware stitching.** Phase 1 hard-cuts at the swap sample. Audible click. Phase 4 would handle word-boundary detection + crossfade.
- **K=3 compute cost.** Three parallel LLM gens per utterance. On flat-rate / self-hosted fleet this is "free"; on a per-token API it's 3×.
- **n=8 trials.** Small sample. Numbers reproduce, but the absolute mean shifts with hardware/network.
- **Ollama partially serializes** concurrent gens without explicit `OLLAMA_NUM_PARALLEL`. We didn't tune that.

## What's actually new here

Probably nothing fundamental. Streaming-ASR-with-partial-LLM-dispatching has been in Alexa/Siri/Google for years. Speculative decoding is well-studied at token level. Cosine-sim ranking is basic.

The combination — fork-and-commit stacked across LLM + TTS, with cosine-sim commit and an audible artifact — is the only thing I haven't seen written up cleanly. If you've published or built this, please open an issue with a pointer.

## Running it

Requires CUDA 12 libs (CTranslate2 dependency) on a CUDA-13 host? Use the shim:

```bash
uv venv
uv pip install -r requirements.txt
uv pip install nvidia-cublas-cu12 nvidia-cudnn-cu12  # if CUDA 13 host
./run_with_cuda.sh phase3_e2e.py   # full e2e benchmark
./run_with_cuda.sh demo_audible.py # produces demo_ab.wav
```

Update `MOTHER` URL in each script to point at your Ollama. Models auto-download on first run (whisper, piper voice, MiniLM).

## Files

- `baseline.py` — Phase 0 serial pipeline (latency baseline)
- `phase1.py` — speculative TTS only (pre-rendered pivot)
- `phase2.py` — speculative LLM only (K=3 branch + cosine commit)
- `phase3_e2e.py` — stacked Phase 1+2, real streaming partials
- `demo_audible.py` — produces the audible A/B WAV
- `run_with_cuda.sh` — LD_LIBRARY_PATH shim for CUDA-12-on-CUDA-13 hosts
- `demo/` — measured results JSON + audible WAVs

## License

MIT. Do whatever — but if you turn this into a production thing, send a pointer.

---

Built in one session, 2026-05-13, on a fleet of way more compute than this idea needed. Filed under [bubble-gum thinking](https://scrappylabs.ai/specvoice) on scrappylabs.ai.
