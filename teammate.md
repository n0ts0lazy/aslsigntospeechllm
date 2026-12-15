# Sign2Speech V2 engineering guide

## What the project is building

Translate a continuous American Sign Language video into an English sentence. The first release accepts pre-segmented clips, including concurrent uploads. The same engine should power a local command and a Hugging Face Space. Speech playback and live capture can follow once uploaded clips work. V1 combined isolated classifiers. V2 generates language from visual tokens, so a classifier confidence score cannot stand in for translation quality.

**Current state, 16 December 2026.** The maintainer completed frozen feature extraction for 240,723 training examples and tested the pilot code on CPU. Training has not started. There is no trained V2 translation bundle, selected production runtime or measured long-context guarantee. The existing decoder generation loop is an evaluation reference. It accepts one unpadded prompt, uses greedy selection and defaults to 64 new tokens. Production batching, history, controls, serving and release tooling are open work.

## Reading map for developers and agents

| Question | Reference |
| --- | --- |
| What is shipping and when is it ready? | [Project overview](README.md), [release roadmap](V2_ROADMAP.md), [V1 findings](V2_NOTES.md) |
| Which design is current? | [Architecture decision](V2_ARCHITECTURE.md#decision) and [inference memory](V2_ARCHITECTURE.md#inference-memory). The collapsed older comparisons are historical. Open the [memory planner](V2_VRAM_PLANNER.html) locally. |
| How does a clip become a prompt? | [Frame processing](vision_features.py), [Prompt and Clip](train_data.py), [grid residuals and generation](train_model.py), [synthetic model tests](test_train_model.py) |
| Which IDs and artifacts must match? | [Vocabulary study](VOCABULARY.md), [processor preparation](train_vocab.py), [offline checks](verify_train_inputs.py), [training and export strategy](V2_TRAINING_STRATEGY.md) |
| What does the maintainer pipeline do? | [Ingest](INGEST.md), [selection](SELECTION.md), [storage layout](storage_paths.py), [pilot](train_pilot.py), [optional tools](tools/README.md). Read for context only. |
| What has been measured? | [Decoder capacity](CAPACITY.md), [hardware study](AFTER_MIGRATION.md), [cache replay](CACHE_INTEGRITY.md). None of these certifies serving latency or translation quality. |

## Follow one request through the system

1. **Media.** Validate an upload before decoding it. For sentence parity, use the full timeline, normalize presentation times to the first frame and choose the nearest frames to evenly spaced times including endpoints. The current count is `min(32, max(2, 2 * (frame_count // 2)))`. Fit RGB into 224 × 224 with centered gray padding (127). Preserve hands, face and upper body. Keep timestamps and indices with each clip.
2. **Vision.** Native Qwen vision and its merger produce 49 vectors of width 4,096 per temporal pair. A 12-frame example has six pairs, a pre-merge grid of (6, 14, 14) and 294 merged vectors. Apply spatial then temporal residuals without changing the order. The frozen training cache stops before these blocks. Uploaded videos go through live preprocessing.
3. **Prompt.** Follow `Prompt.encode` and `Prompt.batch` with `with_target=False`. Each pair has a midpoint timestamp to one decimal place and 49 visual placeholders within native delimiters. Preserve positions and masks. The translation prompt requests English only with thinking disabled. Other generation options must be explicit.
4. **Decode and serve.** Match the compact tokenizer, stop IDs and reserved-row exclusions. Maintain separate state for unrelated requests. Return English text or an actionable error. Never use reference text as input. Keep mock, model and error states distinguishable in every client.

## Independent workstreams

Choose a deliverable by available hardware. The first six can proceed independently on CPU using generated clips, fake backends and tiny synthetic tensors. On a low-memory device, start with the contract, interface, accessibility or release checks. Use small bounded workloads for performance tests. Only benchmark a real model when a compatible bundle and sufficient resources are available.

| Workstream | Deliverable and acceptance check |
| --- | --- |
| API and client SDK | Define a versioned request, response and error schema. Add a local HTTP adapter and a small client. CLI and HTTP must agree on ordering, errors and cancellation under the same fake backend. |
| Media compatibility | Build a generator for portrait, landscape, odd frame counts, variable timestamps, rotation and damaged inputs. Assert frame indices, padding and pair counts. Bound memory before decoding long uploads. |
| Runtime compatibility | Build a tiny reference adapter and conformance tests for placeholder alignment, custom block order, positions, stop tokens and overflow. Produce a backend comparison with separate columns for documented, tested and unknown capabilities. |
| Performance and reliability | Build a CPU load harness for one, two and four simultaneous clients. Inject timeouts, a slow request and backend failure. Report p50/p95 latency, throughput, peak RAM and cleanup. Identify synthetic results explicitly. |
| Accessibility and speech | Make upload, cancel, reset and copy usable by keyboard. Announce errors and completion to screen readers. Prototype opt-in local text-to-speech with stop/replay using sample English text. Never auto-speak mock output. |
| Packaging and release QA | Add a lightweight dependency set, clean-install smoke tests and CI for the mock path. Validate a synthetic bundle manifest against version, expected components and checksums. Reject missing or mismatched files before loading. Write a Space staging guide and rollback checklist. |
| Optional acceleration | If hardware permits, compare CPU and hardware decode on generated video. Record driver, device, frame and timestamp agreement and memory. Keep software fallback. Defer packed model benchmarks until handoff. |

## Working agreement for an agent

- Work in the V2 checkout. Read the current decision, inspect existing branches and tests, then pick a workstream with a concrete acceptance check. Keep interfaces shared across the CLI, API and app. Proposed paths are `inference/`, `app/`, `tests/` and `docs/`.
- Keep the CPU path independent of CUDA imports, workstation drive letters and private files. Use temporary generated inputs. The main README setup is for the research workstation. Do not run the download, preparation, archive, cache or training commands for product work.
- The maintainer handles all datasets, split checks, training, quality evaluation, vocabulary maps and model export. For a missing model dependency, implement the contract against a stub and document the exact handoff needed. Keep public deployment and paid hosting for release review.
- Include reproduction steps, test commands, observed results and remaining limitations in each change. Check `git status --short --untracked-files=all` and inspect staged paths. Only commit source, docs and synthetic fixture generators. Keep media, user conversations, weights, logs and generated files local.

### Check the existing CPU references

With the repository dependencies already installed, run `python -B -X utf8 -m unittest discover` from the checkout. The suite uses synthetic inputs for model shapes, routing, writer ordering and recovery. Tests that need the private selection, tokenizer or row map skip in a clean checkout. Leave those artifacts with the maintainer. The mock application should have its own small test environment without the research dependency stack.

## Suggested implementation sequence


### 1. First pull request — a working local command

- Create an `inference/` package with a replaceable backend. Provide a minimal CPU dependency file and a script that generates a short video of moving shapes in a temporary directory.
- Implement the proposed call `translate(clips, *, session_id=None, options=None)`. Return one result per clip in input order, including a request ID, backend name, text or structured error, and elapsed time. Keep filesystem paths out of responses.
- Implement a deterministic mock that returns a clearly marked placeholder such as `[MOCK] 12 frames received`. Never present mock output as a translation or silently fall back to it when the real backend fails.
- Document the exact setup, fixture generation and CLI commands. A suggested entry point is `python -m inference --backend mock sample.mp4`.

**Done when** a fresh CPU environment can run the example offline after dependency installation. Automated tests cover a valid clip, an empty file, a corrupt video and a mixed batch where one bad clip leaves the other results intact.

### 2. Scheduling and conversation state

- Decode concurrently behind a bounded queue. Group compatible clips into variable batches, preserve timestamps and aspect ratio, and restore request order even when jobs finish out of order.
- Make requests stateless by default. For an explicit session, preserve turn order and visual context across calls. Support reset and expiry. Keep sessions isolated and return a clear error if history exceeds the configured context.
- Test two simultaneous sessions, reset during a pending request, queue saturation and cancellation. Verify that a late result cannot restore a cleared session.

### 3. Upload demo

- Build a Gradio upload view using the same interface. Show backend mode, queue state, English output, errors and a reset button. Keep mock mode visibly labeled.
- Enforce configurable byte, duration and decoded-frame limits. Clean up temporary uploads after success, failure or cancellation. Keep video content and conversation text out of logs.
- Include a local launch guide and a Space configuration. Check that the CLI and UI agree on the same synthetic fixture. Leave public deployment for release review. Webcam streaming and speech playback can follow later.

### 4. Real backend integration after model handoff

The maintainer will supply a versioned inference bundle and reference inputs and outputs. Until then, document backend capabilities and gaps. Keep the interface independent of the runtime choice.

| Requirement | What to verify |
| --- | --- |
| Qwen3.5-9B-Base with a 147,456-row vocabulary | Load the supplied processor, tokenizer, chat template and generation settings. Check remapped special IDs, stop conditions and exclusion of reserved rows. |
| Native vision tower and merger | Match the reference frame times, visual grid, token order and multimodal positions. Run the custom spatial and temporal residual blocks before the decoder. A stock GGUF loader alone cannot execute these blocks. |
| Packed inference | Test Q8 vision with Q4_K_M decoder first, then IQ3_M if needed. Compare reference logits within an agreed tolerance and check deterministic output before choosing a runtime. |
| Context | Target 262,144 tokens by default with 131,072 configurable. Account for history, video, prompt, reasoning and output. Report unsupported combinations explicitly. Never silently truncate. |
| GPU memory | Target a complete application peak below 8,000,000,000 bytes. Measure cold load, vision, prefill, generation and concurrent requests. Test CPU-backed cache paging or split attention for long contexts. Report host RAM separately. |

Record runtime versions, hardware, cold start, warm p50 and p95 latency, throughput and peak memory. These are design targets pending measurement. Report mock timings separately from model results.
