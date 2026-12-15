# V2 inference engine and demo

Build the path from an uploaded ASL clip to English text. A local command and a Gradio app for Hugging Face Spaces should call the same Python inference interface. Start with a CPU mock so the entire workflow can be tested before a model is available.

**Scope** — Dataset acquisition, manifests, splits, feature caching, training, model export and translation quality evaluation stay with the project maintainer. Skip the main README's model download and cache setup. Use generated clips and synthetic tensors only for development. No private files, GPU or model weights are needed for the first three tasks.

## 1. First pull request — a working local command

- Create an `inference/` package with a replaceable backend. Provide a minimal CPU dependency file and a script that generates a short video of moving shapes in a temporary directory.
- Implement the proposed call `translate(clips, *, session_id=None, options=None)`. Return one result per clip in input order, including a request ID, backend name, text or structured error, and elapsed time. Keep filesystem paths out of responses.
- Implement a deterministic mock that returns a clearly marked placeholder such as `[MOCK] 12 frames received`. Never present mock output as a translation or silently fall back to it when the real backend fails.
- Document the exact setup, fixture generation and CLI commands. A suggested entry point is `python -m inference --backend mock sample.mp4`.

**Done when** a fresh CPU environment can run the example offline after dependency installation. Automated tests cover a valid clip, an empty file, a corrupt video and a mixed batch where one bad clip leaves the other results intact.

## 2. Scheduling and conversation state

- Decode concurrently behind a bounded queue. Group compatible clips into variable batches, preserve timestamps and aspect ratio, and restore request order even when jobs finish out of order.
- Make requests stateless by default. For an explicit session, preserve turn order and visual context across calls. Support reset and expiry. Keep sessions isolated and return a clear error if history exceeds the configured context.
- Test two simultaneous sessions, reset during a pending request, queue saturation and cancellation. Verify that a late result cannot restore a cleared session.

## 3. Upload demo

- Build a Gradio upload view using the same interface. Show backend mode, queue state, English output, errors and a reset button. Keep mock mode visibly labeled.
- Enforce configurable byte, duration and decoded-frame limits. Clean up temporary uploads after success, failure or cancellation. Keep video content and conversation text out of logs.
- Include a local launch guide and a Space configuration. Check that the CLI and UI agree on the same synthetic fixture. Leave public deployment for release review. Webcam streaming and speech playback can follow later.

## 4. Real backend integration after model handoff

The maintainer will supply a versioned inference bundle and reference inputs and outputs. Until then, document backend capabilities and gaps. Keep the interface independent of the runtime choice.

| Requirement | What to verify |
| --- | --- |
| Qwen3.5-9B-Base with a 147,456-row vocabulary | Load the supplied processor, tokenizer, chat template and generation settings. Check remapped special IDs, stop conditions and exclusion of reserved rows. |
| Native vision tower and merger | Match the reference frame times, visual grid, token order and multimodal positions. Run the custom spatial and temporal residual blocks before the decoder. A stock GGUF loader alone cannot execute these blocks. |
| Packed inference | Test Q8 vision with Q4_K_M decoder first, then IQ3_M if needed. Compare reference logits within an agreed tolerance and check deterministic output before choosing a runtime. |
| Context | Target 262,144 tokens by default with 131,072 configurable. Account for history, video, prompt, reasoning and output. Report unsupported combinations explicitly. Never silently truncate. |
| GPU memory | Target a complete application peak below 8,000,000,000 bytes. Measure cold load, vision, prefill, generation and concurrent requests. Test CPU-backed cache paging or split attention for long contexts. Report host RAM separately. |

Record runtime versions, hardware, cold start, warm p50 and p95 latency, throughput and peak memory. These are design targets pending measurement. Report mock timings separately from model results.
