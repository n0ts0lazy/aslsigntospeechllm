# Instructions for the inference developer's coding agent

Read FEEDBACK.md first. Work only in your own checkout of **n0ts0lazy/aslsigntospeechllm**. Keep the maintainer's training tree, checkpoint journal, caches and data untouched. Do not run training, feature extraction jobs, project archiving or deployment. Unpacking the two supplied ZIPs is expected. Keep this review local until the owner authorizes publication. Do not merge into main.

## Two private ZIPs for the developer

Receive both files from the maintainer by private Google Drive link. Keep the link, contents and outputs outside Git. Check the SHA-256 values in FEEDBACK.md before loading either file. Unpack them into separate directories. Allow about 55 GB of disk space for the downloads and extracted files together.

| Archive | Use |
|---|---|
| Sign2Speech-V2-epoch12.zip | One model.safetensors, compact tokenizer, configuration and prompt fixture. Follow section 3. |
| Sign2Speech-V2-How2Sign-dev.zip | Original sentence videos, separate validation references, input lists and verification script. Use for noncommercial research under [How2Sign's terms](https://how2sign.github.io/). Keep README.md with the dataset. |

### Run the developer checks in this order

1. Run `python -B -X utf8 verify.py` in the extracted dataset directory. Require 1,739 validation and 5,340 load-only clips. Stop on a checksum, split, ID or membership mismatch.
2. Pass the synthetic model and tokenizer checks in section 4. Then open smoke12.jsonl. Resolve each path against the dataset root and submit the MP4 alone as a new stateless sentence. Keep IDs only for matching results. Record errors and finish reasons. Do not infer the answer from a filename or use any reference, prior translation or previous session. Verify identical CLI and UI behavior. Use the 128-token limit for real clips.
3. For quality, generate from validation.jsonl once. For full validation use the local CLI or launch the demo with `--max-duration 75`. Clip `v00530` runs for 71 seconds. It returned `input_too_long` at the default 60 seconds and passed CPU preprocessing at 75. Keep the full clip and report failures explicitly. The quick panel is already included. Save predictions by ID before reading scoring/references.jsonl. Score by ID after generation. Require exactly one result or explicit failure per input, with coverage and failed count. Report How2Sign corpus chrF, BLEU, truncation and repetition. This is a development validation score for one domain. Do not compare directly with the two-domain average or report final-test performance.
4. For reliability, use stress32.jsonl first and expand to load_only.jsonl only as needed. This pool comes from the training split. It can measure throughput, memory, cleanup and queue behavior only. Never score its translations or use it to tune or select models. Keep timings and quality reports separate. Never mix the pools or include the stress panel twice.
5. Report the model and dataset hashes, runtime profile, hardware, counts, error breakdown and unresolved differences. Keep results local. Do not publish footage, references, individual predictions or the Drive link. Do not run training or use the final test split.

## 1. Consolidate and own conflict resolution

1. Read the repository instructions, README, teammate.md, architecture and the inference docs. Inspect status and remotes. Fetch origin and compare the current tips to the reviewed commits. Preserve local changes. Use a clean separate checkout when necessary.
2. Confirm that origin/inference-demo contains both earlier tips with git merge-base --is-ancestor. Check for an existing inference-engine branch before creating anything. If none exists and ancestry holds, create inference-engine from origin/inference-demo. Do not replay the same commits three times. If histories diverged, identify and preserve every unique change.
3. Compare with current origin/main. Resolve any conflicts on your branch. Preserve the maintainer's current model interfaces and keep product changes in inference/, app/, tests/ and docs/. Inspect each conflict and avoid blanket ours/theirs replacements. Verify the final diff, tests and git diff --check. Never force-push shared history.
4. Return the proposed diff and evidence for review. **Stop before publication, branch deletion or merge.** After explicit publication and cleanup approval, publish the consolidated branch, fetch and verify all three latest remote tips are ancestors of the new remote head. If the tips changed or any check fails, stop cleanup and preserve the missing work. Then delete the three superseded branches listed in FEEDBACK.md, including only local copies you own. Record the old SHAs and final remote state. Leave main unchanged.

## 2. Reproduce the failures before editing

- Use a CPU-only environment with the pinned media packages. Run python -B -m unittest tests.test_engine tests.test_inference from the checkout. The reviewed demo tip passed 46 tests here. Run the Gradio tests separately with 6.34.0.
- Turn every P0 and P1 row in FEEDBACK.md into a regression test. Start with generated clips and fake backends. Use events, bounded waits and one-slot queues for races. Test a worker exception outside normal input validation. Assert no pending ticket or leaked slot. Retest with four clients, mixed errors and two overlapping calls on the same session.
- Check weak references after worker release with no subsequent request. Exercise reset, timeout, cancellation, close and expiry. Ensure output metadata cannot mutate retained state. Measure memory after repeated sessions. Keep the mock dependency path independent of torch, CUDA, UI and model files.

## 3. Implement the private model backend

1. Accept an explicit model path from outside Git. Verify the archive hash in FEEDBACK.md and every bundle.json digest. Reject invalid or duplicate members, missing tensors, wrong shape or dtype, wrong schema, incompatible IDs and missing template. Pin tested dependencies. Fail closed with safe errors. Never silently use mock. No separate base download, comparison or alternative checkpoint is needed.
2. Load the extracted model.safetensors once per persistent engine. Read compact/ for both tokenizer and processor. The 147,456-row input and output matrices are separate and already gathered. Never remap a second time. Do not call the existing workstation loader that gathers original tables. Map model.visual.* to vision, model.language_model.* to the decoder and lm_head.weight to the head. Strip only s2s. from trained keys and use strict restore_trainable. Expect 333 vision, 426 decoder, 1 head and 44 FP32 trainable tensors. Reject any missing or unused key.
3. Keep the trained spatial then temporal residuals and all q/v LoRA updates in layers 3, 7, 11, 15, 19, 23, 27 and 31. Rank is 8 and alpha is 16. Keep separate deltas with scale 2 and eval mode. Respect native gates. Use stored MLP precision for the CPU smoke test. Record the numerical profile. The training reference uses double NF4 MLP, BF16 attention and FP32 A_log and dt_bias. Do not claim numerical equivalence without measurements.
4. Implement one stateless sentence at a time through the existing translate protocol. Disable unsupported history and batching explicitly. Use up to 32 full-timeline even samples, 224 square RGB, gray 127 padding, no processor resampling or resizing. Expect grid (frames/2,14,14), 49 merged 4096-wide vectors per pair. Keep full timestamp precision and pair midpoints formatted once. Require exact fixture.json IDs, masks and positions from Prompt.batch with with_target=False. No labels. Disable thinking.
5. Use an unpadded single prompt, eval, greedy decoding, 128 new tokens and stop IDs 147180 and 147182. Limit projection candidates to IDs below 147213. MTP is off. Reject nonfinite logits. The reviewed branch has no generate guard keyword. Add a cooperative per-step cancellation and deadline hook in the serving adapter. Check before vision, prefill and each token. Never share recurrent or attention state between clients.
6. Return version, finish reason, generated count, cap and repetition flags, stage timings and safe errors. Keep content out of telemetry. Prove CLI and UI use the same instance contract. No automatic speech, public links or deployment. Do not commit the model, vocabulary, local paths, link, media or run logs.

## 4. Evidence required for review

- Verify a clean installation, all regression tests, bad manifest and checksum rejection, and graceful missing-model behavior. Compare against a two-frame 320 by 180 moving-shape fixture made by inference.fixture.generate_fixture with frames=2. On Windows CPU, PyTorch 2.14.1, Transformers 5.27.1, safetensors 0.8.0, PyAV 19.1.0, NumPy 2.5.5 and headless OpenCV 5.1.0.95, the first two generated IDs were [2665, 13]. Use a two-token limit for this smoke test alone. The six-frame fixture in the ZIP checks prompt construction separately.
- Report cold load, warm p50/p95, throughput, memory peak, queue waits, cancellations and cleanup with 1, 2 and 4 clients. Use synthetic backends for stress until the serving limits are measured. Distinguish mock, CPU and accelerated results. State what remains unverified.
- Keep real model batching, long history and GPU deployment disabled until validated. Have the maintainer check live and cached inputs from the same approved validation clips using the same checkpoint and runtime profile. Report stop reasons, repetition, token caps and grounding checks. Do not touch the test split for development.
- Return changed files, commands, outcomes, compatibility gaps and branch ancestry. Request owner review before any remote action.
