# Inference Engine · feedback for the developer

Please consolidate the work under one branch, fix the engine issues below, and connect our epoch 12 snapshot. Keep the change open for review. Do not merge to main. The current app is a useful mock upload harness. A frame count is the only bundled output so far.

## Branch ownership

Use **Inference Engine** as the title and **inference-engine** as the Git branch. Git rejects spaces in ref names. The reviewed sequence is main ebccb71 → inference-mock-cli 584dbee → inference-sessions 2ae08ba → inference-demo 4015298. The last tip already contains the earlier two commits. Please retain that history once, resolve your own conflicts with current main on the consolidated branch and rerun tests. At review time main was an ancestor and there were no existing upstream conflicts. The maintainer's local changes have not been published.

After publication is authorized, confirm that the consolidated remote branch contains all three current remote tips and the tests pass. Then please delete **inference-mock-cli**, **inference-sessions** and **inference-demo** on the remote and clean up local copies you own. If any tip has moved, preserve its work first. Do not delete a branch that contains unique changes. Do not change the maintainer's worktree. No push, deletion or merge is authorized by this draft.

## Two private ZIPs for development

Use this delivery note after the maintainer uploads both archives.

> dev shared model file via a google drive link

The same private handoff includes the companion dataset. Both links are pending manual upload. Keep the links and all files outside Git. Verify each ZIP before unpacking into separate directories.

| ZIP | Contents | SHA-256 |
|---|---|---|
| Sign2Speech-V2-epoch12.zip | One model.safetensors plus compact tokenizer, configuration, bundle.json, prompt fixture, README and license. Requires a custom V2 loader. | `0fc7c57aa5af10ed0455a76829b5fdf37c59197db66d07291299bbfbc65d0482` |
| Sign2Speech-V2-How2Sign-dev.zip | 7,079 original front-view sentence clips. The ZIP includes input lists, split details, separate scoring references and verify.py. | `dfe63cab7d739e8c1474972910a0ee003305fb9c7281ebfafd3d7a14e1315243` |

### Using the clips

Run `python -B -X utf8 verify.py` in the dataset directory. Use the original MP4 at each manifest path as the only model input. Start with smoke12.jsonl for a quick check. The two panels are subsets of their respective pools.

| Purpose | Input list | Use |
|---|---|---|
| Translation quality | validation.jsonl | All 1,739 How2Sign validation clips across 115 source videos. Generate independently, save outputs, then join scoring/references.jsonl by ID. Report How2Sign metrics separately. |
| Performance and reliability | load_only.jsonl | 5,340 training-split clips across 2,191 other source videos. Start with stress32.jsonl. Use only for timing, queue and memory checks. No references included. Never score these clips. |

For full validation use the local CLI or launch the demo with `--max-duration 75`. Clip `v00530` runs for 71 seconds. It returned `input_too_long` at the default 60 seconds and passed CPU preprocessing at 75. Keep the full clip and report failures explicitly.

No final-test examples are included. Use for noncommercial research and retain the dataset README and attribution. Credit Amanda Duarte et al., How2Sign, CVPR 2021. [Dataset and terms](https://how2sign.github.io/) · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

The selected snapshot is epoch 12, step 12,000. It had the highest equal-domain validation chrF through epoch 14 (17.7105, BLEU 1.3252). This is a development model. On 1,962 validation examples, 297 repeated a four-word sequence at least three times and 124 reached the output limit. These groups may overlap. Preserve raw output for evaluation, report stop reason and repetition, and avoid automatically speaking incomplete or mock output.

## CPU findings and acceptance tests

The latest tip passed 27 engine tests and 19 media/CLI tests. A separate four-client run preserved ordering and isolated corrupt clips in 12 independent sessions with 48 inputs and queue capacity three. The following probes exercised behavior outside those tests.

| Priority | Evidence | Requested change and passing condition |
|---|---|---|
| P0 | At 30 fps the six-frame fixture's final pair became 0.2 seconds instead of the training prompt's 0.1. RGB and indices matched on five fixtures. | Keep unrounded times in media.py. Round only for display. Require exact IDs, masks and positions from fixture.json, including variable-rate and duplicated-frame regression tests. |
| P0 | Reset and idle expiry removed the session from lookup but left RGB reachable in memory. The next request released it. | In engine.py detach settled jobs from sessions, release dispatcher loop references and clear retired turns. A weak reference must clear after worker completion even with a previous ticket held and no next request. Test reset, TTL and shutdown. |
| P0 | Editing result.media.timestamps_seconds changed stored conversation history. | Defensively copy metadata or use immutable values. Prove that modifying a caller's result cannot affect future input. |
| P0 | An injected unexpected exception escaping prepare_clip left the ticket pending and occupied a slot. Ordinary corrupt clips already work. | Observe decoding future failures and settle exactly once with a safe error. Test failure, cancellation race and successful reuse of a capacity-one queue. |
| P0 | A synthetic BackendUnavailableError exposed the raw exception marker and path in the response. | Map backend failures to fixed public messages and safe codes. Test CLI and UI with a private sentinel. Keep raw paths, video, prompt and output out of logs. |
| P1 | A second same-session caller inserted a turn between clips submitted together. The first call saw history lengths 0 and 2. | Serialize per-session group admission including queue waits, preserving cancellation and reset. Reproduce with a controlled scheduling gap. Require consecutive turns and fairness for other sessions. |
| P1 | Cancelling a running backend settled its ticket while the next decoded job still waited. The frame budget also allows oversized singletons by design. | Add cooperative deadlines, per-token cancellation and hard model limits. Verify successor progress and bounded shutdown. Separate a soft batch target from hard per-request memory and complete token budgets. |
| P1 | NaN duration and context limits and fractional batch counts passed construction. | Require positive finite numbers and strict positive integers for counts. Reject booleans, NaN, infinity and fractional counts before launching workers. Bound dimensions and decoded pixel work. |
| P1 | Mock history is supplied but ignored. Conversation quality has never been established. | Describe history as supplied only. Disable conversation for the first model backend. Disclose RAM retention. Test identical concurrent uploads, failed ownership transfer, abandoned tabs and cleanup. These upload cases are review risks, outside the engine-only probes. |

See AGENT_INSTRUCTIONS.md for the implementation sequence. Return a reviewable diff, test evidence and remaining limitations. Leave production deployment and merge decisions with the maintainer.

## Local export verification

ZIP size is 17,246,031,435 bytes. SHA-256 is `0fc7c57aa5af10ed0455a76829b5fdf37c59197db66d07291299bbfbc65d0482`.

All ZIP members passed read-back checks. The maintainer strictly restored 804 tensors and ran a two-frame synthetic clip through vision, the trained residuals, the decoder and a cached second step on CPU. Both the V2 reference and an external test adapter using the branch engine emitted [2665, 13]. The adapter is local test code. The published branch still bundles only the mock. Stored MLP precision was used. This test does not establish translation quality or equivalence to the training runtime's NF4 execution.

The inference branch's generate method rejected the newer guard keyword. The branch smoke test used the older signature. Add cancellation support explicitly before enabling real workloads.
