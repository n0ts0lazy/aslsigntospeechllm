# Qwen3.5-9B Base vocabulary audit · 15 December 2026

[Audit code](audit_vocab.py) · [Model revision](https://huggingface.co/Qwen/Qwen3.5-9B-Base/tree/68c46c4b3498877f3ef123c856ecfde50c39f404)

## Measured coverage

| Training text | Rows | Token occurrences | Unique token IDs |
|---|---:|---:|---:|
| How2Sign | 31,046 | 650,279 | 16,616 |
| OpenASL | 69,693 | 1,215,856 | 30,564 |
| ASL Citizen labels | 40,154 | 109,032 | 1,363 |
| WLASL labels | 11,938 | 17,116 | 2,092 |
| MS-ASL labels | 892 | 1,876 | 180 |
| Alphabet labels | 87,000 | 87,000 | 29 |

The 100,739 references use 34,031 distinct IDs. Across 240,723 rows including raw auxiliary labels, the union is 35,552. Only training manifests were used. Labels are a vocabulary safeguard, not sentence targets.

| Rows | Mismatched training rows | NFC decode errors | Estimated Q4_K_M saving | IQ3_M saving |
|---:|---:|---:|---:|---:|
| 39,815 | 0 | 0 | 1,181 MB | 1,068 MB |
| 65,536 | 0 | 0 | 1,035 MB | 936 MB |
| 98,304 | 0 | 0 | 850 MB | 768 MB |
| 131,072 | 0 | 0 | 664 MB | 600 MB |
| **147,456** | **0** | **0** | **571 MB** | **516 MB** |

Every candidate passed 39 extra token-sequence probes including the raw chat template, video, reasoning and tool markers. Compare token sequences after mapping compact IDs back to original rows. Encoded raw strings without automatically adding specials. These are in-memory tokenizer tests. No checkpoint, generated output, rendered multimodal conversation or quality benchmark was tested.

## Selection

Keep all 457 BPE primitives, all 276 tail slots (33 configured additions and 243 reserved rows), observed IDs and every recursive merge parent. This gives 39,659 slots before probes and 39,815 with probes, the smallest tested configuration under this conservative policy. Fill remaining slots by ASCII, then tokens without non-Latin letters, then partial-byte or replacement-character decodes, then other scripts. Within groups use original ID order and keep merge dependencies together.

The chosen 147,456 rows preserve all 127,786 ASCII tokens, all 15,418 other tokens with no non-Latin letters, all 953 replacement-character decodes and 3,023 other-script tokens. All 100,864 removals contain non-Latin letters under this Unicode heuristic. Script is an imperfect proxy for language. The 131,072 variant preserves every ASCII token but only 2,640 of the 15,418 second-group tokens. Smaller variants drop even some ASCII. Rare names and multilingual history could use more tokens or change predictions. Removing output rows changes softmax probabilities.

Map array index = new ID, value = original ID. For example the video token moves from 248057 to 147193. Remap both weight matrices and all consumers together. Packed row estimates use 5,664 bytes per removed row pair in [Q4_K_M](https://huggingface.co/mradermacher/Qwen3.5-9B-Base-GGUF/tree/main) and 5,120 in [IQ3_M](https://huggingface.co/mradermacher/Qwen3.5-9B-Base-i1-GGUF/tree/main) from GGUF tensor offsets. Recheck actual exports.

## Reproduce locally

With the pinned tokenizer and local training selection available, run `.
2.ps1 python audit_vocab.py` from the repository root. The script writes the audit results and candidate row maps under the ignored .cache/vocabulary directory. Keep those files local. See [offline checks](README.md#offline-trainer-checks) for processor and target verification.
