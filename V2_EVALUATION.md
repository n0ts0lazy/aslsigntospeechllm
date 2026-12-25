# V2 benchmarks

17 December 2026 · Local A–D evaluation before fine-tuning · [Separate pilot comparison](V2_TRAINING_STRATEGY.md#pilot-result-on-17-december-2026)

Measure three outcomes separately. How much ASL meaning reaches the English output? Which general language abilities survive adaptation? Can the model still describe ordinary videos and follow changes over time? Report deployment cost alongside each result. A combined average could hide a loss in one of these abilities.

## Run order

| When | Evaluation |
|---|---|
| Before training | Save step-zero outputs on the fixed ASL prompts. Freeze accessible development items for WikiText, HellaSwag, ARC, VATEX and temporal reasoning. Record upstream and compact controls before comparing trained variants. |
| Each pilot epoch | Run the existing 32-prompt ASL check. The first pilot stops after one epoch. During full training use the full ASL validation sets for selection. |
| Shortlisted checkpoints | Repeat the frozen language, translation and captioning comparisons. Check temporal errors, invented details and human judgments. |
| Final comparison | Freeze model and export choices. Evaluate baseline and selected model on each reserved benchmark in one comparison. Report canonical scores only where the canonical protocol was followed. |

## Which model changed?

Capture predictions **before the first update**. Use the [pinned Qwen3.5-9B-Base](https://huggingface.co/Qwen/Qwen3.5-9B-Base/tree/68c46c4b3498877f3ef123c856ecfde50c39f404), the same prompts and the same examples. Keep a separate record for each of the following.

| Snapshot | What runs | Comparison |
|---|---|---|
| A · Original | Original BF16 weights and vocabulary. Lookup and output projection on CPU, decoder blocks on CUDA. Same frozen ASL inputs as B–D. | Upstream weights under the V2 input policy. |
| B · Packed | Full vocabulary with NF4 feed-forward weights, BF16 attention and lookup and output projection on CUDA | B minus A includes both packing and placement effects. |
| C · Compact | Packed model with the 147,456-row vocabulary. Bypass the two ASL blocks and leave LoRA at initialization. | C minus B estimates the effect of pruning. |
| **D · Step zero** | Compact with the seed-42 spatial, temporal and LoRA modules enabled, before any update | D minus C measures the effect of enabling the untrained modules. D is the primary baseline for fine-tuning. |
| **Adapted** | Validated checkpoint using the step-zero configuration | Adapted minus step zero measures training gains and regressions. Also show adapted minus original. |
| Export | Merged high-precision reference, then Q4_K_M and IQ3_M from that same merge, retaining both ASL modules | Report merge, quantization and engine effects separately. Repeat after the custom engine exists. |

The [ASL residuals](train_model.py) start with small nonzero output weights. The initial LoRA output is zero. The native vision encoder, merger, language weights, token embeddings and output head stay frozen during the pilot. The two residual modules and rank-8 query and value adapters train together from the first update.

## Saved comparison

The local report is `runs/evaluation/BASELINES.md`. Its companion `baseline_metrics.csv` contains scores and signed differences in the original units, including percentage points for accuracies. The manifest records each task specification and SHA-256 digests of the outputs. Keep these files and raw predictions local. Preserve A–D when writing results for an adapted checkpoint.

The [runner](eval_baseline.py) uses [fixed panels](eval_prepare.py), [likelihood scoring](eval_tasks.py) and [video decoding](eval_video.py). It takes the task formats from lm-eval 0.4.13 and lmms-eval 0.7.4. All generation is greedy with MTP off. ASL uses the same cached validation tensors for each configuration. Other videos use 32 sampled frames with the same visual feature hashes across runs. This is a local diagnostic comparison. Full ASL validation, external transfer, video ablations and human review remain separate.

Each stage evaluates 32 ASL translations, 48 isolated signs, 299 ARC-Challenge questions, 256 HellaSwag questions, 60 WikiText documents, 80 TempCompass questions, 32 VATEX clips and 40 VideoHallucer pairs. Inference checkpoints each completed item or text batch. The [scorers](eval_metrics.py) run on saved predictions with the local BLEURT-20 PyTorch weights and pycocoevalcap 1.2. Rebuild the comparison on this workstation without loading Qwen or starting training.

```powershell
.\v2.ps1 python eval_report.py
```

The [report builder](eval_report.py) checks IDs, prompts, reference hashes, classifier mapping, model revision, stage consistency and score provenance. It recomputes the ASL corpus metrics and uses 2,000 paired resamples of source videos within each validation dataset. The small panels support pilot diagnostics. Use the full validation sets before making model selection claims.

## General language retention

Use [EleutherAI LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness) with a [model adapter](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/docs/model_guide.md) for text-only and rolling likelihoods. Run the actual adapted decoder with no video placeholders. The current [pilot prompt builder](train_data.py) is specific to ASL. Text tasks need their own native inputs. Reuse each benchmark's task definitions, prompts, scoring and answer parser.

| Benchmark | What it measures | Report |
|---|---|---|
| [WikiText-2 raw](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/wikitext/wikitext.yaml) | Language modeling after pruning | Bits per UTF-8 byte, lower is better. Use identical text, document boundaries and context policy. Report token counts and failed round trips. Token perplexities across different tokenizations can mislead. |
| [HellaSwag](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/hellaswag/hellaswag.yaml) and [ARC-Challenge](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/arc/arc_challenge.yaml) | Everyday continuation and science reasoning | Zero-shot accuracy and length-normalized accuracy using the harness. Good early checks for a Base checkpoint. |

Keep WikiText, HellaSwag and ARC fixed across stages. Use a separate runner for text-only likelihoods.

## General video to English

Use [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) for supported video tasks and the original scorers for caption generation. Video evaluation uses pixels only, with no external audio, subtitles, transcript, title or filename hints. Record visible burned-in captions. Keep video decoding, frame count, timestamps, resolution, prompt and clip order fixed. Compare cached and live inputs separately.

| Benchmark | Task and score | Priority |
|---|---|---|
| [VATEX English](https://eric-xw.github.io/vatex-website/download.html) | Free-form captions against multiple human references. The public validation annotations cover 3,000 clips and 30,000 English captions. Use [caption scoring](https://github.com/tylin/coco-caption) with CIDEr as the headline and METEOR, BLEU-4 and ROUGE-L alongside. Record tokenizer, scorer revision and score scale. | First direct caption test. Freeze the available clip intersection before either model runs. Test references are withheld. |
| [TempCompass](https://github.com/llyx97/TempCompass) | Motion direction, speed, action, event order and attribute changes. Report [multiple-choice accuracy](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/main/lmms_eval/tasks/tempcompass/tempcompass_mc.yaml) per dimension. | First temporal test. Particularly relevant to direction-sensitive signs. |
| [VideoHallucer](https://github.com/patrick-tssn/VideoHallucer) | Unsupported claims about objects, relations, time and events. Use its paired evaluation and category breakdown. | Finalists. Also audit invented details in actual generated captions. |

The [TempCompass implementation](https://github.com/EvolvingLMMs-Lab/lmms-eval/blob/main/lmms_eval/tasks/tempcompass/utils.py) can send unparsed answers to an external judge. Disable outbound judging. Count unparseable answers as incorrect, report the rate and label this a local strict variant. Pin task code before running. Caption metrics and multiple-choice accuracy answer different questions.

## ASL translation and isolated recognition

- Use the [existing validation contract](train_pilot.py) every epoch. Score How2Sign and OpenASL independently, then take the unweighted mean of the two corpus chrF scores for checkpoint selection. Report corpus BLEU-4, validation loss, empty outputs and generation-limit hits. Keep greedy generation, 128 new tokens, a fresh session per clip and MTP off for the primary comparison. Never pass target text to generation.
- The 32 pilot prompts check operation. Run the full 1,739 How2Sign and 223 OpenASL validation sentences for meaningful comparisons. The [selection policy](SELECTION.md) removes overlapping sources and duplicate files. Label all results as Sign2Speech V2 filtered splits. They cannot be ranked directly against [OpenASL paper scores](https://aclanthology.org/2022.emnlp-main.427/).
- After each full validation, the [CPU scorer](epoch_bleurt.py) runs [BLEURT-20](https://github.com/google-research/bleurt/blob/master/checkpoints.md) on saved translations in a separate process with CUDA disabled. It checks the checkpoint and validation manifest digests, scores every example once and averages the two domain means equally. The 32-item baseline comparison stays separate. BLEURT is observational and **chrF** controls checkpoint selection and early stopping. Pair lexical and learned metrics with video review. A [study of SLT metrics](https://aclanthology.org/2026.lrec-1.749/) found fluent hallucinations can fool learned evaluators.
- Use [FLEURS-ASL](https://aclanthology.org/2025.naacl-long.314/) as an external transfer test. For its sentence task use the authors' SacreBLEU `intl` tokenization and BLEURT-20. Keep that BLEU column separate from the local `13a` score. Reserve discourse-level scoring for a model that supports continuous input.
- Compare real video with blank input, a duration-matched wrong clip and reordered frames. Use the same prompt and time budget. Re-encode for true frame reordering. A shuffled cached feature grid tests a different intervention. Report the drop in chrF and unchanged-output rate. Blind fluent ASL reviewers to checkpoint identity and randomize order when assessing meaning, omissions, additions, negation, names, quantities and fingerspelling.
- For isolated words, report exact canonical label accuracy by dataset, macro accuracy across labels, unmapped outputs and coverage. Only report top-5 if a ranked candidate scorer exists. Use the frozen classifier mapping. Keep the 28 duplicated Alphabet examples diagnostic. V1 classifier accuracy is comparable only on the same task, items and label space.

The installed [SacreBLEU](https://github.com/mjpost/sacrebleu) reports these local signatures. Retain them with results.

```text
BLEU  nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0
chrF  nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0
```

## How to report the difference

1. Freeze evaluation IDs, split hashes, model and tokenizer revisions, adapter checksum, runner revision, prompt text, frame policy, precision, scoring version, seed, decoding and context settings. Keep raw outputs and IDs local under `runs/evaluation`. Use a separate evaluation environment for external suites.
2. For each task report baseline, adapted score, signed change in original units, paired 95% confidence interval and sample count. Report accuracy changes in percentage points. Resample the same source videos for both systems, keeping their clips or questions together. For independent text items resample question IDs. Recompute corpus scores and the equal-domain mean on every draw. [SacreBLEU paired tests](https://github.com/mjpost/sacrebleu#paired-significance-tests-for-multi-system-evaluation) are an option for independent segments.
3. Record failures, missing media, invalid answers and truncation. Keep failed generations in the denominator. Predeclare one primary metric per task and acceptable losses before selecting a checkpoint. Treat a wide interval as inconclusive.
4. Measure raw-video time to first token, completion latency at p50 and p95, generated tokens/s, peak VRAM and host RAM separately from cached validation. Test cold and warm runs and concurrency 1, 2 and 4. Recheck MTP output agreement after adaptation. The deployment target remains below 8,000,000,000 bytes of application GPU memory.
5. Keep the 3,286 ASL sentence test examples sealed until decisions are frozen. Evaluate the predeclared baseline and selected export together once. Keep other benchmark test sets out of checkpoint selection. Report subset coverage whenever canonical data or scoring differs.

The [GPU preflight](V2_TRAINING_STRATEGY.md#full-update-and-generation-checks) measures execution and generation behavior separately from model quality.
