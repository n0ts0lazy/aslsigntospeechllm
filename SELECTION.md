# V2 dataset selection | 14 December 2026

All outputs live under `E:\Sign2Speech\dataset\V2.0\selection`. The two scripts read existing manifests and write a separate, reversible selection. Media and official splits stay unchanged. No training has started.

File names below refer to local outputs of [selection](build_selection.py) and [verification](verify_selection.py). Generated manifests and mappings stay local.

## Verified snapshot

| Task | Train | Validation | Test | Diagnostic |
| --- | ---: | ---: | ---: | ---: |
| Isolated words | 52,984 | 13,693 | 35,334 | 0 |
| Continuous sentences | 100,739 | 1,962 | 3,286 | 0 |
| Alphabet | 87,000 | 0 | 0 | 28 |

The audit accounts for 327,031 media rows, of which 295,026 are selected including diagnostics. The remaining 32,005 have explicit reasons in `excluded.csv`. Multiple flags can apply to one row. Missing annotations are included in that count. The separate ASL-LEX lookup has 2,723 codes.

Use the JSONL files by task and split. Each path is relative to the shared dataset directory. A non-null member locates media inside a ZIP. The dataset name and one-based line number link back to the full input manifest. The word, alphabet and sentence tasks have distinct target spaces. ASL-LEX supplies vocabulary evidence.

## Duplicate policy and evaluation

Keep different recordings of the same sign. Among byte-identical files with agreeing labels, retain a single eligible copy with priority test, validation, then training. Hold back all 1,877 rows in 846 conflicting hash groups. Preserve the supplied Alphabet collection and use its 28 repeated test examples as diagnostics only.

To prevent source leakage, reserve each eligible shared video source for the highest-priority split that contains it. Do not move rows between the original splits. This excludes 25,593 OpenASL rows, leaving 69,693 train, 223 validation and 944 test sentences. These scores will need to be distinguished from official-split benchmarks. The main cost of the strict selection is reduced validation coverage. See `source_overlap.csv` and `duplicates.csv`.

The independent checks (`verified.json`) found no repeated hashes or shared tracked sources across active splits. They checked source-manifest joins, membership of paths and ZIP entries, classifier round trips and coverage. Different encodes of the same performance can escape SHA-256. Source IDs use known video IDs or URLs where available, otherwise clip identity. Identities across different datasets have not been reconciled. Within WLASL, 113 signer IDs span splits. ASL Citizen and MS-ASL have zero within-dataset signer overlap. Report per-dataset results and keep ASL Citizen as a signer-independent reference.

## Word mapping and sampling

Use `classifier.json` word_classes in ID order. Save mapping_sha256 with future checkpoints and reject a mismatch at inference. Retain the full file alongside every trained model. Do not reconstruct class order from directory names or local IDs. Read `vocabulary.csv` for source IDs and lexical evidence.

There are 3,691 contiguous training IDs, 3,599 validation IDs and 3,470 test IDs. The WLASL label "put off" has no surviving training example and maps to null. Twelve labels have one training example. See class coverage (`class_coverage.csv`).

The 1,144 provisional joins require a one-to-one match with an ASL Citizen gloss, a unique Citizen code link and agreement with both ASL-LEX entry and lemma after limited case and spacing normalization. This is lexical evidence only. Confirm sign identity before treating these as a linguistically verified vocabulary. Numbered variants stay distinct. Another 240 candidate groups stay separate. See gloss matches (`gloss_matches.csv`).

Default to one pass over unique examples. For a training-only experiment, optional_sampling_weight gives each isolated clip weight 1 / sqrt(training count for its class). A weighted sampler with replacement may repeat examples without copying files. Use fresh, sign-preserving transforms on repeat draws. Compare against uniform sampling. Never apply this weighting to validation or test. Repetition cannot supply missing signer diversity.

Single-frame sentences, WLASL source-frame discrepancies, two MS-ASL timing exceptions and empty token targets are held back. Other brief sequences are recorded in `review.csv`. How2Sign RGB remains usable when a preview fails. Check pose_count_matches before pairing modalities and verify temporal alignment separately.

## Reproduction

Run from `E:\Sign2Speech\V2.0` using the completed intake snapshot.

```powershell
.\.venv\Scripts\python.exe -B -X utf8 build_selection.py
.\.venv\Scripts\python.exe -B -X utf8 verify_selection.py
```

Two successive builds reproduced the same mapping digest. Keep the input manifests unchanged when comparing builds.
