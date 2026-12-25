# Sign2Speech V2 · ASL transformer release roadmap

## Release target

The end goal is general ASL input with two distinct tasks. **Transcribe** returns the signer’s meaning in English, including questions as questions. **Respond** uses the signed input and the user's conversation context to answer or ask for clarification. Preserve a way to inspect the transcription independently. Evaluate the two tasks separately with unseen signers, everyday topics, names, fingerspelling, negation, numbers and ambiguous signs. Use signed questions with reviewed answers and multi-turn examples for response training and evaluation. Translation scores alone cannot establish conversational readiness.

Ship a **multimodal ASL-to-English transformer** that takes a continuous ASL video and generates English text. Publish versioned, downloadable weights on the Hugging Face Model Hub and a public Hugging Face Space that loads those weights and translates an uploaded clip. Support simultaneous pre-segmented clips, variable batching and persistent conversation history. Webcam streaming and speech output can use the same interface later.

## Current milestones

1. **Reference pipeline.** The [training selection](SELECTION.md) and frozen visual extraction are complete locally. The [original baseline](V2_NOTES.md) measured isolated signs. Continuous sentence translation needs its own evaluation.
2. **Joint training.** The train-only memorization and input-swap check passed. The [pilot review](review_pilot.py) checks the saved predictions and recovery state before [full training](README.md#full-training).
3. **Parallel product development.** Follow the [engineering guide](teammate.md) for CPU inference, request scheduling, session handling, media validation, the demo and release tooling. Use synthetic inputs. Dataset work, model training, export and translation quality evaluation remain with the maintainer.
4. **Integration.** Compare a pinned release bundle with its reference outputs through the CLI and Gradio interface. Verify the custom blocks, tokenizer, hardware budget, failure handling and session isolation.
5. **Release.** Resolve permissions and hosting costs. Check clean installation, rollback and the signed-out user flow before publication. Keep private artifacts out of Git.

## Model and training path

The [15 December architecture](V2_ARCHITECTURE.md) adds English-focused vocabulary pruning, joint spatial and temporal modules from step one, reasoning, native context by default, configurable session history and simultaneous video inference. Start with [147,456 rows](VOCABULARY.md). Test Q4_K_M first and IQ3_M second. Long-context use under 8 GB GPU memory requires validating host-backed cache execution. [Compare budgets](V2_VRAM_PLANNER.html).

Follow the [training strategy](V2_TRAINING_STRATEGY.md) from processor parity and local memory checks through a one-epoch pilot. Review results before a full run. The [verified selection](SELECTION.md) defines the current split counts.

## Release acceptance

- **Translation.** Fix quality targets from the validation pilot before opening the test set. Score corpus-level chrF and BLEU, count failed or empty translations, and have competent ASL reviewers check meaning on a consented sample with representative signers. Report results by domain. Keep official OpenASL split numbers separate from source-disjoint scores. Test blank or unrelated input and verify that the app handles it without presenting a confident translation.
- **Serving.** Set a clip-length limit and p95 warm response target after the hosting pilot. Measure cold start, uploads, decode and generation, and run at least a small concurrent request test. Confirm costs and required account eligibility through HF before selecting hardware.
- **Artifacts.** Document the exact loading command, valid video formats, example output, training provenance, license, evaluation results, supported conditions, limits and credits in the model card. A model card and release checks are the documentation deliverables. [Hugging Face model uploading](https://huggingface.co/docs/hub/models-uploading) · [Model cards](https://huggingface.co/docs/hub/model-cards)
- **Permissions.** MIT is the intended code license. Track the base encoder, decoder, tokenizer, training data and sample clips individually. The current records leave MIT release of weights trained with How2Sign, OpenASL and ASL Citizen unresolved. Close this in parallel with the pilot. If permission for the intended release stays unresolved, build the public candidate from verified inputs and upstream models. If the eligible data is insufficient, obtaining suitable licensed or consented sentence data is on the critical path to the public model. [How2Sign terms](https://how2sign.github.io/) · [OpenASL terms](https://github.com/chevalierNoir/OpenASL#license) · [ASL Citizen terms](https://www.microsoft.com/en-us/research/project/asl-citizen/dataset-license/)

## Hugging Face hosting

| Deliverable | Deployment choice |
| --- | --- |
| **Model Hub** | One versioned repo for weights, processor, tokenizer, config, example and model card. Keep the loader explicit for the custom video path. If using Transformers AutoClass for custom code, document the required loader and pin the revision when loading it. [Custom Transformers models](https://huggingface.co/docs/transformers/custom_models) |
| **Public Space** | Gradio with a pinned model revision. Benchmark CPU Basic if a compact model is fast enough and the account qualifies for the Space. If GPU is needed, try eligible ZeroGPU or a community GPU grant, with a paid GPU Space as the budgeted fallback. Check cold starts, quotas, dependency compatibility and inactivity sleep before committing. [Spaces overview](https://huggingface.co/docs/hub/spaces-overview) · [ZeroGPU](https://huggingface.co/docs/hub/spaces-zerogpu) · [GPU Spaces and grants](https://huggingface.co/docs/hub/spaces-gpus) |
| **Managed API, if needed** | Add a Hugging Face Inference Endpoint with a custom handler or container if you need independently managed API capacity. Put the same video preprocessor and model call behind it. Set scaling and cold-start behavior from the budget and traffic. [Inference Endpoints setup](https://huggingface.co/docs/inference-endpoints/guides/advanced) |
