# Sign2Speech V2 architecture decision

21 December 2026 · V2 Base selection after the current run · QLoRA on all 96 feed-forward projections

[Training strategy](V2_TRAINING_STRATEGY.md) · [Vocabulary audit](VOCABULARY.md) · [Memory planner](V2_VRAM_PLANNER.html) · [Roadmap](V2_ROADMAP.md)

## V2 Base and subsequent models

**Sign2Speech V2 Base** will be the checkpoint with the highest validated, equal-domain chrF across the current run when its 18-epoch curriculum concludes. An earlier epoch can win. The [selection and recovery procedure](V2_TRAINING_STRATEGY.md#selecting-v2-base) covers the end of the run and any earlier completion under the existing phase rules. The selected model becomes a fixed reference for all later experiments. The original Qwen3.5-9B-Base remains the upstream weight source.

V2 Base consists of the pinned Qwen revision, compact tokenizer and row maps, matching processor and classifier, both learned visual residuals and every trained decoder adapter. The local training bundle depends on the frozen upstream weights. Keep the unmerged representation for continued training and derive deployment exports separately.

### Layer map

The [current model](train_model.py) trains 16,872,576 parameters. Its spatial and temporal residuals account for 15,758,464. Rank-8 LoRA on the query and value projections of eight full-attention blocks accounts for the remaining 1,114,112. Decoder indices below are **zero-based**. Inspect the pinned configuration and tensor names before enabling any new target.

**What the optimizer updates.** The local checkpoint headers give the following counts. For one bias-free projection, rank-8 LoRA learns `8 × (input width + output width)` parameters. The underlying matrix stays frozen. A low-rank update can change its effective output without independently training every weight.

| Decoder projections | Blocks | Matrices | Frozen weights | Trainable adapter parameters now |
|---|---:|---:|---:|---:|
| BF16 queries, 4,096 → 8,192 | 8 | 8 | 268,435,456 | 786,432 |
| BF16 values, 4,096 → 1,024 | 8 | 8 | 33,554,432 | 327,680 |
| NF4 feed-forward gate, up and down, 4,096 ↔ 12,288 | 32 | 96 | 4,831,838,208 | 0 |

The queries and values share the same eight blocks. Only those 16 projections have LoRA in the current run. The [next stage](V2_TRAINING_STRATEGY.md#layer-by-layer-fine-tuning) trains **all 96 feed-forward adapters together**. Each projection gets independent rank-8 A and B matrices with alpha 16 and dropout 0.05. Each pair adds 131,072 parameters. Each projection family adds 4,194,304 across 32 blocks.

**Post-Base optimizer scope is 12,582,912 parameters.** The 16,872,576 learned parent parameters stay frozen and active, bringing the total learned state to 29,455,488 parameters. The 4,831,838,208 feed-forward weights remain packed in double-quantized NF4 with BF16 compute. The resulting decoder has adapters on 112 projections across 32 blocks.

| Component in execution order | V2 Base | First post-Base stage |
|---|---|---|
| Native vision tower and merger | Frozen, producing the cached BF16 grid | Reuse the signed 32-frame grids |
| Spatial then temporal residual | Both learned jointly | Freeze both at the selected checkpoint |
| Full-attention blocks 3, 7, 11, 15, 19, 23, 27, 31 | Existing `q_proj` and `v_proj` adapters | Freeze learned deltas and disable their dropout |
| Other 24 decoder blocks | Frozen linear attention | Keep recurrent attention unchanged |
| Feed-forward layers in blocks 0–31 | Frozen double-quantized NF4 weights | Train `gate_proj`, `up_proj` and `down_proj` adapters in every block |
| Input and output tables, MTP | Frozen compact tables, optional draft layer | Preserve row order, special tokens and draft compatibility |

**Cache boundary.** The stored grid sits after the native vision merger and before both ASL residuals. The [staged plan](V2_TRAINING_STRATEGY.md#layer-by-layer-fine-tuning) can reuse it through the decoder experiments. Gradients for a changed vision block or merger require source video or compatible inputs captured upstream of that block. Use a separate feature signature and revalidate the new path. Preserve the original cache for comparison and rollback.

**Inheritance.** The isolated [adapter implementation](qlora_layers.py) checks the 96 packed tensor shapes and all inherited attention targets. It restores the parent before freezing it, initializes new B matrices at zero, and saves the frozen parent modules alongside the 192 new trainable tensors. Confirm initial output parity and reload parity on hardware before promotion. For export apply accepted Q/V and MLP deltas once to the matching high-precision weights, retain both ASL residuals, then quantify the effect of Q4_K_M or IQ3_M. Recheck the complete runtime footprint.

**Efficiency.** The candidate training path keeps BF16 activations, independent dropout masks and FP32 optimizer leaves. It expresses expansion, scaling and residual addition with `addmm`. Evaluation can pack the gate and up input projections together and cache the BF16 adapter weights for that pass. The [cost model](QLORA96.md) distinguishes operation counts, measured parent timings and unverified speed estimates.

Measure transcription and conversational response independently. Compare responses to a signed question with responses to its verified English transcript under the same history. Add response-specific instruction tuning only if that comparison identifies a gap. Retain the [inference memory target](#inference-memory) for every candidate.

## Decision

The active run uses 147,456 rows, including 243 reserved rows, down from 248,320. Epoch 6 telemetry recorded a whole-device peak of 15.37 GiB during training and 15.61 GiB during validation. The PyTorch allocator's peak reservation was 13.60 GiB. The trainer retains optimizer state during validation and reads cached video features. A live inference engine has different costs, including video encoding and conversation state.

Keep the general ASL transcription and response goals together when assessing vocabulary coverage. The two 4,096-wide BF16 tables now take 2.25 GiB combined. Another cut to 131,072 rows saves 256 MiB in BF16, an estimated 88.5 MiB in Q4_K_M or 80 MiB in IQ3_M. Keep 147,456 until measurements on a deployed build justify a change. Test names, fingerspelling, everyday questions and multi-turn answers before promoting a smaller vocabulary. If training memory becomes tight, the existing CPU embedding path can move the 1.125 GiB input table off the GPU without changing token IDs. It can cost throughput.

Use [Qwen3.5-9B-Base](https://huggingface.co/Qwen/Qwen3.5-9B-Base/tree/68c46c4b3498877f3ef123c856ecfde50c39f404) with a **147,456-row English-focused vocabulary** as the first candidate. Keep the original checkpoint and tokenizer as reference. Compare 131,072 rows only if memory requires it. Prefer Q4_K_M, then IQ3_M from the same adapted model. Keep the existing Q8 vision budget. No new per-layer precision scheme, layer deletion, attention pruning or embedding tying.

- **Video** — accept multiple simultaneous videos and variable batches. Decode and preprocess concurrently. Preserve timestamps, aspect ratio, both hands, face and upper body. Batch compatible lengths with masks. Measure GPU batching against separate streams for latency and throughput. Keep each video's positions and session state isolated unless explicitly grouped in one conversation.
- **Joint architecture from step one** — the current run trains the spatial and temporal residuals together with decoder LoRA from the first update. Preserve native token count, order, visual delimiters, positions and the 4,096-wide decoder input. Measure activation cost independently. Package both residuals with a compatible runtime since stock GGUF alone cannot execute them.
- **Conversation** — preserve reasoning, generation controls, tool and chat markers, multi-turn history, sampling and stop semantics. Use the native template with remapped IDs. Store per-session message history and visual references, support explicit reset and never discard prior turns silently. Keep optional generation components available and profile their extra memory when enabled. Preserving controls does not establish reasoning or chat quality for a Base checkpoint.
- **Context** — native [262,144-token limit](https://huggingface.co/Qwen/Qwen3.5-9B-Base/blob/main/config.json) by default, configurable at inference with 131,072 as an optional half-length setting. No fixed short cap. Budget the actual prompt, full history, processed video, reasoning and output together. Allocate on demand where supported. Preserve all requested history up to the configured limit. Report overflow explicitly. Testing short clips does not reduce the configured maximum.

### Custom inference engine and comparison runtime

The custom Sign2Speech inference engine is planned and has not been implemented. The current PyTorch and Transformers evaluation loop measures only the pilot decoder with cached features. Once the adapted model is ready, build and validate the engine against a bundle containing both ASL blocks, merged LoRA weights, the compact tokenizer and the matching processor.

Consider llama.cpp as a future comparison baseline. Pin the build and quantization and compare the same inputs, session state and generation limits. Report end-to-end video latency separately from decoder-only latency. If the comparison runtime cannot run the ASL blocks, use the same post-block embeddings where supported or label it as a base-model comparison. Verify translation quality, first-token latency, generation speed and peak memory. Compare MTP off and on separately, where supported.

### Multi-token prediction

The pinned checkpoint includes one MTP draft layer with 15 BF16 tensors, 243,290,624 parameters and 464.04 MiB of weights. The configuration sets `mtp_use_dedicated_embeddings` to false. Keep the original draft tensors available with the original checkpoint. Vocabulary pruning does not require deleting this layer.

The [PyTorch draft path](qwen_mtp.py) loads the frozen MTP layer on demand and reuses the compact input table, output head and reserved-row suppression. It pairs each decoder hidden state with the following embedding, following the [Qwen3.5 MTP projection](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_5_mtp.py). The target decoder verifies speculative tokens. A rejection rolls back attention, convolution and recurrent state. The ASL loss still uses the next token at each supervised position.

[GPU comparisons](V2_TRAINING_STRATEGY.md#full-update-and-generation-checks) found faster paired verification but different results on five of 32 validation prompts. Serial verification agreed on all prompts and was slower. Keep ordinary greedy validation by default. Both MTP modes are available for controlled experiments. The local llama.cpp build 10603 advertises [draft-mtp](https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md). Compact export and custom-engine support still require independent verification.

## Inference memory

Strict application GPU peak below 8,000,000,000 bytes. Report total host RAM separately. A fully GPU-resident native-length session is infeasible at this limit with FP16 KV. Test explicit CPU-backed cache paging or split attention execution for long sessions, with bounded GPU buffers, bulk prefill in chunks and per-session accounting. Moving idle history alone cannot solve active attention memory. Confirm backend support and benchmark transfer latency. If offload is unavailable or too slow, document the unsupported combination. Do not silently reduce context, evict history or claim compliance.

The eight full-attention layers use 2 × 8 × 4 KV heads × 256 × 2 bytes = 32 KiB per resident token per sequence at FP16. Allow about 50 MiB per sequence for recurrent and convolution state. Additional copies, beams, speculative state and workspaces can raise the peak. Sample budgets below use 147,456 rows, packed weights, native Q8 vision, 16M extra parameters, 2 GiB runtime and all active KV on GPU. Decimal GB. Runtime is a placeholder, especially for concurrent prefill.

| Active tokens per session | Sessions | Q4_K_M | IQ3_M |
|---:|---:|---:|---:|
| 4,096 | 1 | 8.048 | 6.889 |
| 4,096 | 2 | 8.235 | 7.076 |
| 65,536 | 1 | 10.061 | 8.903 |
| 131,072 | 1 | 12.209 | 11.050 |
| 262,144 | 1 | 16.504 | 15.345 |

Estimate individual requests using the planner. Check cold load, simultaneous vision, prefill, decode and repeated sessions. Count allocator reserves, retained features and transition peaks. Profile target hardware and explicit paging separately from uncontrolled shared GPU memory spill. Keep Q4_K_M if it meets measured peak, quality and latency gates, otherwise test IQ3_M. Neither export is certified.

## Local constraints and inputs

The workstation has a 16 GiB RTX 4070 Ti SUPER, a Ryzen 9 7900X, 24 logical processors and approximately 63 GiB usable system memory. Read shared inputs from `E:\Sign2Speech\dataset` and the training cache from `G:\sign2speech\dataset\V2.0`. Validation and test use separate frozen feature caches under `E:\Sign2Speech\dataset\V2.0\features`. Training uses adaptive batches with no fixed reserve and keeps real out-of-memory recovery. For other jobs keep 2.2 GiB VRAM and 20 GiB RAM available. The [capacity probes](CAPACITY.md) used synthetic inputs. Measure peak memory on real examples before scaling.

The [verified selection](SELECTION.md) contains 31,046 How2Sign and 69,693 OpenASL training sentences. The median clip lengths are 126 and 207 frames respectively, and the 95th percentiles are 426 and 586. Use timestamps and an explicit duration policy. A 16-frame prefix would miss much of many sentences. OpenASL's saved clips play at 25 fps but the intermediate frame count can reflect another source rate. Use frame order and original time spans when comparing domains. Audit alignment before claiming real-time timing. Source-disjoint validation contains 1,739 How2Sign and 223 OpenASL sentences. Report them separately. Keep the 3,286 test rows sealed for final evaluation. The [training strategy](V2_TRAINING_STRATEGY.md) uses isolated signs and alphabet stills as auxiliary tasks with separate prompts. The word classifier and alphabet IDs are never used as language-model token IDs.

<details>
<summary>Archived Qwen3-8B and earlier comparisons · superseded</summary>

## Architecture revision · 14 December 2026

**Target [Qwen3-8B-Base](https://huggingface.co/Qwen/Qwen3-8B-Base) with a shared SigLIP 2 visual tower and a custom ASL temporal encoder.** Keep 4B as the first fallback and the original 1.7B Medium as the smaller control. This replaces the previous 0.6B starting point. No implementation or training decision is implied beyond the capacity assumptions below. [Interactive budget](V2_VRAM_PLANNER.html) · [Roadmap](V2_ROADMAP.md)

### Capacity decision

Use a strict limit of **8,000,000,000 bytes (7.451 GiB)** for the complete local inference process on GPU. Count the encoder, decoder, custom layers, all caches, transient allocations, CUDA context and allocator reserves. Track system RAM separately. Assume batch one, one beam, no CPU weight offload and a prepacked deployment file. A smaller card must also have sufficient available memory.

| Dense Base checkpoint | Decoder Q4_K_M GiB | 512-token KV MiB | Estimated peak budget GiB | Role |
|---|---:|---:|---:|---|
| [Qwen3-8B-Base](https://huggingface.co/Qwen/Qwen3-8B-Base/tree/49e3418fbbbca6ecbdf9608b4d22e5a407081db4) | [4.68](https://huggingface.co/mradermacher/Qwen3-8B-Base-GGUF) | 72 | 7.07 | Primary, conditional on profiling |
| [Qwen3-4B-Base](https://huggingface.co/Qwen/Qwen3-4B-Base/tree/906bfd4b4dc7f14ee4320094d8b41684abff8539) | [2.33](https://huggingface.co/mradermacher/Qwen3-4B-Base-GGUF) | 72 | 4.72 | Fallback |
| [Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base/tree/ea980cb0a6c2ae4b936e82123acc929f1cec04c1) | [1.03](https://huggingface.co/mradermacher/Qwen3-1.7B-Base-GGUF) | 56 | 3.41 | Medium control |
| [Qwen3-14B-Base](https://huggingface.co/Qwen/Qwen3-14B-Base/tree/0b0bd3732e2c374d483664439ea334928b65f304) | [8.38](https://huggingface.co/mradermacher/Qwen3-14B-Base-GGUF) | 80 | 10.78 | Exceeds budget |

The decoder column uses published community GGUF file sizes as proxies for packed weight storage. Recalculate from our eventual export. Restrict this comparison to dense Qwen3 Base with about four-bit weights or higher. More aggressive compression would need a separate quality assessment.

**8B breakdown** — 4.6825 GiB decoder + 0.1730 GiB vision + 0.1490 GiB custom layers + 0.0703 GiB KV + 2.00 GiB allowance = **7.075 GiB (7.60 GB)**. The remaining margin is about 404 MB. The 2 GiB is an assumption for frame buffers, intermediate features, visual and decoder activations, scratch space, runtime and fragmentation. A backend retaining both embeddings and the output head at 16 bits would budget about 7.95 GiB even with ideal four-bit packing elsewhere. That fails the limit.

### Architecture contract

- **Input** — one continuous, pre-segmented RGB clip. Sample by time, initially 8 fps. Process up to 64 frames per window in small batches. Use ordered, overlapping windows with timestamps and masks for longer clips. Never discard the end of a sentence silently.
- **Vision** — one [SigLIP 2 B/16](https://huggingface.co/google/siglip2-base-patch16-224) vision tower, 92.88M parameters at 16 bits. Preserve upper-body context, both hands and facial detail through spatial pooling. Reuse the same tower sequentially for any extra crops. Release patch buffers after pooling.
- **Custom ASL encoder** — budget up to 80M parameters in 16 bits for spatial fusion, temporal attention, sequence compression and projection together. Start with 64 visual tokens per window. Compress across windows into at most 256 ordered tokens per sentence. Evaluate long clips separately for lost detail. Bound retained state and release expired features.
- **Dense decoder** — project continuous visual tokens directly into Qwen's input space (4,096 dimensions for 8B, 2,560 for 4B or 2,048 for Medium). Reserve 64 tokens for instructions and delimiters plus 192 generated tokens. Total maximum 512 including vision. Surface overflow explicitly. Reset state between clips. No intermediate word classifier.
- **Runtime** — the backend must accept external embedding sequences, use matching token IDs and positions, and keep the packed decoder resident without an extra full-precision copy. Verify this integration against a reference before selecting an engine. The complete 8B configuration has up to 8.364B parameters.

### Conditions for confirming 8B

The RTX 4070 Ti SUPER reported 16,376 MiB total and 8,018 MiB free at revision time. Local feasibility assumes a quantized frozen decoder with trainable adapters and custom ASL layers, plus cached frozen vision features. [Quantized adaptation](https://huggingface.co/docs/peft/en/developer_guides/quantization) uses a separate training representation. For orientation, 5.95 GiB of ideal mixed decoder storage plus up to 1.19 GiB at 16 bytes per custom parameter leaves limited space at the current free-memory snapshot for activations, gradients, adapters and workspaces. Recheck free VRAM on an idle device. Full 8B weight updates are outside this plan.

Confirm a complete local forward, backward and optimizer step at maximum supported sequence length without memory spill. Separately measure inference cold load, visual encoding, prefill, full generation and repeated multi-window requests. Check process and device peaks, including non-framework allocations, with no shared GPU memory spill. Verify translation quality after packing. If either hardware check fails or the runtime cannot accept projected embeddings within budget, use 4B with the same interface. Validate 1.7B separately for smaller devices. No memory or quality result has been measured yet.

## Visual encoder shortlist

Checkpoint links pin the inspected revisions. Counts come from Safetensors header groups. The deployed graph should load only the parts counted here.

| Visual checkpoint | Retained parameters | Terms on model card | ASL trade-off |
|---|---:|---|---|
| [siglip2-base-patch16-224](https://huggingface.co/google/siglip2-base-patch16-224/tree/75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2) | 92.88M | Apache-2.0 | Image-text pretraining and a 224-pixel input. First visual candidate. Retain spatial detail before temporal pooling. Drop the 282M text tower. |
| [dinov2-base](https://huggingface.co/facebook/dinov2-base/tree/f9e44c814b77203eaa57a6bdbbd535f21ede1415) | 86.58M | Apache-2.0 | Image-only control. Compare patch features for hand shape and face detail. Verify the center crop keeps both hands in frame. |
| [vjepa2-vitl-fpc64-256](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256/tree/b3c1679b7c34d3255ef3547f27c7b226aefab26f) | 303.89M | MIT | Joint video encoder, excluding predictor. Strong motion hypothesis, higher activation cost. The checkpoint specifies 64 frames at 256 pixels. Test memory-efficient attention and smaller supported windows before relying on 4 GiB deployment. |
| [videomae-base](https://huggingface.co/MCG-NJU/videomae-base/tree/dc740ceda42fce44faed2ea03c6d447db72f6af9) | 86.23M | CC BY-NC 4.0 | Video windows, excluding reconstruction decoder. Noncommercial conditions conflict with a broadly permissive bundle. Exclude from the first public candidate. |

The V-JEPA 2 reference grid gives 32 temporal positions × 16 × 16 spatial patches = 8,192 tokens. An unfused dense attention score tensor for 16 heads alone would occupy about 2 GiB at 16 bits. Efficient kernels can avoid materializing it. A small weight file does not bound peak video memory. See [V-JEPA 2](https://huggingface.co/docs/transformers/en/model_doc/vjepa2) and [PyTorch attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html).

## Dense language backbones

Each estimate includes the SigLIP 2 vision tower and an assumed 16M trainable bridge. Values are GiB of weights only. The mixed 4-bit column retains vision, bridge, input embeddings and untied LM heads at 16 bits. It idealizes all other language weights as packed 4-bit. Real quantizers have extra state. The planner also supports 8-bit and alternative visual backbones.

| Language model | Terms | 16-bit | Mixed 4-bit | Training plan on 16 GiB and role |
|---|---|---:|---:|---|
| [Qwen3-0.6B-Base](https://huggingface.co/Qwen/Qwen3-0.6B-Base/tree/da87bfb608c14b7cf20ba1ce41287e8de496c0cd) | apache-2.0 | 1.31 | 0.70 | First choice. Frozen vision and BF16 adapter training, then rank-8 LoRA. Test 4 GiB inference at batch one. |
| [Qwen2.5-1.5B](https://huggingface.co/Qwen/Qwen2.5-1.5B/tree/8faed761d45a263340a0528343f099c05c9a4323) | apache-2.0 | 3.08 | 1.25 | Larger dense alternative. Small KV cache. Test LoRA or QLoRA and 6 GiB deployment. |
| [Qwen3-1.7B-Base](https://huggingface.co/Qwen/Qwen3-1.7B-Base/tree/ea980cb0a6c2ae4b936e82123acc929f1cec04c1) | apache-2.0 | 3.41 | 1.44 | Capacity comparison under the same Qwen3 family. Use cached inputs with LoRA or QLoRA. |
| [SmolLM2-360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M/tree/f8027fd0eaeea54caa13c31d31b9fdc459c38b49) | apache-2.0 | 0.88 | 0.44 | Small causal control. Favor speed and compare loss of detail. |
| [flan-t5-base](https://huggingface.co/google/flan-t5-base/tree/7bcac572ce56db69c1ea7c8af255c5d7c9672fc2) | apache-2.0 | 0.66 | 0.39 | Encoder-decoder control matching the roadmap. Feed the projected sequence to its encoder. |
| [phi-1_5](https://huggingface.co/microsoft/phi-1_5/tree/77aa61eeac94fbf33d492b9f2744c98b42d5b5eb) | mit | 2.84 | 1.16 | Compact MIT alternative. Check language quality on natural conversation carefully. |
| [phi-2](https://huggingface.co/microsoft/phi-2/tree/810d367871c1d460086d9f82db8696f2e0a0fcd0) | mit | 5.38 | 1.86 | MIT comparison. Use QLoRA for training and quantize for 4–6 GiB inference. |
| [Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct/tree/cfbefacb99257ffa30c83adab238a50856ac3083) | mit | 7.35 | 2.85 | Largest stretch candidate. QLoRA only for this pilot. Validate 6 GiB mixed 4-bit first. |

For the MIT-tagged V-JEPA 2 + Phi-2 combination, the equivalent estimates are 5.77 GiB at 16-bit and 2.26 GiB mixed 4-bit. Select that path only after profiling the video encoder. A 1.7B decoder alone at a planning assumption of 16 bytes per parameter for full mixed-precision Adam training would need roughly 25.6 GiB before activations. Avoid full-model training at that scale here. With LoRA the optimizer follows trainable parameters, while the frozen forward and backward paths still consume memory. [PEFT quantization](https://huggingface.co/docs/peft/en/developer_guides/quantization) · [Windows and NVIDIA support](https://huggingface.co/docs/transformers/en/quantization/bitsandbytes)

## Integrated alternatives

These checkpoints already combine visual input with language generation. Do not add the separate visual encoder to their weight counts. Test their native video processors with bounded frames, pixels and output length.

| Checkpoint | 16-bit weights in GiB | Terms | Role |
|---|---:|---|---|
| [SmolVLM2-500M-Video-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct/tree/4cde9d208e19519c36917aa170fffc7e381aa0ad) | 0.95 | Apache-2.0 | First low-cost video baseline. |
| [SmolVLM2-256M-Video-Instruct](https://huggingface.co/HuggingFaceTB/SmolVLM2-256M-Video-Instruct/tree/9cda5c165b28c68a52e9bb542d2b89f0f6963709) | 0.48 | Apache-2.0 | Smallest baseline if latency dominates. |
| [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) | 1.63 | Apache-2.0 | Dense hybrid attention challenger. Verify native Windows inference and video token budget. |
| [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc) | 4.24 | Apache-2.0 | Higher capacity. Quantize or test on 6 GiB before considering a 4 GiB target. |

## Proposed local engine

1. Decode a single pre-segmented RGB signing clip. Include hands, upper body and face. No audio, subtitle text, file names or reference answers enter the model. Check for burned-in English text as a shortcut.
2. For the custom branch, start with 8 sampled frames per second and 64 frames covering up to 8 seconds. Compare a denser sample for fast motion. For longer inputs, test ordered windows with overlap and masks, or explicitly reject over-limit clips in the first demo. Never silently truncate a sentence.
3. Encode in small frame batches. Cache four fixed pooled spatial vectors per sampled frame before the trainable bridge. Compare pooling against a hand/face-aware variant. Use temporal positions and a small dense temporal transformer to compress into at most 64 visual tokens. Project into the decoder embedding space, mask visual and prompt positions in the loss, and generate English directly. A trainable component cannot be cached across optimizer updates.
4. At 64 frames × four regions × 768 features × two bytes × 100,739 clips, the cache would use about 36.9 GiB for one window per clip. Caching all 196 patches under those assumptions would take about 1.77 TiB. Use a sharded, revision-keyed cache with sample ID, time window and processor hash. Multiple windows increase these figures.
5. Use a single offline inference interface and the same processor in the Space. Budget one clip and one beam, independent of optional speech or webcam support. Save a pinned tokenizer, processor, adapter, generation config and reference fixture. Test duration limits, empty inputs, cold load, warm throughput and peak memory.

## Hardware pilot and acceptance

- Start with 16–32 verified pairs for a memorization and save/reload check. Then use a fixed duration-stratified How2Sign subset. Freeze the encoder, cache features, and update the bridge first. Use microbatch 1, gradient accumulation, mixed precision, and gradient checkpointing if needed. Compare a decoder LoRA run with the same examples and steps. Check Windows runtime and model support on a tiny batch before large caches.
- On equal validation clips, compare the native video model, the custom model, and optionally FLAN-T5. Run blank-video, shuffled-video and frame-order controls. Compare chrF, corpus BLEU, empty responses, and signed meaning including negation, names, numbers and fingerspelling with competent ASL reviewers. Use identical model inputs for quantization comparisons. Do not choose a winner using training loss alone.
- Profile all stages together at 2, 4 and 8 seconds and the longest supported window. Include video decode, activations, prefill, KV cache, generation, display use and runtime workspaces. Record process VRAM plus total device usage, peak allocated and reserved memory, p50/p95 latency and output quality. A 16 GiB workstation can screen a candidate but cannot certify operation on a smaller GPU.
- Proposed targets are a real 6 GiB device first, then 4 GiB. Aim for an application peak at or below 5 GiB and 3.25 GiB respectively and require a successful clean run on that card. Test CPU-only as a separate fallback. Start with 16-bit inference and quantize only where it improves fit or speed without unacceptable meaning loss.

## Hugging Face release screen

Original Sign2Speech code can retain [MIT](LICENSE). Keep the code, checkpoint, adapters, tokenizer, training inputs and example media in separate provenance records.

- [Apache-2.0 §4](https://www.apache.org/licenses/LICENSE-2.0#redistribution) permits redistribution subject to conditions. Include the license, applicable notices, attribution and modification notices. For an Apache-based bundle, preserve those obligations and consider Apache-2.0 for the model if all inputs allow. A sole MIT label would omit required information.
- For [MIT](https://opensource.org/license/mit) components retain their copyright and permission notices. Inspect any third-party notices, including [Phi-2 notices](https://huggingface.co/microsoft/phi-2/blob/main/NOTICE.md). The [V-JEPA 2 repository](https://github.com/facebookresearch/vjepa2) includes multiple license files. Audit copied code independently of the MIT model-card tag.
- [VideoMAE checkpoint](https://huggingface.co/MCG-NJU/videomae-base) uses [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Its noncommercial restriction remains relevant when distributing that checkpoint. Avoid it for the intended permissive release.
- [How2Sign](https://how2sign.github.io/) says research only. [OpenASL](https://github.com/chevalierNoir/OpenASL/blob/main/LICENSE.md) uses CC BY-NC-ND 4.0. [ASL Citizen](https://www.microsoft.com/en-us/research/project/asl-citizen/dataset-license/) limits use of the materials to noncommercial, non-revenue research. These terms alone do not settle how trained weights are classified. Obtain clarification or qualified review for unrestricted weights and a public Space. Resolve WLASL and MS-ASL agreements before any optional visual pretraining for a release. If necessary train a separate public candidate on cleared inputs.
- Check [Hub license metadata](https://huggingface.co/docs/hub/repositories-licenses), [model cards](https://huggingface.co/docs/hub/model-cards) and [Hub terms](https://huggingface.co/terms-of-service). Record base revisions, data provenance, changes and use limits. Publishing adapters separately can avoid bundling base files but does not resolve training-data or hosted-use restrictions.

All estimates are architectural planning figures. Upstream license labels and counts were checked against public model metadata. No model weights were installed or trained, and no inference results or licensing clearance are claimed.

</details>
