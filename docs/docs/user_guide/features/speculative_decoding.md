# Speculative Decoding

Speculative decoding (SpD) accelerates token generation by using a fast proposer to draft candidate tokens that the target model verifies in a single forward pass. When acceptance rates are high, effective tokens-per-second during decode can increase significantly (actual improvement is workload-dependent).

!!! tip "Quick recommendation"
    Start with **ngram** SpD — it requires no separate model binary or dedicated core allocation and works well for summarization and conversational workloads. Switch to **draft_model** if you need higher acceptance rates on diverse generation tasks.

!!! note "AOT rejection sampler runs on Numba"
    In AOT mode, the host-side rejection sampler runs on Numba (pinned in the AOT
    requirements and installed by `./scripts/install.sh aot`). No triton-cpu backend
    is needed for SpD or normal AOT serving. The dedicated parity environment must
    be installed with `TRITON_CPU=1` to run mandatory Tier A Numba/Triton tests.

!!! note "Eager (PYT) mode"
    In PYT (eager) mode only `ngram` and `suffix` are supported; `draft_model`
    and `dflash` require AOT mode. The eager rejection sampler runs upstream's
    Triton kernels through the Qualcomm Triton backend instead of Numba. `suffix` requires
    `arctic-inference` (`pip install vllm-qaic[spd]`).

## Methods

Cloud AI supports four speculative decoding methods:

| Method | Proposer | Separate Model Binary | Dedicated Core Allocation | Best For |
|--------|----------|-------------|-------------|----------|
| `ngram` | N-gram pattern matching | No | No | Summarization, repetitive output |
| `suffix` | Suffix array matching | No | No | Code completion, long-context echo |
| `draft_model` | Lightweight LLM | Yes | Yes | General text generation |
| `dflash` | Block-diffusion draft LM | Yes | Yes | High-throughput block drafting |

## N-gram Speculative Decoding

Requires no separate model binary and no dedicated core allocation — runs within the target model's existing resources:

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="meta-llama/Llama-3.1-8B-Instruct",
    max_num_seqs=8,
    max_model_len=2048,
    quantization="mxfp6",
    kv_cache_dtype="mxint8",
    additional_config={"override_qaic_config": {"prefill_seq_len": 128}},
    speculative_config={
        "method": "ngram",
        "num_speculative_tokens": 5,
    },
)
```

**Docker example:**

```bash
docker run --rm -it --network host \
  --device /dev/accel/ \
  --shm-size=4gb \
  ghcr.io/quic/cloud_ai_inference_vllm:1.21.2.0 \
  --host 127.0.0.1 --port 8000 \
  --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --max-model-len 256 \
  --max-num-seq 16 \
  --max-seq-len-to-capture 128 \
  --quantization mxfp6 \
  --kv-cache-dtype mxint8 \
  --speculative-config '{"method":"ngram","num_speculative_tokens":5}'
```

## Draft-Model Speculative Decoding

Uses a lightweight model (e.g., Llama-3.2-1B) to propose tokens for a larger target model (e.g., Llama-3.1-8B):

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="meta-llama/Llama-3.1-8B-Instruct",
    max_num_seqs=4,
    max_model_len=2048,
    quantization="mxfp6",
    kv_cache_dtype="mxint8",
    additional_config={
        "override_qaic_config": {
            "device_group": [0, 1, 2, 3],
            "num_cores": 10,       # 10 cores for target model
            "prefill_seq_len": 128,
        },
        "draft_override_qaic_config": {
            "device_group": [0, 1, 2, 3],   # Same device
            "num_cores": 6,        # 6 cores for draft model
        },
    },
    speculative_config={
        "method": "draft_model",
        "model": "meta-llama/Llama-3.2-1B-Instruct",
        "num_speculative_tokens": 3,
    },
)
```

**Docker example:**

```bash
docker run --rm -it --network host \
  --device /dev/accel/ \
  --shm-size=4gb \
  -e HF_TOKEN=<your_hf_token> \
  ghcr.io/quic/cloud_ai_inference_vllm:1.21.2.0 \
  --host 127.0.0.1 --port 8000 \
  --model meta-llama/Llama-3.1-8B-Instruct \
  --max-model-len 2048 \
  --max-num-seq 4 \
  --max-seq-len-to-capture 128 \
  --quantization mxfp6 \
  --kv-cache-dtype mxint8 \
  --speculative-config '{"method":"draft_model","model":"meta-llama/Llama-3.2-1B-Instruct","num_speculative_tokens":3}' \
  --additional-config '{"override_qaic_config":{"device_group":[0,1,2,3],"num_cores":10},"draft_override_qaic_config":{"device_group":[0,1,2,3],"num_cores":6}}'
```

!!! info "QEfficient Reference"
    Draft model compilation requires separate QPC generation. See the
    [QEfficient SpD Guide](https://quic.github.io/efficient-transformers/speculative_decoding.html)
    for compilation details.

## DFlash Speculative Decoding

DFlash uses a block-diffusion draft LM (DLM) that proposes an entire block of candidate tokens per step in a single batched forward pass, conditioned on the target model's (TLM) hidden states. The DLM's `block_size` sets `num_speculative_tokens` (`= block_size - 1`):

```python
from vllm import LLM, SamplingParams

device_group = [0, 1, 2, 3]
block_size = 16  # DFlash DLM block_size (num_speculative_tokens = block_size - 1)

llm = LLM(
    model="Qwen/Qwen3-4B",
    max_num_seqs=4,
    max_model_len=4096,
    quantization="mxfp6",
    kv_cache_dtype="mxint8",
    additional_config={
        "override_qaic_config": {
            "device_group": device_group,
            "num_cores": 8,
            "prefill_seq_len": 128,  # TLM prefill_seq_len (multiple of block_size)
            "mxfp6_matmul": True,
            "mxint8_kv_cache": True,
            "mos": 1,
        },
        "draft_override_qaic_config": {
            "device_group": device_group,  # Same device
            "num_cores": 8,
            "prefill_seq_len": block_size,  # DLM prefills block_size at a time
            "mxfp6_matmul": True,
            "mxint8_kv_cache": True,
            "mos": 1,
        },
    },
    speculative_config={
        "method": "dflash",
        "model": "z-lab/Qwen3-4B-DFlash-b16",
        "num_speculative_tokens": block_size - 1,
    },
)
```

**Docker example:**

```bash
docker run --rm -it --network host \
  --device /dev/accel/ \
  --shm-size=4gb \
  -e HF_TOKEN=<your_hf_token> \
  ghcr.io/quic/cloud_ai_inference_vllm:1.21.2.0 \
  --host 127.0.0.1 --port 8000 \
  --model Qwen/Qwen3-4B \
  --max-model-len 4096 \
  --max-num-seq 4 \
  --max-seq-len-to-capture 128 \
  --quantization mxfp6 \
  --kv-cache-dtype mxint8 \
  --speculative-config '{"method":"dflash","model":"z-lab/Qwen3-4B-DFlash-b16","num_speculative_tokens":15}' \
  --additional-config '{"override_qaic_config":{"device_group":[0,1,2,3],"num_cores":8,"prefill_seq_len":128,"mxfp6_matmul":true,"mxint8_kv_cache":true,"mos":1},"draft_override_qaic_config":{"device_group":[0,1,2,3],"num_cores":8,"prefill_seq_len":16,"mxfp6_matmul":true,"mxint8_kv_cache":true,"mos":1}}'
```

!!! info "QEfficient Reference"
    The DFlash DLM checkpoint (e.g. `z-lab/Qwen3-4B-DFlash-b16`) and its
    cross-checkpoint config (`block_size`, `target_layer_ids`, `mask_token_id`)
    are consumed via QEfficient's `DFlashDLMTransform`/`DFlashTLMTransform`. See
    the [QEfficient SpD Guide](https://quic.github.io/efficient-transformers/speculative_decoding.html)
    for details.

!!! note "TLM `prefill_seq_len` must be a multiple of `block_size`"
    The target model's `prefill_seq_len` must be
    an exact multiple of the DLM's `block_size`, since prefill chunks are fanned
    out into `block_size`-sized sub-blocks for the DLM.

## Core Allocation

On a Cloud AI 100 Ultra card (4 QIDs, 16 cores per QID), cores are split between the target model (TLM) and draft model (DLM) on each QID:

```text
Per QID (16 NSP cores):
+--------------------+----------------+
| Target Model (10)  | Draft Model (6)|
+--------------------+----------------+

Applied across QID 0-3 -- both models share the same device group.
```

No additional hardware is required — both models run on the same device.

!!! note "Default allocation"
    When no explicit `num_cores` configuration is provided, cores are split **8/8** (equal between target and draft). The 10/6 split shown above is a recommended allocation for an 8B target + 1B draft.

## Performance Tuning

??? tip "Tuning parameters"
    | Parameter | Effect | Recommendation |
    |-----------|--------|----------------|
    | `num_speculative_tokens` | Tokens proposed per step | 3-5 (higher = more aggressive) |
    | `override_qaic_config.num_cores` | Compute for verification (target) | 10-12 for 8B models |
    | `draft_override_qaic_config.num_cores` | Compute for proposing (draft) | 4-6 for 1B models |
    | `max_num_seqs` | Batch size | Lower batch = higher acceptance rate |

## SpD with Disaggregated Serving

SpD can be combined with disaggregated serving — proposals are generated and verified entirely on the decode node. See [Disaggregated Serving](disaggregated_serving.md#speculative-decoding-with-disaggregated-serving).

### DFlash Text And Vision-Language Models

Models with QEfficient DFlash target support and a matching draft model can use
non-streaming prefill through `qaic_disagg` and `QaicConnector`. This includes
dense text targets, Qwen3-VL, and Qwen3.5-family dense and MoE targets:

```text
Vision worker (image requests): image -> embeddings -> prefill worker
Prefill worker: TLM prompt chunks + draft KV projections -> target state + draft KV
Decode worker:                          receive/import -> first block -> draft/verify
```

The example defaults to merged prefill for Qwen3, Llama, and Qwen3.5 dense/MoE
targets, with either DFlash or DFlash2. QEfficient builds draft prompt KV inside
the TLM prefill graph, and the completed handoff carries it with target state.
This removes the separate decode-side DLM prompt replay after pipelined TLM
prefill. Handoff and first draft-block inference still contribute to TTFT;
the full draft model remains on its own device group.

Merged prefill requires QEfficient's context-KV support
([efficient-transformers #1519](https://github.com/qualcomm/efficient-transformers/pull/1519)).
Use `--no-dflash-context-kv` for ordinary DFlash: the producer transfers projected
prompt features and decode prefills the DLM after target handoff. Other target
architectures, including Qwen3-VL, keep this ordinary path by default.

From the repository root, with a compatible `qaic_disagg` installation:

```bash
python examples/qaic_spd_dflash_disagg.py \
  --model Qwen/Qwen3-8B --draft-model z-lab/Qwen3-8B-DFlash-b16 \
  --prefill-devices 0,1,2,3 --decode-devices 4,5,6,7 --dlm-devices 8,9,10,11 \
  --prefill-pipeline-parallel-size 2 \
  --prefill-max-num-seqs 2 --decode-max-num-seqs 4 \
  --ctx-len 4096 --prefill-seq-len 128 --cores 8 \
  --port 9220 --prefill-port 9221 --decode-port 9222 --kv-handOff-port 9224
```

For Llama, use `--model meta-llama/Llama-3.1-8B-Instruct` and
`--draft-model z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat` together.
Client requests use the normal OpenAI-compatible completions or chat endpoint.

For image requests, add a separate vision worker and use the chat endpoint:
The launcher must omit speculative configuration from the vision-only worker
while preserving it on both language workers.

```bash
python examples/qaic_spd_dflash_disagg.py \
  --model Qwen/Qwen3.5-4B --draft-model z-lab/Qwen3.5-4B-DFlash \
  --prefill-devices 0,1,2,3 --decode-devices 4,5,6,7 --dlm-devices 8,9,10,11 \
  --vision-devices 12,13,14,15 --image-size 448 \
  --prefill-pipeline-parallel-size 1 \
  --prefill-max-num-seqs 1 --decode-max-num-seqs 1 \
  --ctx-len 4096 --prefill-seq-len 128 \
  --tlm-cores 8 --dlm-cores 4 --vision-cores 4 \
  --port 9220 --prefill-port 9221 --decode-port 9222 --vision-port 9223 \
  --kv-handOff-port 9224 --ec-handOff-port 9225
```

For Qwen3.5 MoE, select a matching target/draft pair, for example
`Qwen/Qwen3.6-35B-A3B` and `z-lab/Qwen3.6-35B-A3B-DFlash`. The same language
workers accept text-only requests. Omit `--vision-devices` when serving only text.
For DFlash2, use `Qwen/Qwen3.8-27B` and `z-lab/Qwen3.8-27B-DFlash2`.
It shares both handoff modes and uses argmax drafting. Merged handoff imports
absolute prompt KV into sliding-window draft caches where required.
Qwen3.5-family examples enable thinking for DFlash and disable it for DFlash2;
`--enable-thinking` and `--disable-thinking` override the default.
At batch size one they disable graph-level continuous batching; higher batches
retain continuous batching. Hybrid targets transfer conv/recurrent state along
with attention KV; verification keeps the accepted-prefix replay protocol.

The example enables MXFP6 matmul and MXINT8 KV, with depth-first scheduling off.
Use `--no-mxfp6-matmul --no-mxint8-kv-cache` for an unquantized configuration.
Merged mode disables producer inter-device MXINT8 compression by default;
`--prefill-mxint8-mdp-io` overrides this. This setting does not change retained
KV precision. Use `--no-prefill-mxint8-mdp-io` in ordinary mode to match producer
precision when comparing the two modes.
QEfficient reuses matching cached compilations; optional `--prefill-qpc`,
`--decode-qpc`, `--dlm-qpc`, and `--vision-qpc` must match the selected model, batch, context,
precision, device topology, and handoff mode. Merged mode needs a producer QPC
with appended draft KV and a block-width draft QPC with cache-import bindings.
Matching target-decode and vision QPCs can be reused. In ordinary mode both
target QPCs export DFlash hidden states; a merged producer exports draft KV
instead of prompt hidden states.
For older QPCs whose exposed cache bindings use `past_key`, `past_value`,
`conv_state`, and `recurrent_state` names, set
`VLLM_QAIC_USE_LEGACY_SLICING_SPEC=1` on both workers.

This path requires synchronous scheduling and disabled prefix caching on both
workers. Both modes use completed-prompt handoff, not streaming DLM prefill.
Hybrid architectures other than Qwen3.5, other connectors, and CCL are
not supported by this path.
