# Encoder-Decoder Models

QAIC supports encoder-decoder architectures for audio transcription.

## Whisper

OpenAI's Whisper model runs on QAIC for speech-to-text inference:

```python
import librosa
from vllm import LLM, SamplingParams

llm = LLM(
    model="openai/whisper-tiny.en",
    max_num_seqs=1,
    max_model_len=150,
    max_num_batched_tokens=1500,
    quantization="mxfp6",
    enable_prefix_caching=False,
    limit_mm_per_prompt={"audio": 1},
    hf_overrides={"max_source_positions": 1500},
    additional_config={"device_group": [0]},
)

# Load audio file (any sample rate — librosa resamples automatically)
audio = librosa.load("audio.wav", sr=None)

# For Whisper on QAIC, only prefill length (PL) = 1 is supported.
# Continuous batching is not supported.
prompt = {
    "prompt": "<|startoftranscript|>",
    "multi_modal_data": {"audio": audio},
}

sampling_params = SamplingParams(temperature=0, top_p=1.0, max_tokens=200)

outputs = llm.generate(prompt, sampling_params)

for output in outputs:
    print(f"Generated text: {output.outputs[0].text!r}")
```

## Configuration

| Parameter | Value | Description |
|-----------|-------|-------------|
| `max_model_len` | `ctx_len` | Decoder maximum output length in tokens |
| `max_num_batched_tokens` | `encoder_ctx_len` | Encoder context length (1500 for Whisper mel frames) |
| `max_num_seqs` | `1` | Batch size for concurrent transcriptions |
| `hf_overrides` | `{"max_source_positions": encoder_ctx_len}` | Override HF config to match compiled encoder length |
| `limit_mm_per_prompt` | `{"audio": 1}` | Limit to one audio input per prompt |
| `enable_prefix_caching` | `False` | Must be disabled for Whisper |

!!! warning "Constraints"
    - AOT mode only
    - Currently validated for Whisper family
    - Continuous batching not supported
    - Encoder context length determined at compilation time

## Cohere ASR

Cohere Transcribe runs through vLLM's OpenAI-compatible transcription endpoint.
This initial integration supports one transcription at a time (batch size 1).
Use `CohereLabs/cohere-transcribe-03-2026` for the multilingual model or
`CohereLabs/cohere-transcribe-arabic-07-2026` for the separately trained Arabic
model.

Serve the model:

```bash
vllm serve CohereLabs/cohere-transcribe-03-2026 \
  --hf-overrides '{"max_source_positions":438}' \
  --max-num-seqs 1 \
  --max-model-len 512 \
  --max-num-batched-tokens 3504 \
  --limit-mm-per-prompt '{"audio":1}' \
  --mm-processor-cache-gb 0 \
  --no-enable-prefix-caching \
  --no-async-scheduling \
  --additional-config '{"device_group":[0],"override_qaic_config":{"num_cores":8,"task":"transcription"}}'
```

`438` is the encoder context length after subsampling. Cohere's encoder
subsamples the input by a factor of `8`, so this QPC has an encoder input width
of `3504 = 8 * 438` feature frames. The example also uses `3504` as the scheduler
budget in `--max-num-batched-tokens`.

Change both values together when choosing a different encoder context. For
example, use `max_source_positions=512` with `--max-num-batched-tokens 4096`
(`8 * 512`) and compile a new QPC, or supply a QPC compiled for that context.
Changing these settings does not change the processor's native audio chunking.

Transcribe an audio file with the included client:

```bash
python examples/qaic_cohere_asr.py \
  --file-path /path/to/audio.wav \
  --language en
```

For Arabic, serve
`CohereLabs/cohere-transcribe-arabic-07-2026` and pass that same model name with
`--model` to the client together with `--language ar`. The endpoint selects the
language-specific decoder prefix; callers should not construct model prompts.

| Parameter | Value | Description |
|-----------|-------|-------------|
| `max_num_seqs` | `1` | Maximum number of concurrent transcriptions |
| `max_model_len` | `512` | Maximum decoder sequence length in tokens |
| `max_num_batched_tokens` | `3504` | Scheduling budget matching `8 * 438` encoder input feature frames in this example |
| `hf_overrides` | `{"max_source_positions": 438}` | Encoder positions after 8x subsampling; determines the compiled encoder context |
| `limit_mm_per_prompt` | `{"audio": 1}` | One audio input per transcription request |
| `num_cores` | `8` | Number of AI 100 cores used for compilation |

!!! warning "Constraints"
    - AOT mode only
    - Batch size 1 only
    - Continuous batching is not supported

Audio features that exceed the QPC's encoder input width are rejected during
processor preparation, before worker execution. Split the audio into shorter
requests or use a QPC compiled with a larger encoder context. For an existing
QPC, the limit is read from its input descriptor rather than inferred from the
scheduling budget.
