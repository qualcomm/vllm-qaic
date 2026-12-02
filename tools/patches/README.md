# DFlash2 Native Registry Prerequisite

DFlash and DFlash2 use the same QAIC speculative-decoding path (`method="dflash"`).
DFlash2 requires QEfficient's native DFlash2 support and a vLLM registry entry for
the checkpoint architecture `DFlash2DraftModel`.

The supported vLLM v0.30.0 already includes this native registry entry.
No registry patch or runtime registration in `platform.py` is required.
QAIC loads the native DFlash2 graph through QEfficient.

The AOT DFlash configuration exempts this separate draft runtime from v0.30's
native V1 restrictions on DFlash2 and mixed sliding/full-attention drafts.
Other model-runner restrictions and eager-mode checks remain unchanged.

## Standalone VLM Example

The existing example supports both DFlash and DFlash2. Without QPC paths, it
exports and compiles missing artifacts using the normal cache:

```bash
export VLLM_TARGET_DEVICE=qaic TRITON_CPU_BACKEND=1
python examples/qaic_spd_dflash_vlm.py \
  --model Qwen/Qwen3.8-27B --draft-model z-lab/Qwen3.8-27B-DFlash2 \
  --image /path/to/image.png --question "Describe this image."
```

To reuse compatible artifacts, add `--tlm-qpc "$TLM_QPC"`,
`--dlm-qpc "$DLM_QPC"`, and `--vision-qpc "$VISION_QPC"`. Their shapes and core
counts must match the example configuration: BS1, context 4096, prefill 128,
448-pixel image, and TS4 per component. Core counts default to 8 each; override
them with `--tlm-cores`, `--dlm-cores`, and `--vision-cores`. The script uses
devices 0-3 for language, 4-7 for draft, and 8-11 for vision.

For Qwen3.5-family dense and MoE targets, thinking defaults to enabled with DFlash
and disabled with DFlash2, selected from the draft configuration. Other targets
keep thinking disabled. Use `--enable-thinking` or `--disable-thinking` to override.
The BS1 Qwen3.5-family target disables continuous-batching cache indexing at
export; draft and vision settings are unchanged. Existing QPC graphs are not
modified by this setting. DFlash2 uses argmax drafting. Disaggregated execution
uses the same proposer through `examples/qaic_spd_dflash_disagg.py`.
