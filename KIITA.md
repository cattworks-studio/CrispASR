# Kiita Nano (`v1.7.0` / `vp5`) in CrispASR

This branch (`kiita-vp5`) adds native C++17 support for [**Kiita Nano v1.7.0**](https://huggingface.co/cattworks/kiita-nano-gguf) on top of upstream [CrispASR](https://github.com/CrispStrobe/CrispASR):

- **Context-Gated Embedded Decoder LoRA (`cohere_transcribe_v2.lora.*`)** — unmerged F16 decoder LoRA factors embedded alongside **unmodified upstream `v0` quantized weights** (`915/915` base tensors SHA-256 bit-exact to `v0-R2`). Whenever `<|startofcontext|>...<|startoftranscript|>` contains zero context tokens, the LoRA path is structurally bypassed (`0.000e+00` raw-logit max diff vs upstream `v0-R2` across all 14 languages, `<|verbatim|>` & `<|clean|>`, and `language=auto`, verified `1,680/1,680` on Apple M4 Metal and `280/280` on RTX 3060 Ti Vulkan).
- **Layer-18 `RecognitionCtcHead` v3 (`rec_ctc.*`)** — 16,385-class AED-vocab CTC head trained on `81,392` zero-leakage clips with BPE-dropout & case-folding, embedded in `kiita-nano-v1.7.0-r2_edge-rec_ctc-Q5_K_M.gguf` (`350.2 MiB`, R2 mixed-quant + imatrix) and `kiita-nano-v1.7.0-rec_ctc-Q4_K_M.gguf` (`319.8 MiB`).
- **2-Stage CTC Keyword Spotter (`src/cohere_v2_spotter.{h,cpp}`)** — Stage-A acoustic pooling + Stage-B duration-aware multi-occurrence CTC Viterbi with Layer-18 10 ms word-boundary (`wb.*`) refinement, scaling cleanly to thousands of custom vocabulary terms.
- **Baseline-Preserving Verified Precision Decoder (`vp5`, `src/cohere_v2_verified.{h,cpp}`, `src/cohere_v2_itn.h`)** — Pass-1 unconditioned decode runs pure `v0-R2` (`LoRA OFF`); localized prompted candidate scoring uses LoRA (`CRISPASR_COHERE_V2_VERIFIED_LORA_SCORER=1`, default `on`) with multi-span verification, structured entity ITN (`email_url`, `alnum_code`, `date_time` + spoken-digit expansion), AED teacher-forced prefix-reused GPU-gathered scoring, local checked CTC, and right-context grammaticality checks (`strict` zero-regression default, `balanced` higher-recall preset, `legacy` `vp4.1` compatibility).
- **Quantizer Protection & Converter Support** — `convert-cohere-asr-v2-to-gguf.py` supports `--embed-lora-adapter` / `--embed-lora-type {f16,f32}`, and `crispasr-quantize` preserves `dec.blk.*.lora_{a,b}` bit-exact in F16/F32 even under aggressive `--tensor-type` regex overrides.
- **Standalone Lean C-ABI Library (`kiita_cohere_v2`)** — shared library target exporting `cohere_v2_has_embedded_lora`, `cohere_v2_embedded_lora_rank`, and `cohere_v2_embedded_lora_scale` alongside the full transcription, spotting, and timestamp APIs.

---

## Quickstart (One-Command Custom Vocabulary ASR)

### 1. Build `crispasr-cli`

**macOS (Apple Silicon / Metal):**
```bash
git clone -b kiita-vp5 https://github.com/cattworks-studio/CrispASR.git
cd CrispASR
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DCRISPASR_BUILD_EXAMPLES=ON
cmake --build build --target crispasr-cli -j
```

**Linux (CPU or Vulkan / CUDA):**
```bash
git clone -b kiita-vp5 https://github.com/cattworks-studio/CrispASR.git
cd CrispASR
# Add -DGGML_VULKAN=ON or -DGGML_CUDA=ON for GPU acceleration
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCRISPASR_BUILD_EXAMPLES=ON
cmake --build build --target crispasr-cli -j
```

**Windows (Vulkan or CUDA):**
```powershell
git clone -b kiita-vp5 https://github.com/cattworks-studio/CrispASR.git
cd CrispASR
cmake -B build -DGGML_VULKAN=ON -DCRISPASR_BUILD_EXAMPLES=ON
cmake --build build --config Release --target crispasr-cli --parallel
```

> To build only the lean shared library (`libkiita_cohere_v2` / `kiita_cohere_v2.dll`) without the other backends, build `--target kiita_cohere_v2`.

### 2. Download `Kiita Nano v1.7.0` GGUF (`350.2 MiB` Recommended)

```bash
hf download cattworks/kiita-nano-gguf kiita-nano-v1.7.0-r2_edge-rec_ctc-Q5_K_M.gguf --local-dir .
```

### 3. Run with a Custom Vocabulary (`vp5` enabled automatically)

Create a plain text glossary (`glossary.txt`, one term per line; optional tab-separated columns `canonical\tsurface\ttier`):

```text
Aldeyra Therapeutics
Constellium
Eversource
Ingersoll Rand
```

Run `crispasr-cli` with `CRISPASR_COHERE_V2_GLOSSARY`:

```bash
CRISPASR_COHERE_V2_GLOSSARY=glossary.txt \
CRISPASR_COHERE_V2_SPOT_PRINT=1 \
./build/bin/crispasr \
  -m kiita-nano-v1.7.0-r2_edge-rec_ctc-Q5_K_M.gguf \
  -l en -nt -f audio.wav
```

On Windows PowerShell:

```powershell
$env:CRISPASR_COHERE_V2_GLOSSARY = "glossary.txt"
$env:CRISPASR_COHERE_V2_SPOT_PRINT = "1"
.\build\bin\Release\crispasr.exe `
  -m kiita-nano-v1.7.0-r2_edge-rec_ctc-Q5_K_M.gguf `
  -l en -nt -f audio.wav
```

When a model contains the embedded Layer-18 `rec_ctc` head and `CRISPASR_COHERE_V2_GLOSSARY` is set, **`vp5` verified precision (`strict` preset) is active automatically**; with no glossary, the model runs pure `v0-R2` with **0.000 pp drift across all 14 languages**. Set `CRISPASR_COHERE_V2_VERIFIED_PRESET=balanced` for higher entity recall (`91.52%` Entity Acc / `70.78%` TSR on Voice Arena Entity ASR `domain`, `5.15%` / `10.53%` WhisperNorm B-WER [`5.59%` / `10.90%` Basic `score.py`] with `0` FP across all `5,559` LibriSpeech `N=1000` clips, and `570/570` exact identity on mismatched FLEURS/LibriSpeech).

---

## Environment Variables (`cohere_v2` / Kiita)

| Variable | Default | Purpose |
| --- | --- | --- |
| `CRISPASR_COHERE_V2_GLOSSARY` | *(unset)* | Path to newline-separated glossary (or TSV: `canonical\tsurface\ttier`). |
| `CRISPASR_COHERE_V2_VERIFIED` | `1` *(with `rec_ctc`)* | Enable `vp5` baseline-preserving verified precision (`0` for unverified spotting). |
| `CRISPASR_COHERE_V2_VERIFIED_PRESET` | `strict` | `strict` (zero-regression default), `balanced` (higher entity recall), or `legacy` (`vp4.1`). |
| `CRISPASR_COHERE_V2_VERIFIED_LORA_SCORER` | `1` | Enable embedded LoRA during `vp5` candidate scoring while keeping Pass-1 & empty-context strictly `v0-R2` (`0` for pure-`v0` scorer). |
| `CRISPASR_COHERE_V2_VERIFIED_PREFIX_REUSE` | `1` | Reuse decoder self-attention KV prefix during candidate teacher-forcing verification. |
| `CRISPASR_COHERE_V2_VERIFIED_GPU_GATHER` | `1` | Gather candidate token log-probabilities on GPU without downloading full vocab logits. |
| `CRISPASR_COHERE_V2_SPOT_MIN_LLR` | `-3.6` | Minimum CTC LLR per label threshold for Stage-B spotting. |
| `CRISPASR_COHERE_V2_SPOT_PRINT` | *(unset)* | Print spotted terms and spotter latency to `stderr`. |
| `CRISPASR_COHERE_V2_CHUNK_SECONDS` | `35` | Internal chunk length in seconds (set `15` for ultra-low-VRAM hosts). |
| `CRISPASR_COHERE_V2_ENC_FLASH` | `0` | Set `1` on Apple Metal; keep `0` on Windows Vulkan. |
| `CRISPASR_COHERE_V2_CROSS_F16` | `1` | Keep cross-attention KV cache in F16 for lower VRAM. |

---

## License

Apache License 2.0, matching upstream [CrispASR](https://github.com/CrispStrobe/CrispASR) and [`cattworks/kiita-nano-gguf`](https://huggingface.co/cattworks/kiita-nano-gguf).
