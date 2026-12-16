# Kiita Nano (`vp4.1`) in CrispASR

This branch (`kiita-vp4`) adds native C++17 support for [**Kiita Nano v1.5.0**](https://huggingface.co/cattworks/kiita-nano-gguf) on top of upstream [CrispASR](https://github.com/CrispStrobe/CrispASR):

- **Layer-18 `RecognitionCtcHead` (`rec_ctc.*`)** — 16,385-class AED-vocab CTC head embedded in `kiita-nano-v1.5.0-q4k_enc_q8_dec-rec_ctc.gguf` (`313 MiB`).
- **2-Stage CTC Keyword Spotter (`src/cohere_v2_spotter.{h,cpp}`)** — Stage-A acoustic pooling + Stage-B duration-aware multi-occurrence CTC Viterbi with Layer-18 10 ms word-boundary (`wb.*`) refinement, scaling cleanly to thousands of custom vocabulary terms.
- **Baseline-Preserving Verified Precision Decoder (`vp4.1`, `src/cohere_v2_verified.{h,cpp}`)** — unconditioned decode is authoritative; localized prompted edits are accepted only after passing AED teacher-forced scoring, local checked CTC, right-context grammaticality, and confident-baseline checks.
- **Standalone Lean C-ABI Library (`kiita_cohere_v2`)** — shared library target for embedding directly in desktop / Rust / Python applications.

---

## Quickstart (One-Command Custom Vocabulary ASR)

### 1. Build `crispasr-cli`

**macOS (Apple Silicon / Metal):**
```bash
git clone -b kiita-vp4 https://github.com/cattworks-studio/CrispASR.git
cd CrispASR
cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DCRISPASR_BUILD_EXAMPLES=ON
cmake --build build --target crispasr-cli -j
```

**Linux (CPU or Vulkan / CUDA):**
```bash
git clone -b kiita-vp4 https://github.com/cattworks-studio/CrispASR.git
cd CrispASR
# Add -DGGML_VULKAN=ON or -DGGML_CUDA=ON for GPU acceleration
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCRISPASR_BUILD_EXAMPLES=ON
cmake --build build --target crispasr-cli -j
```

**Windows (Vulkan or CUDA):**
```powershell
git clone -b kiita-vp4 https://github.com/cattworks-studio/CrispASR.git
cd CrispASR
cmake -B build -DGGML_VULKAN=ON -DCRISPASR_BUILD_EXAMPLES=ON
cmake --build build --config Release --target crispasr-cli --parallel
```

> To build only the lean shared library (`libkiita_cohere_v2` / `kiita_cohere_v2.dll`) without the other backends, build `--target kiita_cohere_v2`.

### 2. Download `Kiita Nano v1.5.0` GGUF (`313 MiB`)

```bash
hf download cattworks/kiita-nano-gguf kiita-nano-v1.5.0-q4k_enc_q8_dec-rec_ctc.gguf --local-dir .
```

### 3. Run with a Custom Vocabulary (`vp4.1` enabled automatically)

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
  -m kiita-nano-v1.5.0-q4k_enc_q8_dec-rec_ctc.gguf \
  -l en -nt -f audio.wav
```

On Windows PowerShell:

```powershell
$env:CRISPASR_COHERE_V2_GLOSSARY = "glossary.txt"
$env:CRISPASR_COHERE_V2_SPOT_PRINT = "1"
.\build\bin\Release\crispasr.exe `
  -m kiita-nano-v1.5.0-q4k_enc_q8_dec-rec_ctc.gguf `
  -l en -nt -f audio.wav
```

When a model contains the embedded Layer-18 `rec_ctc` head and `CRISPASR_COHERE_V2_GLOSSARY` is set, **`vp4.1` verified precision is active automatically**.

---

## Environment Variables (`cohere_v2` / Kiita)

| Variable | Default | Purpose |
| --- | --- | --- |
| `CRISPASR_COHERE_V2_GLOSSARY` | *(unset)* | Path to newline-separated glossary (or TSV: `canonical\tsurface\ttier`). |
| `CRISPASR_COHERE_V2_VERIFIED` | `1` *(with `rec_ctc`)* | Enable `vp4.1` baseline-preserving verified precision (`0` for unverified spotting). |
| `CRISPASR_COHERE_V2_SPOT_MIN_LLR` | `-3.6` | Minimum CTC LLR per label threshold for Stage-B spotting. |
| `CRISPASR_COHERE_V2_SPOT_PRINT` | *(unset)* | Print spotted terms and spotter latency to `stderr`. |
| `CRISPASR_COHERE_V2_CHUNK_SECONDS` | `15` | Internal chunk length in seconds for long audio. |
| `CRISPASR_COHERE_V2_ENC_FLASH` | `0` | Set `1` on Apple Metal; keep `0` on Windows Vulkan. |
| `CRISPASR_COHERE_V2_CROSS_F16` | `1` | Keep cross-attention KV cache in F16 for lower VRAM. |

---

## License

Apache License 2.0, matching upstream [CrispASR](https://github.com/CrispStrobe/CrispASR) and [`cattworks/kiita-nano-gguf`](https://huggingface.co/cattworks/kiita-nano-gguf).
