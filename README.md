# GPU VRAM requirements

How much GPU memory (VRAM) do popular AI models need, and which GPU is the smallest one that fits? This repo is an open reference table plus a tiny calculator (Python CLI and a single HTML page), maintained by [VRAMfarm](https://vramfarm.com), a per-minute GPU rental in Europe with cards from 10 to 192 GB.

- `data/models.json` / `data/models.csv`: 41 models with approximate VRAM, task and precision
- `data/gpus.json` / `data/gpus.csv`: 20 NVIDIA GPUs with memory size, memory type, bandwidth, TFLOPS and TDP
- `calc/vram.py`: command-line estimator, standard library only
- `calc/index.html`: the same calculator as a static web page (works offline and on GitHub Pages)

## How much VRAM does each model need?

Values are in the precision people usually run the model in: fp8 for most image and video models, 4-bit for large language models. "Smallest GPU that fits" means the smallest card in `data/gpus.json` with at least that much memory; models bigger than one card show the smallest multi-GPU setup.

| Model | Task | Precision | VRAM (GB) | Smallest GPU that fits |
|---|---|---|---:|---|
| Stable Diffusion 1.5 | image | fp16 | ~6 | 10 GB: RTX 3080 |
| SDXL 1.0 | image | fp16 | ~10 | 10 GB: RTX 3080 |
| Flux.1 dev | image | fp8 | ~16 | 16 GB: RTX 5080, RTX 5070 Ti, RTX 4060 Ti 16GB |
| SDXL + ControlNet + LoRA | image | fp16 | ~16 | 16 GB: RTX 5080, RTX 5070 Ti, RTX 4060 Ti 16GB |
| Flux.1 schnell | image | fp8 | ~16 | 16 GB: RTX 5080, RTX 5070 Ti, RTX 4060 Ti 16GB |
| Qwen-Image | image | fp8 | ~24 | 24 GB: L4, RTX 4090, RTX A5000 |
| SD 3.5 Large | image | fp16 | ~24 | 24 GB: L4, RTX 4090, RTX A5000 |
| Flux.1 dev (fp16) | image | fp16 | ~24 | 24 GB: L4, RTX 4090, RTX A5000 |
| Qwen-Image-Edit | image | fp8 | ~24 | 24 GB: L4, RTX 4090, RTX A5000 |
| HiDream-O1 Image Dev | image | fp8 | ~24 | 24 GB: L4, RTX 4090, RTX A5000 |
| Qwen-Image (fp16) | image | fp16 | ~48 | 48 GB: L40S, L40, RTX A6000 |
| Qwen-Image-Edit (fp16) | image | fp16 | ~48 | 48 GB: L40S, L40, RTX A6000 |
| Wan 2.2 5B | video | fp16 | ~22 | 24 GB: L4, RTX 4090, RTX A5000 |
| Wan 2.2 14B | video | fp8 | ~30 | 32 GB: RTX 5090 |
| Wan 2.2 14B (fp16) | video | fp16 | ~80 | 80 GB: H100 SXM, A100 80GB |
| Llama 3.2 3B | chat | 4bit | ~2 | 10 GB: RTX 3080 |
| Qwen2.5 7B | chat | 4bit | ~5 | 10 GB: RTX 3080 |
| DeepSeek R1 Distill 7B | chat | 4bit | ~5 | 10 GB: RTX 3080 |
| Llama 3.1 8B | chat | 4bit | ~6 | 10 GB: RTX 3080 |
| MiMo 9B | chat | 4bit | ~6 | 10 GB: RTX 3080 |
| Qwen3 8B | chat | 4bit | ~7 | 10 GB: RTX 3080 |
| Qwen2.5 14B | chat | 4bit | ~10 | 10 GB: RTX 3080 |
| Qwen3 14B | chat | 4bit | ~10 | 10 GB: RTX 3080 |
| DeepSeek R1 Distill 14B | chat | 4bit | ~10 | 10 GB: RTX 3080 |
| Qwen3 32B | chat | 4bit | ~21 | 24 GB: L4, RTX 4090, RTX A5000 |
| Qwen2.5 32B | chat | 4bit | ~22 | 24 GB: L4, RTX 4090, RTX A5000 |
| DeepSeek R1 Distill 32B | chat | 4bit | ~22 | 24 GB: L4, RTX 4090, RTX A5000 |
| Llama 3.3 70B | chat | 4bit | ~43 | 48 GB: L40S, L40, RTX A6000 |
| DeepSeek R1 Distill 70B | chat | 4bit | ~47 | 48 GB: L40S, L40, RTX A6000 |
| Qwen2.5 72B | chat | 4bit | ~48 | 48 GB: L40S, L40, RTX A6000 |
| Qwen3 235B | chat | 4bit | ~136 | 141 GB: H200 |
| Llama 3.1 405B | chat | 4bit | ~268 | 2x H200 (282 GB) |
| DeepSeek R1 / V3 (671B, MoE) | chat | 4bit | ~443 | 4x H200 (564 GB) |
| Whisper small / medium | voice | fp16 | ~6 | 10 GB: RTX 3080 |
| Chatterbox TTS | voice | fp16 | ~8 | 10 GB: RTX 3080 |
| Whisper large-v3 (faster-whisper) | voice | fp16 | ~8 | 10 GB: RTX 3080 |
| Whisper large-v3 | voice | fp16 | ~10 | 10 GB: RTX 3080 |
| Qwen3-TTS 1.7B | voice | fp16 | ~12 | 12 GB: RTX 3060 12GB |
| VoxCPM2 | voice | fp16 | ~12 | 12 GB: RTX 3060 12GB |
| Flux LoRA training | train | lora | ~24 | 24 GB: L4, RTX 4090, RTX A5000 |
| Llama 3.1 8B full fine-tune | train | full | ~70 | 80 GB: H100 SXM, A100 80GB |

Rule of thumb from the table: a 70B LLM in 4-bit needs a 48 GB card, 32B fits in 24 GB, 8B runs on almost anything with 10 GB or more. Flux and SDXL are comfortable on 16-24 GB; Wan 2.2 14B video wants 32-48 GB.

## The formula (LLMs)

```
VRAM (GB) ≈ parameters (billions) × bytes per parameter × 1.1
```

| Precision | Bytes per parameter | Typical formats |
|---|---:|---|
| 16-bit | 2.0 | fp16, bf16 |
| 8-bit | 1.0 | int8, fp8 |
| 4-bit | 0.6 | GPTQ, AWQ, GGUF Q4 (0.5 for the weights + quantization scales) |

The extra 10% covers the KV cache for a moderate context, CUDA context and framework buffers. The result is rounded up to a whole GB.

Example: Llama 3 70B in 4-bit is 70 × 0.6 × 1.1 = 46.2, so about **47 GB**: it fits one 48 GB card (RTX A6000, L40S, L40) but not a 24 GB or 32 GB one. In fp16 the same model needs about 154 GB: an H200 (141 GB) is not enough, a B200 (192 GB) or two 80 GB cards are.

Image, video, voice and training rows are not computed with this formula; they are typical measured setups (weights, text encoders, VAE and activations at common resolutions).

## Caveats

These numbers are **approximate**. Real memory use depends on:

- **context length**: the KV cache grows linearly with tokens; 32K or 128K context can add many GB on top of the weights (for example, Qwen3 32B with 32K context does not fit in 24 GB, while 8K context with a q8 KV cache does);
- **batch size** and the number of parallel requests (vLLM pre-allocates most of the card by default);
- **framework and settings**: Ollama, llama.cpp, vLLM, Transformers, ComfyUI and their offloading options all behave differently;
- **resolution and length** for image and video models; **optimizer and gradient checkpointing** for training.

If a model lands exactly on a card's size, pick the next card up or reduce context. Treat the table as a starting point, not a guarantee.

## Use the calculator

Command line (Python 3, no dependencies):

```bash
python calc/vram.py --params 70 --bits 4      # any LLM by size: 16, 8 or 4 bits
python calc/vram.py --model flux-dev-fp8      # a model from data/models.json
python calc/vram.py --list                    # all model ids
python calc/vram.py --gb 30                   # which GPUs have at least 30 GB
```

```
70B parameters at 4-bit: ~47 GB of VRAM (approximate)
Fits on 8 single GPU(s):
  L40S                       48 GB  GDDR6  datacenter
  L40                        48 GB  GDDR6  datacenter
  RTX A6000                  48 GB  GDDR6  workstation
  H100 SXM                   80 GB  HBM3   datacenter
  ...
```

Web page: open `calc/index.html` in a browser (double-click works) or enable GitHub Pages for this repo. Pick a model, or switch to "Any LLM by size" and enter parameters and precision; the page highlights every GPU the model fits on. The data is embedded in the page; after editing `data/*.json`, run `python calc/embed_data.py` to refresh it.

## Contributing

Measured a model on a real card and got a different number? Open an issue or a pull request against `data/models.json` (and the CSV), with the framework, precision and context length you used.

## Rent a GPU that fits

Once you know how much memory you need, you can rent a GPU that fits on [vramfarm.com](https://vramfarm.com): pick a card by VRAM, from 10 to 192 GB, billed per minute in EUR, with ready-made templates for ComfyUI, LLM chat and text to speech.

## License

- Code (`calc/`): [MIT](LICENSE)
- Data and text (`data/`, this README): [CC BY 4.0](LICENSE-DATA). You can reuse the tables anywhere, including commercially; please credit "VRAMfarm, gpu-vram-requirements" with a link to this repository or https://vramfarm.com.

Model names belong to their respective owners. Where a model license is known it is listed in `data/models.json` (`license` field); check the model card before commercial use.
