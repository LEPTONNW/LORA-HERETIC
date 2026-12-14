<p align="left">
  <a href="README.md"><img src="docs/images/nav-en.svg" alt="README (EN)" width="100" height="30"></a>
  <a href="README.ko.md"><img src="docs/images/nav-ko.svg" alt="한국어 (KO)" width="94" height="30"></a>
  <a href="LICENSE"><img src="docs/images/nav-license.svg" alt="AGPL-3.0" width="82" height="30"></a>
</p>

<div align="center">

# LORA HERETIC

**Layerwise ARA search, GGUF quantization and local chat on Windows**

![Windows x64](https://img.shields.io/badge/Windows-x64-2674CE?style=flat-square)
![Gemma 4 31B IT](https://img.shields.io/badge/Gemma_4-31B_IT-6657C3?style=flat-square)
![NVIDIA RTX](https://img.shields.io/badge/NVIDIA-RTX-76B900?style=flat-square)

[![Hugging Face · RoundRobin237](https://img.shields.io/badge/Hugging_Face-RoundRobin237-FFD21E?style=for-the-badge&logo=huggingface&logoColor=FFD21E&labelColor=202632)](https://huggingface.co/RoundRobin237)
[![Support the project on PayPal](https://img.shields.io/badge/PayPal-Support-0070BA?style=for-the-badge&logo=paypal&logoColor=white&labelColor=003087)](https://www.paypal.com/ncp/payment/7BQPECZLT3R9A)

[Quick start](#quick-start) · [Gemma 4 results](#gemma-4-31b-it-on-an-rtx-5090-laptop) · [Quantization](#export-a-gguf) · [Web chat](#chat-in-your-browser) · [Credits](#credits-and-license)

</div>

## Why I built this

When I tried to run Heretic on Gemma 4 31B IT, the BF16 weights alone took about 58 GiB. My RTX 5090 Laptop GPU had 24 GiB of VRAM. Offloading weights to the CPU put pressure on system RAM, too. To evaluate 100 candidates on that machine, I changed how the program loads the model. **LORA HERETIC reads weights one layer at a time and lets you evaluate and save Heretic’s Arbitrary-Rank Ablation (ARA) changes on a quantized base.**

I expect most people running models locally to use a quantized model in the end. For me, some loss of precision is worth it if I can compare candidates on the hardware and in the format I actually use. The project records refusal rates, KL divergence and next-token agreement so you can judge that trade-off for yourself.

> **Original author · [p-e-w (Philipp Emanuel Weidmann)](https://github.com/p-e-w)**<br>
> LORA HERETIC is an independent project built from the [Heretic 2.1.0 source](https://github.com/p-e-w/heretic/tree/4f89482c0d63f2552a582215939910f9f45a3e5f). It preserves the Git history and copyright notices of [p-e-w/heretic](https://github.com/p-e-w/heretic).

> [!TIP]
> After [setup](#quick-start), **double-click `Heretic_TUI.bat` in Windows File Explorer**. Press `4` to open Settings, choose **English** and press Enter. Press Esc to return to Overview, then choose **Start new search** or **Resume**.

![Overview after 100 trials, showing Trial 96, memory use and refusal rates](docs/images/01-overview.jpg)

## Gemma 4 31B IT on an RTX 5090 Laptop

**45 of 100 trials met the KL threshold of 0.1.** Trial 96 had the fewest refusals among those 45. The count fell from 126/314 (40.13%) to 46/314 (14.65%). Its BF16 first-token KL divergence was 0.069198. The trial modified attention projections in 18 layers and MLP projections in two.

The run used one RTX 5090 Laptop GPU with 23.9 GiB of VRAM and a system with 63.3 GiB of RAM. Refusal scoring used NVFP4 weights with Q8 inputs. The scorer counts empty responses and keyword matches across 314 prompts, including 214 benign prompts that can trigger over-refusal. The KL evaluation used a separate set of 100 prompts.

| Task | Elapsed time | What the timing covers |
| --- | ---: | --- |
| Full Heretic ARA search | **≈ 4 h 57 min 10 s** | Initial preparation through completion of Trial 100 |
| Trials 1–100 within that run | **3 h 55 min 16 s** | Average of 2 min 21 s per trial |
| Trial 96 export | ≈ 4 min 9 s | First safetensors shard through the merged model’s KL report |
| GSQ/RCO IQ2_S | **≈ 31 min 11 s** | Fresh calibration, sensitivity scan, requantization and quality report |
| GSQ/RCO IQ3_S | **≈ 15 min 27 s** | GGUF export and quality report using cached measurements and an existing allocation plan |

Trial timings come from Optuna. The other durations are estimates based on file timestamps. The IQ3_S run reused work from the previous run, so the two export times cover different steps.

### How closely did the GGUFs match their source?

| GGUF | Bits per weight | File size | Matching positions | Top-1 agreement | Mean KL (nats) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| IQ2_S | 2.7500 | 9.84 GiB | 1,155 / 1,344 | **85.9375%** | 0.406608 |
| IQ3_S | 3.5000 | 12.52 GiB | 1,239 / 1,344 | **92.1875%** | 0.110920 |

**The reference was the merged Trial 96 safetensors model used to make both GGUFs.** I restored the NVFP4 text weights to BF16 and merged the selected LoRA. At each of 1,344 positions across 24 fixed answers, the reference and the model reconstructed from each GGUF received the same preceding text. A match means both predicted the same most likely next token.

IQ3_S matched at 84 more positions and took 2.68 GiB more disk space. These percentages measure agreement with the merged model. Task accuracy and agreement with Google’s original checkpoint would each require a separate evaluation.

[All 100 trials (CSV)](docs/gemma4-31b/trials.csv) · [Formats for 411 matrices (CSV)](docs/gemma4-31b/matrix-types.csv) · [Metrics and hashes (JSON)](docs/gemma4-31b/metrics.json) · [Detailed results in Korean](docs/gemma4-31b/README.md)

## Quick start

The layerwise search and quantization tools currently target **Gemma 4 31B IT Dense**. You need Windows x64, Python 3.11, an NVIDIA RTX GPU with a compatible driver, CUDA-enabled PyTorch and Node.js 22 or later. Web chat also requires JDK 17 and Gradle 8.10.2.

### 1. Install the project

Open PowerShell and run the following commands. The PyTorch line uses the CUDA 13.2 build from the experiment. If your GPU or driver requires a different build, use the [PyTorch installer](https://pytorch.org/get-started/locally/) to choose a compatible Windows CUDA build for this virtual environment.

```powershell
git clone https://github.com/LEPTONNW/LORA-HERETIC.git
Set-Location -LiteralPath .\LORA-HERETIC
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch==2.15.0+cu132 torchvision==0.29.2+cu132 --index-url https://download.pytorch.org/whl/cu132
.\.venv\Scripts\python.exe -m pip install -e .
npm.cmd ci --prefix .\ink-ui --ignore-scripts --no-fund --no-audit
.\.venv\Scripts\python.exe .\prepare_windows.py
```

The [preparation script](prepare_windows.py) assembles and verifies the 314 evaluation prompts and downloads the pinned llama.cpp b12977 conversion and quantization tools.

### 2. Add the model and build web chat

Place the original [Gemma 4 31B IT](https://huggingface.co/google/gemma-4-31B-it) BF16 shards, index, tokenizer, chat template and configuration files directly inside `models\`. Check that `models\config.json` exists. To enable web chat, build the server once from the project root.

```powershell
gradle.bat -p .\trial-chat bootJar
```

Plan for about 58.25 GiB for the original weights. During the NVFP4 merge, the temporary restored model and the final export can take about 116 GiB of additional space together. The first IQ2_S export needs about 46 GiB for calibration and candidate files. See the [Windows setup guide in Korean](docs/setup-windows.md) for the directory layout and optional native builds.

### 3. Open the terminal UI

**Double-click `Heretic_TUI.bat`** in the project folder. On first launch, press `4`, select **English** with the arrow keys and press Enter. The UI remembers the language. Press Esc and choose **Start new search** for a fresh run or **Resume** to continue a search or export a completed trial.

This repository includes the measurements for Trial 96. To load that exact trial, you need the original run’s local checkpoint and candidate weights. Model files and private checkpoints are excluded from the repository.

## The six tabs

| Tab | What you can do |
| --- | --- |
| **1 Overview** | Start or resume a search, track progress and memory use, and see the preferred trial. |
| **2 Trials** | Scroll with the mouse wheel. Press `K` to filter by KL, `B` to jump to the preferred trial or `W` to select a trial in web chat. |
| **3 Logs** | Inspect Python and llama.cpp output. Press `F` to change the filter. |
| **4 Settings** | Choose English, 한국어, 简体中文 or 日本語. |
| **5 Quantize** | Measure weight sensitivity, allocate bits, export a GGUF or requantize an existing one. |
| **6 Serve** | Select a trial or GGUF, start or stop Spring Boot and open web chat. |

### Search and save a trial

**Start new search** offers BF16, Q8, Q6, Q4 and NVFP4 for evaluation. **Resume** restores the saved settings. If you already have a run, check which records will be reset before confirming a new search.

The default search spends 20 trials exploring layer ranges, 20 comparing attention and MLP projections, 30 refitting ARA and 30 refining individual layers. Candidate fitting and the search-time KL calculation use BF16. In quantized modes, each candidate’s changes are applied to a temporary model in the chosen format for refusal scoring. RAM and VRAM usage targets start at 90% each and can drop to 85% during recovery from memory pressure.

![Trials 51–100 with refusal counts, KL divergence and modified layer counts](docs/images/02-trials.jpg)

<details>
<summary>View the logs and language settings</summary>

![GSQ sensitivity measurements and RCO bit allocation in the log](docs/images/03-log.jpg)

![Language selection with a preview of the terminal UI](docs/images/04-settings.jpg)

</details>

To save a trial, choose it from the results menu, then select **Save to a local folder** → **Merge LoRA and save the full model**. The default destination is `output\`. For a quantized run, the precision in the filename identifies the base used for evaluation. The merged text weights are stored in BF16. Check `kl-divergence.json` for the comparison with the original model.

[Layerwise ARA details in Korean](LAYERWISE_ARA.md) · [Full user guide in Korean](docs/guide-ko.md)

### Export a GGUF

![Tab 5 measuring sensitivity for IQ2_S using the merged Trial 96 model](docs/images/05-quantization.jpg)

1. In **5 Quantize**, select `models` for the original weights or `output` for a merged export. To keep the ARA changes, choose the merged model.
2. Choose a format and filename. **Measure weight sensitivity** estimates the error for each matrix and calculates the bit allocation. **Export GGUF** runs any required measurements automatically.
3. Find the GGUF and its `.gguf.json` report together in `quantization\<format folder>\`. The report includes the layer assignments and quality metrics.

| Profile | Target bpw | Profile | Target bpw |
| --- | ---: | --- | ---: |
| IQ2_XS | 2.50 | IQ2_S | 2.75 |
| IQ3_XS | 3.30 | IQ3_S | 3.50 |
| NVFP4 | 4.50 | Q4_K_M | 4.85 |
| Q5_K_M | Varies by matrix | Q6_K | 6.5625 |
| Q8_0 | 8.50 | | |

Mixed profiles target a bit budget across the text weights. Fixed profiles use the bit rate of their matrix blocks. IQ3_XS is a mixed profile specific to this project. Inspect `plan` in the report for the actual block types.

> [!WARNING]
> **To create another format and keep your existing GGUF, select the same source safetensors again.** Selecting an existing GGUF under `quantization` starts a same-format replacement workflow. If you approve with `Y` and the new file meets the quality criteria, the program **permanently deletes the old GGUF and its matching JSON**. See the [replacement criteria in Korean](QUANTIZATION.md).

### Chat in your browser

In **6 Serve**, choose a test model, then select **ON · Start server** and **WEB · Open web chat**. The default address is [127.0.0.1:18761](http://127.0.0.1:18761/). The model loads when you click **Connect** in the browser.

![Tab 6 with controls for selecting a model, opening chat and stopping the server](docs/images/06-serving.jpg)

- **Before connecting**, choose a context length of 16K, 32K, 64K, 128K, 160K or 256K and a Q4, NVFP4, Q8 or FP16 KV cache. Start with 16K and Q8 if you are unsure how much memory is available.
- **During chat**, adjust Thinking from Off to Max, expand or collapse the model’s thinking output, and monitor tokens per second and context usage. You can queue questions while the model responds. Chat renders code blocks and tables, and summarizes earlier turns as the context fills.
- **When you finish**, the gold **Free GPU** button unloads the model. Choose **OFF · Stop server** in the terminal to shut down the server. Refreshing or closing the browser tab clears the conversation.

![Local IQ2_S chat showing generation speed, context usage and collapsible thinking output](docs/images/07-chat.jpg)

Web chat supports completed trials from quantized four-stage searches and GGUFs created by this project. NVFP4 KV caching, the NVFP4 GGUF loader for tied embeddings and Blackwell FP4 prefill require [additional native builds](docs/setup-windows.md). Available memory and CPU offloading affect the practical context length and speed.

## Credits and license

1. **[p-e-w](https://github.com/p-e-w) · Philipp Emanuel Weidmann** and the [Heretic contributors](https://github.com/p-e-w/heretic/graphs/contributors) created the original Heretic codebase and its ARA implementation.
2. The quantization tools draw on [GSQ](https://arxiv.org/abs/2604.18556) by Alireza Dadgarnia, Soroush Tabesh, Mahdi Nikdan, Michael Helcig, Eldar Kurtic, Maximilian Kleinegger and Dan Alistarh, and [RCO](https://arxiv.org/abs/2605.00649) by Michael Helcig and Dan Alistarh.
3. [Georgi Gerganov](https://github.com/ggerganov) and the [llama.cpp contributors](https://github.com/ggml-org/llama.cpp) provide GGML, GGUF and the inference engine.
4. [LEPTONNW](https://github.com/LEPTONNW), known as [RoundRobin237](https://huggingface.co/RoundRobin237) on Hugging Face, developed this fork and ran the experiments. [OpenAI Codex](https://openai.com/codex/) assisted with implementation, analysis and documentation.

This modified version was published on December 14, 2026 under the original [GNU AGPL v3.0 or later](LICENSE). See [credits and third-party notices](CONTRIBUTORS.md) for the detailed acknowledgments.

**[RoundRobin237 on Hugging Face](https://huggingface.co/RoundRobin237) · [Support development on PayPal](https://www.paypal.com/ncp/payment/7BQPECZLT3R9A)**
