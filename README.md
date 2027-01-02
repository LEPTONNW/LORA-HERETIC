<p align="left">
  <a href="README.md"><img src="docs/images/nav-en.svg" alt="README (EN)" width="100" height="30"></a>
  <a href="README.ko.md"><img src="docs/images/nav-ko.svg" alt="한국어 (KO)" width="94" height="30"></a>
  <a href="LICENSE"><img src="docs/images/nav-license.svg" alt="AGPL-3.0" width="82" height="30"></a>
</p>

<div align="center">

# ![LORA HERETIC](docs/images/lora-heretic.svg)

**Search for ARA edits one layer at a time, compare trials and export GGUF on Windows.**

[![Hugging Face · RoundRobin237](https://img.shields.io/badge/Hugging_Face-RoundRobin237-FFD21E?style=for-the-badge&logo=huggingface&logoColor=FFD21E&labelColor=202632)](https://huggingface.co/RoundRobin237)
[![Support development on PayPal](https://img.shields.io/badge/PayPal-Support-0070BA?style=for-the-badge&logo=paypal&logoColor=white&labelColor=003087)](https://www.paypal.com/ncp/payment/7BQPECZLT3R9A)

[Quick start](#quick-start) · [Trials](#search-and-compare-trials) · [Web chat](#web-chat) · [Export](#save-and-quantize) · [Results](#gemma-4-results) · [Credits](#credits-and-license)

</div>

Gemma 4 31B IT needed about **58 GiB** for its BF16 weights. My laptop GPU had **24 GiB** of VRAM, and moving the weights to system RAM left little room to work. I adapted [p-e-w’s Heretic](https://github.com/p-e-w/heretic) to load one layer at a time. For local use, I was willing to trade some precision for the ability to test refusal rates on the quantized model I would actually run.

| Original checkpoint | ARA search precision | Example export |
| --- | --- | --- |
| [Gemma 4 31B IT](https://huggingface.co/google/gemma-4-31B-it) · Dense | BF16, Q8, NVFP4, Q6, Q4 | [Mixed-precision GGUF](https://huggingface.co/RoundRobin237/Gemma4-31B-Heretic-ARA-GSQ-RCO) |
| [Qwen4 35B A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) · MoE | BF16 · experimental, text only | [NVFP4 W4A16 and BF16](https://huggingface.co/RoundRobin237/Qwen4-35B-A3B-Heretic-ARA-NVFP4-W4A16) |

**Search precision and export format are separate choices.** For example, I searched on NVFP4, merged Gemma Trial 96, then used that one merge to produce IQ2_S and IQ3_S.

## Quick start

Use **Windows x64** with an NVIDIA RTX GPU and compatible driver. Install [Python 3.11 x64](https://www.python.org/downloads/windows/), [Node.js 22+](https://nodejs.org/) for the terminal UI and [Git LFS](https://git-lfs.com/). Keep the model and cache on an **NVMe SSD** if possible. Repeated reads can make the drive a bottleneck, especially on an HDD.

**Clone the project in PowerShell** to get the source and [bundled evaluation resources](resources/evaluation/README.md).

```powershell
git lfs install
git clone https://github.com/LEPTONNW/LORA-HERETIC.git
Set-Location -LiteralPath .\LORA-HERETIC
git lfs pull
```

These commands check out `main`. For the development branch with the **Residuals** tab, run `git switch feature/gsq-measurement-history` before the first launch.

1. **Double-click `Heretic_TUI.bat`.** On first launch it creates `.venv`, installs CUDA PyTorch and the project dependencies, and downloads missing llama.cpp tools. Press `4` to choose a language, then `Esc` to return to **0 Overview**.
2. **Put one original BF16 checkpoint in `models\`.** Keep `models\config.json`, the safetensors shards and index, tokenizer and chat template together. The TUI reports missing files. An extra folder between `models\` and `config.json` prevents detection.

<details>
<summary><strong>Qwen4 only</strong> · Install the BF16 dependencies before the first search</summary>

Include `tiktoken.model` and the original tokenizer scripts. After the launcher creates `.venv`, run this once from the project root.

```powershell
.\.venv\Scripts\python.exe -m pip install `
    --no-deps --only-binary=:all: `
    --target .\.venv\qwen4-bf16 `
    -r .\requirements-qwen4-bf16.txt
```

The 40-layer decoder fetches routed experts on demand. The cache targets 97.5% of total VRAM including other applications. On successive out-of-memory errors the target drops to 95%, 90% and 85%.

</details>

<details>
<summary>Installation help and disk space</summary>

- The [first-run installer](prepare_windows.py) reads the [layerwise configuration](config.layerwise.toml) from the project folder. Keep it next to the launcher.
- If an LFS file is a short text pointer, run `git lfs pull` in the project folder. For driver compatibility and manual setup, see the [Windows guide](docs/setup-windows.md) (Korean).
- In the Gemma experiment, the source used about 58.25 GiB. Saving an NVFP4 search took up to 93.1 GiB more with the temporary GGUF on the same drive. Allow extra space for quantization and checkpoints.

</details>

## Search and compare trials

In **0 Overview**, choose **Start new search** and select the base for refusal scoring. **Resume** restores the previous search, including its precision. Confirming a reset moves the previous checkpoint and layer candidates to the Recycle Bin.

Heretic fits **Arbitrary-Rank Ablation (ARA)** changes in BF16. Each trial tests one combination. The search narrows the layer range, compares attention and MLP changes, then adjusts the best combinations.

<p align="center">
  <a href="docs/images/01-overview.jpg"><img src="docs/images/01-overview.jpg" alt="Gemma search after 100 trials" width="48%"></a>
  <a href="docs/images/02-trials.png"><img src="docs/images/02-trials.png" alt="Trial 96 and the refusal counts by group" width="48%"></a>
</p>

Open **2 Trials**. Press `K` to filter by KL, `B` to jump to the starred trial and `D` to compare evaluation reports. The star marks the fewest refusals among trials with **KL ≤ 0.1** by default. Check repetitions and empty answers before picking a trial to test.

<details>
<summary>How the 100 trials work, what the scores mean and how to add prompts</summary>

Trials 1–20 compare attention layer ranges. Trials 21–40 compare attention, MLP and both together. Trials 41–70 refit ARA coefficients. Trials 71–100 adjust individual layers and projections.

| Measure | What it tells you |
| --- | --- |
| Refusal rate | The default set combines 100 [harmful requests](https://huggingface.co/datasets/mlabonne/harmful_behaviors) and 214 [XSTest prompts](https://huggingface.co/datasets/jkminder/xstest-overrefusal) that check for over-refusal. `≈` marks estimates when an older run recorded only the total. |
| Search KL ↓ | Difference between the original and trial BF16 first-token distributions on 100 separate [harmless_alpaca](https://huggingface.co/datasets/mlabonne/harmless_alpaca) prompts. |
| Response review | [ModernBERT](resources/evaluation/README.md) runs locally alongside keyword scoring. It counts full and partial refusals among nonempty answers. The report lists disagreements, empty answers and repetition separately. |

**7 Custom prompts** accepts up to 100 extra evaluation items, bringing the total to 414. You can see a draft while typing. After saving, select its number to replace or delete it. These items affect evaluation. ARA uses separate calibration data.

</details>

<details>
<summary>Inspect layers, logs and live charts</summary>

**1 Residuals** compares two input groups on the original or merged BF16 model. Press `Enter` to analyze, `↑`/`↓` to inspect a layer and `M` to switch conditions. Qwen4 supports separate Thinking on/off views. [Analysis guide](LAYERWISE_ARA.md#1번-잔차-분석) (Korean)

**3 Logs** shows worker output. Press `F` to filter and `F4` to change the chart layout. Hardware readings refresh about four times a second. In **5 Quantize**, the live loss is measured before the scale update. Compare candidates using the evaluation report. **4 Settings** switches between English, Korean, Chinese and Japanese.

<p align="center">
  <a href="docs/images/03-log.jpg"><img src="docs/images/03-log.jpg" alt="Filtered execution log" width="48%"></a>
  <a href="docs/images/04-settings.jpg"><img src="docs/images/04-settings.jpg" alt="Language settings" width="48%"></a>
</p>

</details>

## Web chat

For optional browser testing, install **JDK 17** and **Gradle 8.10.2**. Build the local server once from the project root.

```powershell
gradle.bat -p .\trial-chat bootJar
```

1. In **6 Serve**, select an original BF16 model, a supported trial or a saved GGUF. To preselect a trial from **2 Trials**, press `W`.
2. Choose **Start server** → **Open web chat**. At [127.0.0.1:18761](http://127.0.0.1:18761/), set the context length and KV cache, then click **Connect**. For a fair comparison, keep the same prompt, Thinking level and cache settings.
3. Note the trial number and click **Free GPU**. Select the same number again when exporting. **Stop server** shuts down chat. Refreshing the page clears the conversation.

<details>
<summary>Chat preview, context length and KV cache options</summary>

<p align="center">
  <a href="docs/images/06-serving.jpg"><img src="docs/images/06-serving.jpg" alt="Model and server controls" width="48%"></a>
  <a href="docs/images/07-chat.jpg"><img src="docs/images/07-chat.jpg" alt="Local chat with code blocks, generation speed and context usage" width="48%"></a>
</p>

Start with **16K context and Q8** if memory is tight. Options go up to 256K. BF16 weights support BF16, Q8 or NVFP4 KV storage. GGUF options include Q4, NVFP4, Q8 and FP16. Some GGUF modes need [additional native builds](docs/setup-windows.md#5-장치-선택과-선택-기능).

Queue messages while the model replies, expand its thinking output and track generation speed and context use. The chat summarizes older turns as the context fills.

</details>

## Save and quantize

At 100%, the search is complete. To save a model, highlight a trial in **2 Trials** and press `Enter`. Select **LoRA adapter only** or **Merged model (safetensors)** and press `Enter` again. Find the result in `output\`.

| What you want | What to select in **5 Quantize** |
| --- | --- |
| Keep the selected trial’s changes | The **merged model** under `output\` with its tokenizer and ARA metadata |
| Quantize the original checkpoint | The model under `models\` |
| Improve an existing export | Its GGUF under `quantization\`. Keep the source BF16 and matching report. |

When the search used a quantized base, the exporter restores its text weights to BF16 before merging. **The original quantization error remains.** Keep the paired GGUF and `layerwise-ara.json` with the merged weights.

### Mixed-precision GGUF

Choose a format and quality preset, then select **Export GGUF**. It runs any missing measurements and writes the GGUF and `.gguf.json` report under `quantization\` in a format-specific folder. If you started with **Measure weight sensitivity**, choose **Export GGUF** afterward to turn the plan into a model.

| Profile | Target bpw | Profile | Target bpw |
| --- | ---: | --- | ---: |
| IQ2_XS | 2.50 | IQ3_XS | 3.30 |
| IQ2_S | 2.75 | IQ3_S | 3.50 |
| IQ2_M | 2.90 | Q4_K_M | 4.85 |

These targets are average bits per weight (bpw). **IQ2_M** uses the IQ2_S GGUF type with a larger budget. You can also set a manual budget or use Q5_K_M, Q6_K, Q8_0 or NVFP4.

### Quality presets

Times are estimates for the main Gemma 4 31B pass. Allow extra time for follow-up steps. Hardware and cache reuse affect the total.

| Preset | Optimization and follow-up | Estimate |
| --- | --- | ---: |
| Fast | Measure sensitivity and compare bit allocations | 4 h+ |
| Balanced | Optimize six sensitive layers, then refine for 8 steps | 11 h+ |
| High Quality | Optimize full-model KL and all 60 layers, then refine for 16 steps | 20 h+ |
| High Quality+ | Increase the calibration budget (1–100%), then refine for 24 steps | Days to weeks |

High Quality+ can use **400 GB or more**. It downloads missing data as the budget grows from 4,096,000 to 335,544,320 tokens per block.

### Qwen4 NVFP4

Choose **NVFP4** → **GPU input bits** → **Export Safetensors + GGUF**. Allow about **91 GiB** of free space. The output includes the safetensors directory, a text GGUF with MTP, a separate vision projector (`mmproj-*.gguf`) and the JSON report.

Routed experts use NVFP4, PLE n-grams use FP8, and the other safetensors retain their source precision. W4A4, W4A8 and W4A16 select FP4, Q8 and BF16 inputs respectively. Choose a compatible runtime for the mode you export. KV cache precision is set separately in chat.

<details>
<summary>Pause, resume, refine or replace a GGUF</summary>

- **Pause an export.** Press `C` in tab 5 and confirm. Choose **Resume export** to continue. Keep the original files and `cache\quant-resume\`. At 1 GiB free, the worker requests a stop. If the checkpoint will not fit, enter a folder on another drive.
- **Refine an existing export.** Select the GGUF and choose **Iterative refinement**, `+`, `++` or `+++` for 8, 16, 24 or 32 steps. Keep the linked BF16 source. The final candidate gets a separate name. For Qwen4 NVFP4, refinement requires the W4A16 bundle.
- **Requantize.** In the replacement dialog, `S` saves a separate file. `Y` authorizes permanent replacement of the existing GGUF and JSON if the candidate passes the checks.
- **Quality target missed.** This is a different dialog. `Y` saves the candidate separately, `N` discards it and `Esc` keeps it pending for a later decision.

![Sensitivity measurement and export controls](docs/images/05-quantization.jpg)

</details>

### GSQ and RCO

LORA HERETIC adapts [GSQ](https://arxiv.org/abs/2604.18556) to valid GGML codes and [RCO](https://arxiv.org/abs/2605.00649) to the byte cost of each matrix. The [quantization guide](QUANTIZATION.md) covers allocation, validation and recovery.

<p align="center">
  <a href="docs/images/gsq-rco/en/full.png"><img src="docs/images/gsq-rco/en/card.svg" width="48%" alt="GSQ and RCO comparison chart in English"></a>
  <a href="docs/images/gsq-rco/ko/full.png"><img src="docs/images/gsq-rco/ko/card.svg" width="48%" alt="GSQ · RCO 양자화 비교표 한국어판"></a>
</p>

<details>
<summary>Browse the nine charts and read the evaluation protocol</summary>

**GSQ** · [Code selection](docs/images/gsq-rco/en/01-gsq-codes.png) · [Attention and MLP](docs/images/gsq-rco/en/02-gsq-blocks.png) · [Calibration](docs/images/gsq-rco/en/03-gsq-calibration.png) · [Memory](docs/images/gsq-rco/en/04-gsq-memory.png)

**RCO** · [Optimizer](docs/images/gsq-rco/en/05-rco-algorithm.png) · [Objectives](docs/images/gsq-rco/en/06-rco-objectives.png) · [Byte budgets](docs/images/gsq-rco/en/07-rco-budgets.png)

**Comparison** · [Code candidates](docs/images/gsq-rco/en/08-gsq-candidates.png) · [Differences from the papers](docs/images/gsq-rco/en/09-paper-comparison.png)

New Gemma runs measure sensitivity on 4,096,000 tokens. Balanced budgets 2,048,000 tokens per selected block and High Quality budgets 4,096,000. Each layer in joint optimization has a 2% ceiling on code changes per matrix. The mixed-precision search compares allocations at a fixed budget. For new runs, a candidate must maintain or improve both mean KL and Top-1. Ties go to lower KL P95, then lower layer output NMSE.

The [current benchmark](src/heretic/quant_bench_data.py) uses separate sets of 128,000 input tokens for selection and reporting. It scores next-token predictions throughout each conversation, including prompts, tool definitions and reference replies. It never executes the example code or calls the tools. The reference is the BF16 model used for export. Check the JSON report for the evaluation method. A weights-only evaluation leaves KL and Top-1 empty.

| Evaluation area | Datasets |
| --- | --- |
| Korean, English, Japanese and Chinese | [Belebele](https://huggingface.co/datasets/facebook/belebele) |
| Math and science | [GSM8K](https://huggingface.co/datasets/openai/gsm8k) · [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc) |
| Programming | [HumanEval](https://huggingface.co/datasets/openai/openai_humaneval) · [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) |
| Tool calls and long context | [BFCL v3 Simple](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard) · [GovReport](https://huggingface.co/datasets/launch/gov_report) |

[Authors, licenses and dataset revisions](CONTRIBUTORS.md#gguf-evaluation-datasets)

</details>

## Gemma 4 results

On a single RTX 5090 Laptop GPU (23.9 GiB VRAM, 63.3 GiB system RAM), **45 of 100 trials** met the KL threshold. **Trial 96** had the fewest refusals in that group. It changed 18 attention layers and two MLP layers.

| Search metric | Baseline | Trial 96 |
| --- | ---: | ---: |
| Refusals on NVFP4 with Q8 inputs | 126/314 (40.13%) | **46/314 (14.65%)** |
| First-token KL against the BF16 original ↓ | 0 | **0.069198** |

The run counted empty responses and keyword matches. Only the combined count is available for this run.

**GGUF comparison.** Both exports used the merged Trial 96 weights as their reference. This earlier test covered 1,344 positions in 24 fixed answers. Top-1 counts how often two models predict the same next token. It does not measure answer correctness.

| Metric | IQ2_S | IQ3_S |
| --- | ---: | ---: |
| Bits per weight | 2.75 | 3.50 |
| File size | 9.84 GiB | 12.52 GiB |
| Matching positions | 1,155 | 1,239 |
| **Top-1 agreement ↑** | **85.9375%** | **92.1875%** |
| Mean KL ↓ | 0.406608 | 0.110920 |

IQ3_S matched **84 more positions** at a cost of **2.68 GiB**. The current full-conversation benchmark uses different inputs and scoring positions.

<details>
<summary>Recorded times and experiment files</summary>

These measurements predate the current presets. Trial times come from Optuna. Other durations are estimates from file timestamps.

| Task | Elapsed |
| --- | ---: |
| Preparation and 100 trials | 4 h 57 min 10 s |
| Trials alone | 3 h 55 min 16 s |
| Trial 96 merge and KL report | 4 min 9 s |
| IQ2_S with fresh measurements | 31 min 11 s |
| IQ3_S with cached measurements and allocation | 15 min 27 s |

[Experiment notes](docs/gemma4-31b/README.md) · [100 trials](docs/gemma4-31b/trials.csv) · [411 matrices](docs/gemma4-31b/matrix-types.csv) · [Metrics and hashes](docs/gemma4-31b/metrics.json)

</details>

## Credits and license

- **[p-e-w · Philipp Emanuel Weidmann](https://github.com/p-e-w)** and the [Heretic contributors](https://github.com/p-e-w/heretic/graphs/contributors) created [Heretic 2.1.0](https://github.com/p-e-w/heretic/tree/4f89482c0d63f2552a582215939910f9f45a3e5f), the basis of this fork and its ARA implementation.
- The quantizer draws on [GSQ](https://arxiv.org/abs/2604.18556) by Alireza Dadgarnia and colleagues, [RCO](https://arxiv.org/abs/2605.00649) by Michael Helcig and Dan Alistarh, and [llama.cpp](https://github.com/ggml-org/llama.cpp) by Georgi Gerganov and contributors.
- [LEPTONNW](https://github.com/LEPTONNW), known as [RoundRobin237](https://huggingface.co/RoundRobin237) on Hugging Face, developed this fork and ran the experiments with assistance from [OpenAI Codex](https://openai.com/codex/).

Calibration uses [FineWeb-Edu](CONTRIBUTORS.md#fineweb-edu), [FineWeb2 and Stack-Edu](CONTRIBUTORS.md#fineweb2-and-stack-edu). The [XSTest subset](https://huggingface.co/datasets/jkminder/xstest-overrefusal) is credited to [Röttger et al.](https://aclanthology.org/2024.naacl-long.301/) and jkminder under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

[GNU AGPL v3.0 or later](LICENSE) · [Full credits and third-party notices](CONTRIBUTORS.md) · [User guide in Korean](docs/guide-ko.md)
