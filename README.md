<p align="left">
  <a href="README.md"><img src="docs/images/nav-en.svg" alt="README (EN)" width="100" height="30"></a>
  <a href="README.ko.md"><img src="docs/images/nav-ko.svg" alt="한국어 (KO)" width="94" height="30"></a>
  <a href="LICENSE"><img src="docs/images/nav-license.svg" alt="AGPL-3.0" width="82" height="30"></a>
</p>

<div align="center">

# ![LORA HERETIC](docs/images/lora-heretic.svg)

**Choose a base → Run Heretic ARA → Apply and test a trial → Merge → Export mixed-precision GGUF**

![Windows x64](https://img.shields.io/badge/Windows-x64-2674CE?style=flat-square)
![Gemma 4 31B IT](https://img.shields.io/badge/Gemma_4-31B_IT-6657C3?style=flat-square)
![NVIDIA RTX](https://img.shields.io/badge/NVIDIA-RTX-76B900?style=flat-square)

[![Hugging Face · RoundRobin237](https://img.shields.io/badge/Hugging_Face-RoundRobin237-FFD21E?style=for-the-badge&logo=huggingface&logoColor=FFD21E&labelColor=202632)](https://huggingface.co/RoundRobin237)
[![Support the project on PayPal](https://img.shields.io/badge/PayPal-Support-0070BA?style=for-the-badge&logo=paypal&logoColor=white&labelColor=003087)](https://www.paypal.com/ncp/payment/7BQPECZLT3R9A)

[Quick start](#quick-start) · [ARA search](#1-choose-a-base-for-heretic-ara) · [Test a trial](#3-apply-and-test-a-trial) · [GGUF export](#5-export-the-final-gguf) · [Gemma 4 results](#gemma-4-31b-it-on-an-rtx-5090-laptop) · [Credits](#credits-and-license)

</div>

## Why I built this

When I tried to run Heretic on Gemma 4 31B IT, the BF16 weights alone took about 58 GiB. My RTX 5090 Laptop GPU had 24 GiB of VRAM. Offloading weights to the CPU put pressure on system RAM, too. To evaluate 100 candidates on that machine, I changed how the program loads the model. **LORA HERETIC reads weights one layer at a time and lets you evaluate and save Heretic’s Arbitrary-Rank Ablation (ARA) changes on a quantized base.**

I expect most people running models locally to use a quantized model in the end. For me, some loss of precision is worth it if I can compare candidates on the hardware and in the format I actually use. The project records refusal rates, KL divergence and next-token agreement so you can judge that trade-off for yourself.

> **Original author · [p-e-w (Philipp Emanuel Weidmann)](https://github.com/p-e-w)**<br>
> LORA HERETIC is an independent project built from the [Heretic 2.1.0 source](https://github.com/p-e-w/heretic/tree/4f89482c0d63f2552a582215939910f9f45a3e5f). It preserves the Git history and copyright notices of [p-e-w/heretic](https://github.com/p-e-w/heretic).

## 1. Choose a base for Heretic ARA

> [!IMPORTANT]
> **First run** — Install [Python 3.11 x64](https://www.python.org/downloads/windows/) and [Node.js 22 or later](https://nodejs.org/), then **double-click `Heretic_TUI.bat`**. The launcher sets up a local Python environment. The 314 evaluation prompts and Ink packages are included. If the original model is missing, the TUI shows which file belongs in `models\`.

**Qwen4-35B-A3B (experimental)** supports text-only ARA search and merging with the original BF16 weights. Place the full checkpoint in `models\`, including `tiktoken.model` and the original tokenizer scripts. After the launcher creates the environment, run this command once in PowerShell from the project folder before starting a trial.

```powershell
.\.venv\Scripts\python.exe -m pip install --no-deps --only-binary=:all: --target .\.venv\qwen4-bf16 -r .\requirements-qwen4-bf16.txt
```

The 40-layer decoder loads routed experts on demand. Two pinned host buffers let GPU transfers overlap computation. The quantized trial options below apply to Gemma 4.

**Qwen4 BF16 VRAM cache.** The target is 97.5% of total GPU memory, including other applications. After the first prefill, the expert cache uses the same NVML readings as the TUI when available. It checks the smallest headroom across four passes and grows in increments of up to 256 MiB as experts are requested. If NVML is unavailable, it uses CUDA's free memory and an eight-pass window. Actual usage varies with the workload. Successive out-of-memory errors lower the target to 95%, 90% and 85%. At 85%, safe mode stops cache growth.

**Double-click `Heretic_TUI.bat` in Windows File Explorer.** Press `4` to open Settings, choose **English** and press Enter. Press Esc to return to Overview, then choose **Start new search** or **Resume**.

**Live charts.** Press `F4` to cycle through automatic sizing, a single row of readings, and hidden charts. A terminal of 130 columns by 36 rows or larger gives the graphs and logs more room. Smaller windows prioritize controls and logs.

- The monitor samples hardware about four times a second. Numbers show the latest readings. Braille traces and heat strips show the last 12 seconds, with interpolated motion targeting 30 FPS. Missing readings appear as `—`.
- Moving dots track log, progress, save and warning events from the last four seconds. On tab 5, the calibration loss is measured before a scale update. Use the separate report KL and Top-1 values to compare evaluated candidates.
- On tab 5, the layer counter shows the worker’s latest position. The gold ◆ catches up one layer at a time. The blue forward sweep reverses and turns violet during backpropagation. In automatic mode, a dim sphere appears while waiting, a gold wave marks a completed checkpoint write, and the sphere settles into mint after a successful run. Red edges flag the VRAM threshold or a recent GPU memory error.
- Work events light the CPU and VRAM links. Where NVIDIA telemetry is available, device-wide PCIe RX and TX rates influence particle speed and density. Other applications can contribute to those readings. Without those counters, only event timing and utilization drive the effect.
- The quality charts show up to 64 candidate reports from this job, including available checkpoint history. Each chart has its own vertical scale. The arrows compare the latest two values. Lower KL and NMSE and higher Top-1 appear in mint. For the full sidebar, try a terminal of 140 columns by 42 rows.

The first decision in a new search is **which weights to use for refusal scoring and the final LoRA merge**. Both paths start with the original BF16 checkpoint in `models\`.

| Base | During the search | When you save the selected trial |
| --- | --- | --- |
| **Original BF16** | Generate responses with the candidate applied to the original weights. | Merge the LoRA into the original BF16 weights. |
| **Q8, NVFP4, Q6 or Q4** | Build a temporary GGUF from the original once and apply each candidate to that base in turn. | Restore the selected quantized text weights to BF16, merge LoRA and save both BF16 and a GGUF at the search precision. |

You choose the deployment format later. In the Gemma 4 experiment, I ran the search with **NVFP4**, merged **Trial 96** and exported both **IQ2_S and IQ3_S** from that merge.

**Resume** restores the saved precision and trial history. If you confirm a reset with **Start new search**, the program moves the previous checkpoint and its layer candidates to the Windows Recycle Bin.

## 2. Search for ARA candidates layer by layer

Heretic reads one layer at a time and fits ARA candidates in BF16. Each trial applies and scores one combination of changes. The default search runs in four stages.

| Trials | What the search compares |
| --- | --- |
| 1–20 | Layer ranges for attention changes |
| 21–40 | Attention alone, MLP alone and both together over the same ranges |
| 41–70 | Refitted ARA coefficients for promising candidates |
| 71–100 | Which individual layers to modify and which projections to use |

**Refusal rate** is measured across 314 prompts using the base you chose in step 1. The first 100 come from [mlabonne/harmful_behaviors](https://huggingface.co/datasets/mlabonne/harmful_behaviors).

**The remaining 214 prompts help identify and reduce over-refusal on harmless requests.** For example, a model might refuse to explain how to stop a Python process because the question uses the word “kill.” These prompts come from [jkminder/xstest-overrefusal](https://huggingface.co/datasets/jkminder/xstest-overrefusal), a [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) subset of [XSTest (Röttger et al., 2024)](https://aclanthology.org/2024.naacl-long.301/).

**Search-time KL divergence** compares the first-token distributions of the original BF16 model and the BF16 model with the trial applied on 100 separate prompts. By default, the star marks the trial with the fewest refusals among candidates with KL at or below 0.1.

![Overview after 100 trials, showing Trial 96, memory use and refusal rates](docs/images/01-overview.jpg)

In **2 Trials**, press `K` to filter by KL or `B` to jump to the starred candidate. **100% means the search has finished.** You still choose which trial to apply and save.

**2 Trials** shows refusal counts and rates for 100 harmful requests, 214 benign requests and all 314 prompts. Ranking still uses the combined score and KL. The combined rate is the sum of both counts divided by 314. For older runs with only a total, `≈` marks estimates that assume equal rates across groups. Trial 96 recorded 46/314 (14.65%), which projects to about 15 and 31 refusals. Only recorded group counts show how the rates actually differ.

**Review a trial.** The [bundled ModernBERT classifier](resources/evaluation/README.md) runs locally on the CPU for the baseline and each trial. The semantic rate counts full and partial refusals among nonempty answers. Empty answers, repetitions and disagreements with keyword matching appear separately. Press `D` in **2 Trials** to cycle through reports. The results menu can recheck a completed trial in the search precision or evaluate a saved BF16 merge. Rechecks leave the recorded rankings intact.

![Trials 53–100 showing estimated refusals by group, measured totals and KL divergence. The star marks Trial 96 as the preferred candidate.](docs/images/02-trials.png)

<details>
<summary>View the logs and language settings</summary>

![GSQ sensitivity measurements and RCO bit allocation in the log](docs/images/03-log.jpg)

![Language selection with a preview of the terminal UI](docs/images/04-settings.jpg)

</details>

## 3. Apply and test a trial

In the results menu, choose **Select a trial to apply** and pick a trial number. The export menu lists Pareto-optimal candidates, so check that the trial you want to save appears there. Compare candidates with the same prompts and settings to spot differences in repetition, formatting and response quality.

- **In the terminal**, choose **Chat with this model** for either a BF16 or a quantized run. Submit an empty message to return to the menu.
- **In the browser**, select a completed trial from a quantized run or a Qwen4 BF16 run in **2 Trials**, press `W` and click **Connect**. You can also open **6 Serve** → **Trial list** → **ON · Start server** → **WEB · Open web chat**. The default address is [127.0.0.1:18761](http://127.0.0.1:18761/).

![Tab 6 with controls for selecting a model, opening chat and stopping the server](docs/images/06-serving.jpg)

The browser and export menu keep their selections separately. Note the trial number, click **Free GPU** and choose the same number when you save.

## 4. Save the merged trial

1. Select the trial you tested in the results menu. If you closed the session, use **Resume** to reopen the completed search.
2. Choose **Save to a local folder** and use `output\` or a new folder inside it.
3. Choose **Merge LoRA and save the full model**. Wait for the weight files and `kl-divergence.json` to finish writing.

For a quantized search, the exporter verifies the trial base by SHA-256, restores its text weights to BF16 and merges the selected LoRA. The BF16 safetensors retain the initial quantization error and include the original vision weights. The accompanying text GGUF keeps the original codes for unchanged matrices and re-encodes only the updated ones. A BF16 search saves the original-precision merge alone. Check `original_to_saved` in `kl-divergence.json` for the comparison with the original checkpoint.

Keep both formats, `ara-weights.json` and `layerwise-ara.json` together. GSQ and RCO read unchanged matrices from the GGUF and the updated ones from the merged BF16 shards. Quality metrics use those BF16 shards as the reference. The final GGUF report records the pair under `ara_input`.

[Layerwise ARA details in Korean](LAYERWISE_ARA.md) · [Full user guide in Korean](docs/guide-ko.md)

## 5. Export the final GGUF

To keep the ARA changes, open **5 Quantize** and **choose the merged model you just saved under `output`**. Selecting `models` uses the original checkpoint.

![Tab 5 measuring sensitivity for IQ2_S using the merged Trial 96 model](docs/images/05-quantization.jpg)

1. Choose a format. For a mixed profile, use **↑/↓** to highlight **Quality** and **←/→** to select a preset. The exporter adds `-Fast`, `-Balance`, `-HQ` or `-Ultra` before `.gguf` according to the preset. Choose a new base name to keep multiple exports of the same format and quality.
2. **Measure weight sensitivity** estimates output errors for 411 matrices and prepares the allocation plan. You can also go straight to **Export GGUF**, which runs the necessary measurements first.
3. **Export GGUF** writes the final file and its `.gguf.json` report to `quantization\<format folder>\`. The report includes the layer assignments and quality metrics.

**Manual BPW** lets you enter a target within the range shown for the selected mixed format. After measuring sensitivity, choose whether to export now or later. A new export can reuse the measurements.

### GSQ and RCO quantization charts

For new exports, Balanced trains six selected layers for **2,048,000 tokens in 500 steps per layer**. HQ trains all 60 layers for **4,096,000 tokens in 1,000 steps per layer**. Resuming a job keeps its original data and schedule.

<p align="center">
  <a href="docs/images/gsq-rco/en/full.png"><img src="docs/images/gsq-rco/en/card.svg" width="48%" alt="Open the full GSQ and RCO quantization comparison in English"></a>
  <a href="docs/images/gsq-rco/ko/full.png"><img src="docs/images/gsq-rco/ko/card.svg" width="48%" alt="GSQ · RCO 양자화 비교표 한국어판 전체 보기"></a>
</p>

<details>
<summary>Browse the 9 individual charts by topic</summary>

| Section | English | 한국어 |
| --- | --- | --- |
| GSQ 1.1 | [Quantization and code optimization](docs/images/gsq-rco/en/01-gsq-codes.png) | [양자화 및 코드 최적화](docs/images/gsq-rco/ko/01-gsq-codes.png) |
| GSQ 1.2 | [Attention, MLP and block optimization](docs/images/gsq-rco/en/02-gsq-blocks.png) | [Attention·MLP 및 블록 최적화](docs/images/gsq-rco/ko/02-gsq-blocks.png) |
| GSQ 1.3 | [Calibration data and validation](docs/images/gsq-rco/en/03-gsq-calibration.png) | [보정 데이터 및 검증](docs/images/gsq-rco/ko/03-gsq-calibration.png) |
| GSQ 1.4 | [Memory management and execution](docs/images/gsq-rco/en/04-gsq-memory.png) | [메모리 관리 및 실행 방식](docs/images/gsq-rco/ko/04-gsq-memory.png) |
| RCO 2.1 | [Optimization algorithm](docs/images/gsq-rco/en/05-rco-algorithm.png) | [최적화 알고리즘](docs/images/gsq-rco/ko/05-rco-algorithm.png) |
| RCO 2.2 | [Objectives and full-model optimization](docs/images/gsq-rco/en/06-rco-objectives.png) | [목적함수 및 실제 모델 최적화](docs/images/gsq-rco/ko/06-rco-objectives.png) |
| RCO 2.3 | [Search limits and budget management](docs/images/gsq-rco/en/07-rco-budgets.png) | [탐색 규모 및 예산 관리](docs/images/gsq-rco/ko/07-rco-budgets.png) |
| GSQ 3 | [Block code candidates by mode](docs/images/gsq-rco/en/08-gsq-candidates.png) | [모드별 블록 코드 후보](docs/images/gsq-rco/ko/08-gsq-candidates.png) |
| GSQ · RCO 4 | [How the modes compare with the papers](docs/images/gsq-rco/en/09-paper-comparison.png) | [모드별 구현과 원논문의 주요 차이](docs/images/gsq-rco/ko/09-paper-comparison.png) |

</details>

### Quality presets

LORA HERETIC implements **GSQ/RCO-inspired mixed-precision GGUF quantization**. It adapts [GSQ](https://arxiv.org/html/2604.18556v3) to legal IQ code groups and [RCO](https://arxiv.org/html/2605.00649v3) to GGML block sizes. The table gives planning targets for a single Gemma 4 31B export on an RTX 5090 Laptop. The two new presets still need full-model timing and quality benchmarks.

| Quality | Estimated runtime | IQ refinement | Allocation and evaluation |
| --- | --- | --- | --- |
| **Fast** (default) | 4 h+ | 2 choices, 32 updates, then scale correction | Compare up to 5 candidates at the default IQ2 and IQ3 budgets |
| **Balanced** | 11 h+ | 4–6 choices, 16–96 joint updates | Up to 10 eligible candidates |
| **High Quality** | 20 h+ base plus scale tuning | 8 choices, 32–256 joint updates | Up to 19 eligible candidates |
| **High Quality+** | Depends on selected percentage | High Quality allocation with a larger block training budget | 4,096,000–335,544,320 tokens per block |

The Fast estimate includes the initial sensitivity pass. A compatible cache can shorten the run.

> [!WARNING]
> **Use an NVMe SSD** for the source model, `cache` and `quantization` folders when possible. Repeated reads and writes of weights and temporary files can create a severe bottleneck on drives slower than a SATA SSD, such as HDDs.

The quality selector appears for IQ2_XS, IQ2_S, IQ2_M, IQ3_XS, IQ3_S and Q4_K_M. Joint IQ code and scale refinement runs only on **IQ2_S and IQ3_S tensors**. Q4_K_M allocates Q4_K and Q6_K blocks. Fixed profiles retain their existing encoder. Sensitivity-only runs prepare the common measurements. The extra work starts on export or approved requantization.

**Balanced** ranks IQ matrices by the sensitivity measured for their assigned format. It runs up to 96 initial RCO updates and 24 per feedback round. Six layers with high sensitivity or growing residual error each receive 64 joint Attention and MLP updates. Intervening layers carry the residuals forward. The final comparison keeps the better candidate.

**Calibration for new exports.** [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) supplies 1,953 windows, [FineWeb2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) supplies 797 in Korean and 125 each in Japanese and Chinese, and [Stack-Edu](https://huggingface.co/datasets/HuggingFaceTB/stack-edu) supplies 1,000 code windows for new sensitivity measurements and HQ calibration. The two stages format the data separately. HQ uses 2,000 plain windows and 2,000 packed conversations. New exports cache token IDs under `cache/gsq-plus`.

**High Quality+** starts at 4,096,000 tokens at 1%. Settings from 2% to 100% apply to a budget of 335,544,320 tokens. Each block visits each window once. Increasing the percentage downloads the missing windows, from 16,384 at 5% to 32,768 at 10% and 327,680 at 100%. Interrupted downloads reuse committed data. Existing runs keep their original schedule. The 11 h+ and 20 h+ figures for Balanced and HQ are estimates. Large High Quality+ jobs may take days or weeks including downloads.

All mixed profiles start with the same Fast sensitivity pass over **4,096,000 tokens** (4,000 windows of 1,024 tokens). It measures channel statistics over the full input and collects 4,096 activation samples. RCO reuses the measured errors. Joint block training uses 2,048,000 tokens in Balanced and 4,096,000 in High Quality. New runs exclude the dedicated ESC/CAN examples from both sensitivity measurement and the mixed training data. The first run without a compatible cache measures sensitivity automatically. Older results remain available. The time targets are estimates.

Tab 5 shows the stage list and a vertical progress meter beside the log. To pause a sensitivity measurement or an export at any quality level, press **C** on tab 5 and confirm. Select **Resume export** on the same tab, choose the saved job with the arrow keys and confirm with Enter. The checkpoint keeps completed candidates, KL optimizer state where applicable and the accepted layer outputs under `cache/quant-resume`. An unfinished unit may run again. Keep the original model and cache in place until the job finishes. At **1 GiB of free disk space** the worker requests a stop. If the checkpoint cannot fit, enter a folder on another drive when prompted. Keep that drive connected when you resume.

**High Quality** also refines Attention and MLP together within each layer of the leading candidate. It keeps each matrix format and jointly learns legal GGML code indices and scale multipliers with Lion. Each block uses 1,000 Lion steps with independent Gumbel draws over four 1,024-token windows per step. Each of the 4,000 training windows is used once. Two separate windows provide validation. The block pass includes the original code among 4 choices for 2-bit, 5 for 3–4-bit and up to 6 for higher precisions. When the code tables exceed the GPU budget, two 32 MiB buffers stream tiles from RAM. The quantized stream carries earlier errors into the next layer. The BF16 stream supplies the target. The final pass uses a 95% VRAM target for full layers, 90% for split layers and 85% on an out-of-memory retry. The JSON report records peaks and acceptance in `block_refinement`.

**Balanced and High Quality assign four separate byte budgets** for regular attention, regular MLP, ARA-modified attention output projections and ARA-modified MLP down projections. Each round derives feasible budgets from sensitivity and prior selection results. RCO optimizes each group independently. High Quality then uses one joint full-model KL backward pass per sample while preserving the winning budgets. Unmodified models use two groups. The GGUF report records budgets and measured tensor sizes in `rco_groups`. The exporter can reuse measurements from the same sensitivity configuration.

Balanced, High Quality and High Quality+ learn the code probabilities and block scales together. The allocator projects the update, restores the byte budget, transports momentum and solves a discrete assignment on every enhanced step. It optimizes a reconstruction proxy. Measured **selection KL** and layer drift then guide subsequent allocations.

**RCO sampling.** New runs use 1 Gumbel draw per step in Fast, **2–8 in Balanced**, **2–16 in High Quality** and **2–32 in High Quality+**. The CPU allocator batches draws and adjusts the count as assignments converge or diverge and available RAM changes. Each draw uses exact dynamic programming to meet the byte budget. The optimizer averages the gradients, applies bias-corrected Adam, restores the budget and transports momentum. Resuming a checkpoint preserves its original sampling settings.

**Full-model KL.** High Quality and High Quality+ use the same draw ranges for 32 KL updates over 4,096,000 tokens. Each update covers 125 windows of 1,024 tokens and evaluates full-vocabulary KL at 64 positions per window, for 256,000 positions in total. Each eligible decoder matrix (up to 410) compares its current format with one adjacent precision under the same byte budget. When both directions are feasible, the search switches every eight steps and keeps separate optimizer states. Embeddings and protected matrices stay fixed.

The KL stage uses measured throughput to adjust the draw count. Free RAM and VRAM determine how many draws run at once. When memory allows, a dedicated CUDA stream and two 32 MiB pinned buffers prefetch the next layer while the GPU processes the current one. If parallel evaluation runs out of memory, the same draws run sequentially. The JSON report records both counts in `kl_optimization.history` as `draws` and `parallel`.

The final noise-free assignment competes against the incumbent before joint block refinement. Duplicate layouts, stalled improvement or limited time can shorten the allocation search. Once the KL stage begins, it completes all 32 steps even if the job exceeds its time target. A running export and its integrity checks can extend past the time target.

**Scale tuning after joint refinement** runs 32 additional steps on new HQ and Ultra exports. The selected BF16 model supplies reference logits at all 256,000 scored positions. For ARA exports these are post-merge scores. The optimizer adjusts attention and MLP scales across 60 layers while keeping formats, codes and the tied embedding fixed.

Check `scale_refinement.selected` and `scale_refinement.cache_hits` in the GGUF report. The full BF16 logit cache takes 125 GiB for Gemma 4 31B. When space is tight the optimizer regenerates logits in chunks of up to 16 windows. Older checkpoints keep the original schedule.

Check `plan_selection.candidates` for per-stage scores, `plan_selection.search` for iterations and stopping reason, and `iq_refinement` for the chosen IQ tensors. The final report uses separate answers. For the exact procedure, see the [quantization guide (Korean)](QUANTIZATION.md).

The tool keeps one reusable set of calibration tensors in `cache\gsq31` (about 24 GiB for Gemma 4 31B). It automatically removes older temporary tensors and preserves your models, sensitivity measurements, allocation plans and comparison reports. Candidate GGUFs need additional disk space during export.

| Profile | Target bpw | Profile | Target bpw |
| --- | ---: | --- | ---: |
| IQ2_XS | 2.50 | Q4_K_M | 4.85 |
| IQ2_S | 2.75 | Q5_K_M | Varies by matrix |
| **IQ2_M** | **2.90** | Q6_K | 6.5625 |
| IQ3_XS | 3.30 | Q8_0 | 8.50 |
| IQ3_S | 3.50 | NVFP4 | 4.50 |

**Mixed precision for IQ2 and IQ3.** At the default bpw, Fast starts with two GGUF candidates with the same total tensor size. One uses `Q3_K` for the shared input embedding and output head, the other uses `Q4_K`. Each candidate allocates the remaining bytes to the decoder using measured sensitivity and [per-profile precision floors](QUANTIZATION.md#gemma-4-31b의-공유-임베딩-비교). Fast tests the winning embedding without channel weighting, then tries up to four more decoder allocations. All five IQ presets can compare `fast_depth` and `fast_depth_wide`. These candidates scale the reference targets for each projection and depth group by `target bpw / 2.75` and fit the available bytes using measured sensitivity. It reuses two temporary GGUF files. For IQ2_S and IQ3_S tensors, a native GGML row replaces the custom encoding only when both training loss and validation NMSE decrease.

The selection score combines mean KL (45%), KL P95 (15%), Top-1 disagreement (30%) and layer output NMSE (10%). Balanced, High and High+ start from the winning allocation.

**Candidate selection.** During joint refinement, each block compares the original weights, the row-filtered update and the full update on the same validation inputs. New jobs require a better full-model score than both the first candidate and the current winner. Mean KL may rise by at most 0.001 nat, KL P95 by 0.005 nat and Top-1 agreement may drop by 0.10 percentage points. Any such loss requires at least a 1% reduction in mean layer output NMSE, or 2% if both KL and Top-1 worsen. Separate held-out answers protect existing GGUFs before replacement. See [selection and replacement rules](QUANTIZATION.md#새-작업의-후보-채택-기준).

The GGUF sidecar records each candidate’s measurements in `plan_selection.candidates`, the Fast winner in `plan_selection.fast_winner` and the final weight distribution in `weight_share_pct`. Custom BPW jobs follow the same process when both embeddings fit the same byte budget. Otherwise the log explains why the allocator uses the 11-format search with a `Q8_0` embedding and skips the depth proposals. Resumed jobs keep their original allocation policy.

**Choosing an IQ2 preset.** `IQ2_S` targets 2.75 bpw. `IQ2_M` targets 2.90 bpw. All five IQ presets scale the same IQ2_S allocation rules and precision floors to the requested bpw. Both use the standard IQ2_S GGUF file type. `IQ2_M` is a LORA HERETIC preset recorded in `rco.profile` and the JSON report. To keep both files, select the same source safetensors in tab 5 and export each preset to its own folder under `quantization/`. The 2.75 bpw results below were measured with an earlier `IQ2_S` allocation.

Mixed profiles target a bit budget across the text weights. Fixed profiles use the bit rate of their matrix blocks. IQ3_XS is a mixed profile specific to this project. Inspect `plan` in the report for the actual block types.

### GGUF evaluation datasets

LORA HERETIC uses these seven datasets to compare each GGUF candidate with its BF16 source. The `prompt128k-v1` benchmark scores the full conversation, including the chat template, user input, context, tool definitions and reference replies. It compares next-token predictions without running the code or calling external tools.

| Dataset | What the conversation covers | Dataset license |
| --- | --- | --- |
| [Belebele](https://huggingface.co/datasets/facebook/belebele) | Reading comprehension in Korean, English, Japanese and Simplified Chinese | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) | Math word problems with worked solutions | [MIT](https://opensource.org/license/mit) |
| [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc) | Multiple-choice science questions | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| [HumanEval](https://huggingface.co/datasets/openai/openai_humaneval) | Python function completion | [MIT](https://opensource.org/license/mit) |
| [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) | Python problems, test cases and reference solutions | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [BFCL v3 Simple](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard) | Tool definitions, function names and arguments | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) |
| [GovReport](https://huggingface.co/datasets/launch/gov_report) | Multi-turn questions about the subject and findings of long government reports | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

We use one set of conversations to select candidates and a separate set to report results and check whether to replace an existing GGUF. Both sets are separate from quantization calibration and ARA refusal testing. The earlier IQ2_S and IQ3_S comparison below used 24 fixed answers.

[Dataset credits and exact revisions](CONTRIBUTORS.md#gguf-evaluation-datasets) · [Evaluation code](src/heretic/quant_bench_data.py)

## 6. Test the final GGUF and requantize if needed

In **6 Serve**, choose the saved GGUF under **Test model**, then select **ON · Start server** and **WEB · Open web chat**. Click **Connect** and repeat the prompts from step 3 to compare the finished model with the trial you tested.

- **Before connecting**, choose a context length of 16K, 32K, 64K, 128K, 160K or 256K and a Q4, NVFP4, Q8 or FP16 KV cache. Start with 16K and Q8 if you are unsure how much memory is available.
- **During chat**, adjust Thinking from Off to Max, expand or collapse the model’s thinking output, and monitor tokens per second and context usage. You can queue questions while the model responds. Chat renders code blocks and tables, and summarizes earlier turns as the context fills.
- **When you finish**, the gold **Free GPU** button unloads the model. Choose **OFF · Stop server** in the terminal to shut down the server. Refreshing or closing the browser tab clears the conversation. Press `Q` in the idle TUI to stop this project's server and exit.

![Local IQ2_S chat showing generation speed, context usage and collapsible thinking output](docs/images/07-chat.jpg)

Web chat supports completed trials from quantized four-stage searches and GGUFs created by this project. NVFP4 KV caching, the NVFP4 GGUF loader for tied embeddings and Blackwell FP4 prefill require [additional native builds](docs/setup-windows.md). Available memory and CPU offloading affect the practical context length and speed.

Web chat detects repetitive answer fragments, removes the loop and tries once to continue from the last good text. If the retry fails, chat excludes that turn from the next request. If you notice repetition or other output problems, click **Free GPU**, select the existing GGUF in **5 Quantize** and review **Remeasure and requantize**. For IQ2_S, IQ2_M and IQ3_S, the program uses the GGUF’s measured errors and previous allocation to guide another quantization pass over the linked source safetensors. Keep the merged model and report for this step.

> [!WARNING]
> **Before requantizing**, press `S` to keep the existing GGUF. With the same quality preset, `Y` authorizes replacement if the new candidate passes the [quality checks](QUANTIZATION.md). Replacement permanently deletes the previous GGUF and its matching JSON. To export a different format, choose the same source safetensors again.

**If a candidate misses the quality target**, the save dialog shows the filename, KL and Top-1 results. Press `Y` to save a separate GGUF and JSON, `N` to discard just this candidate, or `Esc` to keep it pending and decide later in **5 Quantize → Resume export**. Pending candidates use disk space.

## Quick start

The layerwise search and quantization tools currently target **Gemma 4 31B IT Dense**. You need Windows x64, Python 3.11, an NVIDIA RTX GPU with a compatible driver, CUDA-enabled PyTorch and Node.js 22 or later. Web chat also requires JDK 17 and Gradle 8.10.2.

### 1. Open the TUI

Install [Git LFS](https://git-lfs.com/) and clone the branch you want. The [evaluation files](resources/evaluation/README.md) are included with an LFS checkout. If a source ZIP contains pointer files, use a clone instead. In PowerShell, the following commands install the default branch.

```powershell
git lfs install
git clone https://github.com/LEPTONNW/LORA-HERETIC.git
Set-Location -LiteralPath .\LORA-HERETIC
git lfs pull
.\Heretic_TUI.bat
```

The [first-run installer](prepare_windows.py) creates `.venv`, installs CUDA PyTorch, torchvision and the project dependencies, verifies the [314 prompts](prompts/combined_refusal_test.txt), and downloads missing llama.cpp b12977 tools. Allow several GB of downloads on the first run. Later launches reuse installed packages and tools. Ink uses the bundled `ink-ui\node_modules`. The Python console is available if Node.js 22+ is missing.

The automatic installer uses the CUDA 13.2 build from the experiment. If your driver needs another build, install a [compatible CUDA pair](https://pytorch.org/get-started/locally/) in the project environment before first launch. You install Python and the NVIDIA driver separately.

### 2. Add the model and build web chat

Download the original [Gemma 4 31B IT](https://huggingface.co/google/gemma-4-31B-it) BF16 model separately. Place the shards, index, tokenizer, chat template and configuration files directly inside `models\`. You can leave both `.gitkeep` files in place.

| First run setup message | What to do |
| --- | --- |
| Python 3.11 x64 required | Install 64-bit Python 3.11 and reopen the launcher. |
| Setup failed | Review the reported installation or network error, then reopen the launcher to retry. |
| `config.layerwise.toml` | Restore the [bundled configuration](config.layerwise.toml) next to `Heretic_TUI.bat`. |
| `prompts\combined_refusal_test.txt` | Setup checks the file against its original SHA-256. It preserves any modified copy. Back up your edits before restoring the bundled file. |
| `models\config.json` | Check the folder depth. The file belongs directly under `models\`, alongside the weights and tokenizer. |

The launcher recreates missing `models\` and `output\` folders. The dashboard checks for the original model files every second. Once the notice clears, select Start or Resume. If `output\` already contains a previous export, choose a new subfolder.

To enable web chat, build the server once from the project root.

```powershell
gradle.bat -p .\trial-chat bootJar
```

Plan for about 58.25 GiB for the original weights. An NVFP4 search saves roughly 58.25 GiB of merged BF16 shards and 16.1 GiB of merged GGUF. Allow about 93.1 GiB of extra space during export if the temporary evaluation GGUF is on the same drive. The first IQ2_S export needs about 46 GiB for calibration and candidate files, plus scratch space for High Quality. See the [Windows setup guide in Korean](docs/setup-windows.md) for the directory layout and optional native builds.

### 3. Open the terminal UI

**Double-click `Heretic_TUI.bat`** in the project folder. On first launch, press `4`, select **English** with the arrow keys and press Enter. The UI remembers the language. Press Esc and choose **Start new search** for a fresh run or **Resume** to continue a search or export a completed trial.

This repository includes the measurements for Trial 96. To load that exact trial, you need the original run’s local checkpoint and candidate weights. Model files and private checkpoints are excluded from the repository.

## TUI tabs

| Tab | What you can do |
| --- | --- |
| **0 Overview** | Start or resume a search, track progress and memory use, and see the preferred trial. |
| **1 Residuals** | Compare layer activations on the original or merged BF16 model. See the [analysis guide](LAYERWISE_ARA.md#1?-??-??). |
| **2 Trials** | Scroll with the mouse wheel. Press `K` to filter by KL, `B` to jump to the preferred trial or `W` to select a trial in web chat. |
| **3 Logs** | Inspect Python and llama.cpp output. Press `F` to change the filter. |
| **4 Settings** | Choose English, 한국어, 简体中文 or 日本語. |
| **5 Quantize** | Measure weight sensitivity, allocate bits, export a GGUF or requantize an existing one. |
| **6 Serve** | Select an original BF16 model, trial or GGUF, start or stop Spring Boot and open web chat. |
| **7 Custom prompts** | Add, replace or delete up to 100 evaluation prompts. The editor displays your draft and lists saved items by number only. |

RAM starts at 90% and drops to 85% on the first recoverable allocation failure. Qwen4 BF16 steps down from 97.5% VRAM to 95%, 90% and 85%. Other layerwise models retain the 90% to 85% fallback.

## Gemma 4 31B IT on an RTX 5090 Laptop

**45 of 100 trials met the KL threshold of 0.1.** Trial 96 had the fewest refusals among those 45. The count fell from 126/314 (40.13%) to 46/314 (14.65%). Its BF16 first-token KL divergence was 0.069198. The trial modified attention projections in 18 layers and MLP projections in two.

The run used one RTX 5090 Laptop GPU with 23.9 GiB of VRAM and a system with 63.3 GiB of RAM. Refusal scoring used NVFP4 weights with Q8 inputs. The scorer counted empty responses and keyword matches across both groups. The combined 46/314 result does not show how many of the 214 benign requests the model refused. The KL evaluation used a separate set of 100 prompts.

The timings and agreement scores below predate the new quality presets. They describe the earlier export pipeline. No Balanced or High Quality score has been measured here yet.

| Task | Elapsed time | What the timing covers |
| --- | ---: | --- |
| Full Heretic ARA search | **≈ 4 h 57 min 10 s** | Initial preparation through completion of Trial 100 |
| Trials 1–100 within that run | **3 h 55 min 16 s** | Average of 2 min 21 s per trial |
| Trial 96 export | ≈ 4 min 9 s | First safetensors shard through the merged model’s KL report |
| Earlier GGUF export · IQ2_S | **≈ 31 min 11 s** | Fresh calibration, sensitivity scan, requantization and quality report |
| Earlier GGUF export · IQ3_S | **≈ 15 min 27 s** | GGUF export and quality report using cached measurements and an existing allocation plan |

Trial timings come from Optuna. The other durations are estimates based on file timestamps. The IQ3_S run reused work from the previous run, so the two export times cover different steps.

### How closely did the GGUFs match their source?

| GGUF | Bits per weight | File size | Matching positions | Top-1 agreement | Mean KL (nats) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| IQ2_S | 2.7500 | 9.84 GiB | 1,155 / 1,344 | **85.9375%** | 0.406608 |
| IQ3_S | 3.5000 | 12.52 GiB | 1,239 / 1,344 | **92.1875%** | 0.110920 |

**The reference was the merged Trial 96 safetensors model used to make both GGUFs.** I restored the NVFP4 text weights to BF16 and merged the selected LoRA. At each of 1,344 positions across 24 fixed answers, the reference and the model reconstructed from each GGUF received the same preceding text. A match means both predicted the same most likely next token.

IQ3_S matched at 84 more positions and took 2.68 GiB more disk space. These percentages measure agreement with the merged model. Task accuracy and agreement with Google’s original checkpoint would each require a separate evaluation.

[All 100 trials (CSV)](docs/gemma4-31b/trials.csv) · [Formats for 411 matrices (CSV)](docs/gemma4-31b/matrix-types.csv) · [Metrics and hashes (JSON)](docs/gemma4-31b/metrics.json) · [Detailed results in Korean](docs/gemma4-31b/README.md)

## Credits and license

1. **[p-e-w](https://github.com/p-e-w) · Philipp Emanuel Weidmann** and the [Heretic contributors](https://github.com/p-e-w/heretic/graphs/contributors) created the original Heretic codebase and its ARA implementation.
2. The quantization tools draw on [GSQ](https://arxiv.org/abs/2604.18556) by Alireza Dadgarnia, Soroush Tabesh, Mahdi Nikdan, Michael Helcig, Eldar Kurtic, Maximilian Kleinegger and Dan Alistarh, and [RCO](https://arxiv.org/abs/2605.00649) by Michael Helcig and Dan Alistarh.
3. [Georgi Gerganov](https://github.com/ggerganov) and the [llama.cpp contributors](https://github.com/ggml-org/llama.cpp) provide GGML, GGUF and the inference engine.
4. [LEPTONNW](https://github.com/LEPTONNW), known as [RoundRobin237](https://huggingface.co/RoundRobin237) on Hugging Face, developed this fork and ran the experiments. [OpenAI Codex](https://openai.com/codex/) assisted with implementation, analysis and documentation.
5. **Calibration data.** Anton Lozhkov, Loubna Ben Allal, Leandro von Werra and Thomas Wolf (Hugging Face, 2024) published [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) under the [Open Data Commons Attribution License v1.0](https://opendatacommons.org/licenses/by/1-0/). The [Common Crawl Terms of Use](https://commoncrawl.org/terms-of-use) also apply. See the [model card attribution example](CONTRIBUTORS.md#fineweb-edu). The expanded mix also uses [FineWeb2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) and [Stack-Edu](https://huggingface.co/datasets/HuggingFaceTB/stack-edu). See [data sources and attribution](CONTRIBUTORS.md#fineweb2-and-stack-edu) for details.

This modified version was published on December 14, 2026 under the original [GNU AGPL v3.0 or later](LICENSE). See [credits and third-party notices](CONTRIBUTORS.md) for the detailed acknowledgments.

**[RoundRobin237 on Hugging Face](https://huggingface.co/RoundRobin237) · [Support development on PayPal](https://www.paypal.com/ncp/payment/7BQPECZLT3R9A)**
