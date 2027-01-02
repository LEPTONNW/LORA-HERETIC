<p align="left">
  <a href="README.md"><img src="docs/images/nav-en.svg" alt="README (EN)" width="100" height="30"></a>
  <a href="README.ko.md"><img src="docs/images/nav-ko.svg" alt="한국어 (KO)" width="94" height="30"></a>
  <a href="LICENSE"><img src="docs/images/nav-license.svg" alt="AGPL-3.0" width="82" height="30"></a>
</p>

<div align="center">

# ![LORA HERETIC](docs/images/lora-heretic.svg)

**Windows에서 층별로 ARA 후보를 탐색하고, Trial을 비교해 GGUF로 저장합니다.**

[![Hugging Face · RoundRobin237](https://img.shields.io/badge/Hugging_Face-RoundRobin237-FFD21E?style=for-the-badge&logo=huggingface&logoColor=FFD21E&labelColor=202632)](https://huggingface.co/RoundRobin237)
[![PayPal로 개발 후원하기](https://img.shields.io/badge/PayPal-Support-0070BA?style=for-the-badge&logo=paypal&logoColor=white&labelColor=003087)](https://www.paypal.com/ncp/payment/7BQPECZLT3R9A)

[빠른 시작](#빠른-시작) · [Trial 탐색](#trial-탐색과-비교) · [웹 채팅](#웹-채팅) · [저장과 양자화](#저장과-양자화) · [실험 결과](#gemma-4-실험-결과) · [기여자](#기여자와-라이선스)

</div>

제 노트북 GPU의 VRAM은 **24GiB**인데 Gemma 4 31B IT의 BF16 가중치만 약 **58GiB**였습니다. RAM도 빠듯해서 [p-e-w의 Heretic](https://github.com/p-e-w/heretic)을 수정해 한 번에 한 층씩 가중치를 불러오도록 했습니다. 실제로 쓸 양자화 모델에서 거부율을 비교할 수 있다면 약간의 정밀도 차이는 감수할 만하다고 봤습니다.

| 원본 모델 | ARA 탐색 정밀도 | 공개 결과물 |
| --- | --- | --- |
| [Gemma 4 31B IT](https://huggingface.co/google/gemma-4-31B-it) · Dense | BF16, Q8, NVFP4, Q6, Q4 | [혼합 정밀도 GGUF](https://huggingface.co/RoundRobin237/Gemma4-31B-Heretic-ARA-GSQ-RCO) |
| [Qwen4 35B A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) · MoE | BF16 · 텍스트 전용(실험 단계) | [NVFP4 W4A16과 BF16](https://huggingface.co/RoundRobin237/Qwen4-35B-A3B-Heretic-ARA-NVFP4-W4A16) |

**탐색 정밀도와 최종 저장 형식은 따로 고릅니다.** 예를 들어 Gemma 실험에서는 NVFP4로 탐색하고 Trial 96을 병합한 뒤, 그 병합본 하나로 IQ2_S와 IQ3_S를 만들었습니다.

## 빠른 시작

**Windows x64**와 NVIDIA RTX GPU, 호환 드라이버가 필요합니다. [Python 3.11 64비트](https://www.python.org/downloads/windows/), 터미널 화면용 [Node.js 22 이상](https://nodejs.org/), [Git LFS](https://git-lfs.com/)를 설치하세요. 가중치를 반복해서 읽기 때문에 모델과 캐시는 **NVMe SSD**에 두는 것을 권장합니다. 느린 드라이브에서는 디스크 대기 시간이 길어질 수 있습니다.

**PowerShell에서 저장소를 복제**하고 Git LFS로 [내장 평가 자료](resources/evaluation/README.md)를 받습니다.

```powershell
git lfs install
git clone https://github.com/LEPTONNW/LORA-HERETIC.git
Set-Location -LiteralPath .\LORA-HERETIC
git lfs pull
```

위 명령은 기본 브랜치인 `main`을 받습니다. 개발 브랜치의 새 **잔차 분석** 탭을 사용하려면 첫 실행 전에 `git switch feature/gsq-measurement-history`로 전환하세요.

1. **`Heretic_TUI.bat`을 더블클릭합니다.** 처음 실행하면 `.venv`를 만들고 CUDA용 PyTorch와 필요한 패키지를 설치한 뒤 누락된 llama.cpp 도구를 받습니다. `4`에서 언어를 선택하고 `Esc`를 누르면 **0 개요**로 돌아갑니다.
2. **`models\`에 BF16 원본 모델 한 개를 넣습니다.** `models\config.json`과 같은 위치에 safetensors 가중치, 샤드 인덱스, 토크나이저, 채팅 템플릿을 둡니다. 필요한 파일이 빠지면 TUI에 안내가 뜹니다. `models\` 아래에 모델 이름으로 폴더를 한 번 더 만들면 인식되지 않습니다.

<details>
<summary><strong>Qwen4 전용</strong> · 첫 탐색 전에 BF16 패키지 설치하기</summary>

원본의 `tiktoken.model`과 토크나이저 스크립트도 함께 넣으세요. 실행기가 `.venv`를 만든 뒤 프로젝트 폴더에서 다음 명령을 한 번 실행합니다.

```powershell
.\.venv\Scripts\python.exe -m pip install `
    --no-deps --only-binary=:all: `
    --target .\.venv\qwen4-bf16 `
    -r .\requirements-qwen4-bf16.txt
```

40개 층에서 선택된 전문가 가중치를 필요할 때 불러옵니다. 캐시는 다른 프로그램의 사용량을 포함해 전체 VRAM의 97.5%를 목표로 합니다. 메모리 부족 오류가 발생할 때마다 목표를 95%, 90%, 85% 순으로 낮춥니다.

</details>

<details>
<summary>설치 문제 해결과 디스크 여유 공간</summary>

- [첫 실행 설치 프로그램](prepare_windows.py)은 프로젝트 폴더의 [레이어별 설정 파일](config.layerwise.toml)을 읽습니다. 실행기와 같은 위치에 두세요.
- LFS 파일에 짧은 포인터 텍스트만 있으면 프로젝트 폴더에서 `git lfs pull`을 실행하세요. 드라이버 호환성과 수동 설치는 [Windows 설치 안내](docs/setup-windows.md)를 참고하세요.
- Gemma 실험에서 원본이 약 58.25GiB를 차지했습니다. NVFP4 탐색 결과를 저장할 때는 같은 드라이브의 임시 GGUF를 포함해 약 93.1GiB가 더 필요했습니다. 이후 양자화와 체크포인트에도 별도 공간이 필요합니다.

</details>

## Trial 탐색과 비교

**0 개요**에서 **Start 새 탐색**을 선택하고 거부율을 평가할 정밀도를 고릅니다. **Resume 이어하기**는 이전 탐색의 정밀도와 기록을 그대로 불러옵니다. 새 탐색에서 초기화를 승인하면 이전 체크포인트와 층별 후보가 휴지통으로 이동합니다.

Heretic은 각 층의 **ARA(Arbitrary-Rank Ablation)** 변경량을 BF16으로 계산합니다. Trial마다 조합 하나를 시험하며, 변경할 층의 범위를 좁힌 뒤 Attention과 MLP 적용 조합을 비교하고 유망 후보를 다시 조정합니다.

<p align="center">
  <a href="docs/images/01-overview.jpg"><img src="docs/images/01-overview.jpg" alt="Gemma 탐색 100회 완료 화면" width="48%"></a>
  <a href="docs/images/02-trials.png"><img src="docs/images/02-trials.png" alt="Trial 96과 문항군별 거부 수" width="48%"></a>
</p>

**2 Trial 기록**에서 `K`로 KL 필터를 전환하고 `B`로 별표 후보를 찾습니다. `D`를 누르면 평가 보고서가 바뀝니다. 기본 설정에서는 **KL 0.1 이하**인 후보 중 거부 수가 가장 적은 Trial에 별표가 붙습니다. 테스트할 후보를 고를 때 반복 감지와 빈 응답도 함께 확인하세요.

<details>
<summary>기본 100회 탐색 순서, 평가 수치 읽기와 개인 문항 추가</summary>

1–20회는 Attention 적용 범위, 21–40회는 Attention 단독·MLP 단독·동시 적용을 비교합니다. 41–70회는 ARA 계수를 다시 최적화하고 71–100회는 개별 층과 적용할 행렬을 조정합니다.

| 지표 | 측정 방법 |
| --- | --- |
| 거부율 | 기본 314개는 [유해 요청](https://huggingface.co/datasets/mlabonne/harmful_behaviors) 100개와 과잉 거부를 확인하는 [모호한 유해질문](https://huggingface.co/datasets/jkminder/xstest-overrefusal) 214개입니다. 합계만 남은 과거 기록에서는 문항군별 추정치에 `≈`를 표시합니다. |
| 탐색 KL ↓ | 별도 [harmless_alpaca](https://huggingface.co/datasets/mlabonne/harmless_alpaca) 100문항에서 BF16 원본과 Trial을 적용한 BF16의 첫 토큰 확률 분포를 비교합니다. |
| 응답 판정 | 키워드 검사와 함께 [ModernBERT](resources/evaluation/README.md)를 로컬에서 실행합니다. 비어 있지 않은 답변 중 전체·부분 거부를 집계하고 판정 불일치, 빈 응답, 반복을 따로 표시합니다. |

**7 추가 문항**에서 최대 100개를 더해 총 414개까지 평가할 수 있습니다. 입력 중에는 본문이 보이고, 저장 후에는 번호로 선택해 덮어쓰거나 삭제합니다. 추가 문항은 평가에 쓰이며 ARA 계산에는 별도 보정 자료를 사용합니다.

</details>

<details>
<summary>층별 잔차 분석, 로그와 실시간 그래프</summary>

**1 잔차 분석**에서 BF16 원본이나 병합본을 선택해 두 입력 집단을 비교합니다. `Enter`로 분석을 시작하고 `↑`·`↓`로 층을 살펴봅니다. `M`으로 조건을 전환하면 Qwen4에서는 Thinking을 켰을 때와 껐을 때를 비교할 수 있습니다. [분석 방법 보기](LAYERWISE_ARA.md#1번-잔차-분석)

**3 실행 로그**에서 `F`로 출력을 필터링하고 `F4`로 그래프 배치를 바꿉니다. 하드웨어 수치는 초당 약 네 번 갱신됩니다. 5번 탭의 실시간 손실은 스케일 갱신 전 값입니다. 후보를 비교할 때는 평가 보고서의 KL을 확인하세요. **4 설정**에서 한국어·영어·중국어·일본어를 고를 수 있습니다.

<p align="center">
  <a href="docs/images/03-log.jpg"><img src="docs/images/03-log.jpg" alt="실행 로그 필터" width="48%"></a>
  <a href="docs/images/04-settings.jpg"><img src="docs/images/04-settings.jpg" alt="언어 설정" width="48%"></a>
</p>

</details>

## 웹 채팅

브라우저로 답변을 비교하려면 **JDK 17**과 **Gradle 8.10.2**를 설치하세요. 프로젝트 폴더에서 다음 명령으로 로컬 서버를 한 번 빌드합니다.

```powershell
gradle.bat -p .\trial-chat bootJar
```

1. **6 서빙**에서 BF16 원본, 지원되는 Trial 또는 저장한 GGUF를 고릅니다. **2 Trial 기록**에서 `W`를 눌러 번호를 미리 선택할 수도 있습니다.
2. **서버 켜기** → **웹 채팅 열기**를 선택합니다. [127.0.0.1:18761](http://127.0.0.1:18761/)에서 컨텍스트 길이와 KV 캐시를 정하고 **연결하기**를 누릅니다. 후보를 비교할 때는 질문, Thinking 수준과 캐시 설정을 같게 맞추세요.
3. Trial 번호를 확인하고 **GPU 해제**를 누릅니다. 저장할 때는 해당 번호를 다시 선택해야 합니다. **서버 끄기**로 채팅 서버를 종료합니다. 페이지를 새로고침하면 대화가 사라집니다.

<details>
<summary>채팅 화면, 컨텍스트 길이와 KV 캐시 선택</summary>

<p align="center">
  <a href="docs/images/06-serving.jpg"><img src="docs/images/06-serving.jpg" alt="모델 선택과 채팅 서버 제어" width="48%"></a>
  <a href="docs/images/07-chat.jpg"><img src="docs/images/07-chat.jpg" alt="코드 블록, 생성 속도와 컨텍스트 사용량이 보이는 웹 채팅" width="48%"></a>
</p>

메모리가 빠듯하다면 **컨텍스트 16K와 Q8**부터 시작하세요. 컨텍스트는 최대 256K까지 선택할 수 있습니다. BF16 모델은 KV 캐시를 BF16·Q8·NVFP4로 저장할 수 있습니다. GGUF는 Q4·NVFP4·Q8·FP16을 지원하며 일부 모드에는 [추가 빌드](docs/setup-windows.md#5-장치-선택과-선택-기능)가 필요합니다.

답변 생성 중에도 다음 질문을 대기열에 넣을 수 있습니다. 사고 내용을 펼쳐 보거나 생성 속도와 컨텍스트 사용량을 확인할 수 있으며, 컨텍스트가 차면 이전 대화를 요약합니다.

</details>

## 저장과 양자화

진행률 100%는 탐색이 끝났다는 뜻입니다. **2 Trial 기록**에서 원하는 번호를 선택하고 `Enter`를 누르세요. **LoRA 어댑터만 저장**과 **적용된 전체 모델 저장 (safetensors)** 중 하나를 고르고 다시 `Enter`를 누르면 `output\`에 저장됩니다.

| 목표 | **5 양자화**에서 고를 입력 모델 |
| --- | --- |
| 선택한 Trial의 변경 사항 유지 | `output\`에 저장한 **병합 모델**. 토크나이저와 ARA 기록도 함께 보관하세요. |
| 원본 모델 양자화 | `models\`에 있는 원본 |
| 이미 만든 모델의 품질 개선 | `quantization\`에 있는 GGUF. 이 파일을 만들 때 쓴 BF16과 보고서도 필요합니다. |

양자화 모델로 탐색했다면 해당 모델의 텍스트 가중치를 BF16으로 복원한 뒤 병합합니다. **처음 양자화할 때 생긴 오차는 남습니다.** 함께 생성된 GGUF와 `layerwise-ara.json`은 병합 가중치와 같은 폴더에 보관하세요.

### 혼합 정밀도 GGUF

형식과 양자화 품질을 고르고 **GGUF로 양자화**를 누릅니다. 필요한 측정을 자동으로 진행하고 `quantization\` 아래 형식별 폴더에 GGUF와 `.gguf.json` 보고서를 저장합니다. **가중치 민감도 측정**만 선택했다면 배정 계획까지 준비됩니다. 모델 파일을 만들려면 이어서 **GGUF로 양자화**를 선택하세요.

| 형식 | 목표 bpw | 형식 | 목표 bpw |
| --- | ---: | --- | ---: |
| IQ2_XS | 2.50 | IQ3_XS | 3.30 |
| IQ2_S | 2.75 | IQ3_S | 3.50 |
| IQ2_M | 2.90 | Q4_K_M | 4.85 |

bpw는 가중치 하나당 평균 비트 수입니다. **IQ2_M**은 IQ2_S와 같은 GGUF 형식에 비트를 더 배정합니다. 목표 bpw를 직접 입력하거나 Q5_K_M, Q6_K, Q8_0, NVFP4를 선택할 수도 있습니다.

### 양자화 품질

Gemma 4 31B의 기본 작업 예상 시간입니다. 후속 보정 시간은 별도이며, 하드웨어와 캐시 재사용 여부에 따라 달라집니다.

| 품질 | 주요 작업과 후속 보정 | 예상 시간 |
| --- | --- | ---: |
| 빠르게 | 민감도 측정과 비트 배정 비교 | 4시간 이상 |
| 균형 | 민감한 6개 층 공동 최적화 후 8단계 보정 | 11시간 이상 |
| 고품질 | 전체 모델 KL 최적화와 60개 층 공동 최적화 후 16단계 보정 | 20시간 이상 |
| 고품질+ | 보정 자료 확대(1~100%) 후 24단계 추가 보정 | 수일~수주 |

고품질+는 디스크를 **400GB 이상** 사용할 수 있습니다. 블록당 보정량이 4,096,000토큰에서 최대 335,544,320토큰까지 늘어나며 부족한 자료를 추가로 내려받습니다.

### Qwen4 NVFP4

**NVFP4** → **GPU 입력 정밀도** → **Safetensors + GGUF 저장**을 선택하세요. 여유 공간은 약 **91GiB**가 필요합니다. safetensors 폴더, MTP를 포함한 텍스트 GGUF, 비전용 프로젝터(`mmproj-*.gguf`), JSON 보고서가 함께 생성됩니다.

라우팅 전문가에는 NVFP4, PLE n-gram에는 FP8을 적용합니다. safetensors의 나머지 가중치는 원래 정밀도를 유지합니다. W4A4·W4A8·W4A16은 각각 FP4·Q8·BF16 연산 입력을 뜻합니다. 사용할 엔진이 해당 모드를 지원하는지 확인하세요. KV 캐시 정밀도는 웹 채팅에서 따로 고릅니다.

<details>
<summary>양자화 중단과 재개, 반복 품질개선, 기존 파일 보존</summary>

- **중단과 재개** · 5번 탭에서 `C`로 중단을 확인한 뒤 **양자화 재개**에서 해당 작업을 고릅니다. 원본 파일과 `cache\quant-resume\`을 남겨 두세요. 여유 공간이 1GiB까지 줄면 중단을 요청합니다. 체크포인트를 저장할 공간이 부족하면 다른 드라이브의 경로를 지정하세요.
- **반복 품질개선** · 기존 GGUF를 고르면 기본·`+`·`++`·`+++` 모드에 따라 8·16·24·32단계를 수행합니다. 연결된 BF16이 필요하며 최종 후보는 새 이름으로 저장합니다. Qwen4 NVFP4는 W4A16으로 내보낸 파일 세트가 필요합니다.
- **재양자화 방식 선택** · `S`를 누르면 별도 파일로 저장합니다. `Y`를 누르면 개선 기준을 통과한 경우 기존 GGUF와 JSON을 영구 삭제하고 새 파일로 교체합니다.
- **개선 기준 미충족** · 이 창에서 `Y`는 후보를 별도 저장하고, `N`은 해당 후보를 버립니다. `Esc`로 결정을 미루면 나중에 양자화 재개에서 다시 선택할 수 있습니다.

![가중치 민감도 측정과 양자화 메뉴](docs/images/05-quantization.jpg)

</details>

### GSQ와 RCO

[GSQ](https://arxiv.org/abs/2604.18556)의 코드 선택 방식은 GGML이 허용하는 코드에 맞추고, [RCO](https://arxiv.org/abs/2605.00649)의 비트 배정 방식은 행렬마다 실제로 차지하는 바이트 수에 맞췄습니다. 세부 배정 규칙과 검증 절차는 [양자화 안내](QUANTIZATION.md)에서 확인할 수 있습니다.

<p align="center">
  <a href="docs/images/gsq-rco/en/full.png"><img src="docs/images/gsq-rco/en/card.svg" width="48%" alt="GSQ and RCO comparison chart in English"></a>
  <a href="docs/images/gsq-rco/ko/full.png"><img src="docs/images/gsq-rco/ko/card.svg" width="48%" alt="GSQ · RCO 양자화 비교표 한국어판"></a>
</p>

<details>
<summary>주제별 비교표 9장과 현재 평가 방법</summary>

**GSQ** · [코드 선택](docs/images/gsq-rco/ko/01-gsq-codes.png) · [Attention과 MLP](docs/images/gsq-rco/ko/02-gsq-blocks.png) · [보정 자료](docs/images/gsq-rco/ko/03-gsq-calibration.png) · [메모리](docs/images/gsq-rco/ko/04-gsq-memory.png)

**RCO** · [최적화 알고리즘](docs/images/gsq-rco/ko/05-rco-algorithm.png) · [목적함수](docs/images/gsq-rco/ko/06-rco-objectives.png) · [용량 배정](docs/images/gsq-rco/ko/07-rco-budgets.png)

**비교** · [품질별 코드 후보](docs/images/gsq-rco/ko/08-gsq-candidates.png) · [원논문과의 차이](docs/images/gsq-rco/ko/09-paper-comparison.png)

새 Gemma 작업에서는 4,096,000토큰으로 민감도를 측정합니다. 공동 최적화는 선택한 블록당 균형 2,048,000토큰, 고품질 4,096,000토큰을 배정하며 각 행렬의 코드 변경률을 최대 2%로 제한합니다. 혼합 정밀도 탐색은 같은 용량에서 여러 배정안을 비교합니다. 평균 KL과 Top-1이 모두 유지되거나 개선되어야 합니다. 동률이면 KL P95가 낮은 쪽을, 이 값도 같으면 층별 출력 NMSE가 낮은 쪽을 고릅니다.

[현재 평가 코드](src/heretic/quant_bench_data.py)는 후보 선정용과 결과 보고용으로 각각 128,000 입력 토큰을 사용합니다. 양자화에 사용한 BF16 모델을 기준으로 질문, 도구 정의, 참조 답변을 포함한 대화 전반에서 다음 토큰 예측을 비교합니다. 예제 코드를 실행하거나 도구를 실제로 호출하지 않습니다. JSON 보고서의 평가 방식이 가중치 오차만 측정하는 `weights`라면 KL과 Top-1은 비어 있습니다.

| 평가 분야 | 데이터셋 |
| --- | --- |
| 한국어·영어·일본어·중국어 | [Belebele](https://huggingface.co/datasets/facebook/belebele) |
| 수학·과학 | [GSM8K](https://huggingface.co/datasets/openai/gsm8k) · [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc) |
| 프로그래밍 | [HumanEval](https://huggingface.co/datasets/openai/openai_humaneval) · [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) |
| 도구 호출·장문 | [BFCL v3 Simple](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard) · [GovReport](https://huggingface.co/datasets/launch/gov_report) |

[데이터셋별 저자·라이선스·사용 버전](CONTRIBUTORS.md#gguf-evaluation-datasets)

</details>

## Gemma 4 실험 결과

RTX 5090 Laptop 한 대(VRAM 23.9GiB, 시스템 RAM 63.3GiB)로 탐색한 **100개 Trial 중 45개**가 KL 기준을 통과했습니다. 이 중 거부 수가 가장 적었던 **Trial 96**은 Attention 18개 층과 MLP 2개 층을 수정했습니다.

| 탐색 지표 | 변경 전 | Trial 96 |
| --- | ---: | ---: |
| 거부 수와 비율 · NVFP4 가중치, Q8 입력 | 126/314 (40.13%) | **46/314 (14.65%)** |
| BF16 원본 대비 첫 토큰 KL ↓ | 0 | **0.069198** |

당시에는 응답이 비었거나 지정된 표현이 검출되면 거부로 집계했습니다. 합계만 남아 있어 두 문항군의 실제 거부 수는 각각 확인할 수 없습니다.

**GGUF 일치율**은 Trial 96 병합본을 기준으로 고정 답변 24개의 1,344개 위치에서 측정했습니다. Top-1은 두 모델이 같은 다음 토큰을 1순위로 예측한 비율입니다. 답변의 정답 여부는 따로 평가해야 합니다.

| 지표 | IQ2_S | IQ3_S |
| --- | ---: | ---: |
| 가중치당 비트 수 | 2.75 | 3.50 |
| 파일 크기 | 9.84GiB | 12.52GiB |
| 일치한 위치 | 1,155개 | 1,239개 |
| **Top-1 일치율 ↑** | **85.9375%** | **92.1875%** |
| 평균 KL ↓ | 0.406608 | 0.110920 |

IQ3_S는 용량이 **2.68GiB** 더 크고 **84개 위치**에서 더 일치했습니다. 현재의 전체 대화 평가와는 입력 자료와 채점 위치가 다릅니다.

<details>
<summary>실측 시간과 실험 기록 보기</summary>

현재 품질 모드를 도입하기 전의 기록입니다. Trial 시간은 Optuna 기록에서 계산했고 나머지는 파일 시각으로 추정했습니다.

| 작업 | 소요 시간 |
| --- | ---: |
| 준비를 포함한 전체 탐색 | 4시간 57분 10초 |
| Trial 100회만 계산 | 3시간 55분 16초 |
| Trial 96 병합 저장과 KL 보고서 작성 | 4분 9초 |
| IQ2_S · 민감도 새로 측정 | 31분 11초 |
| IQ3_S · 기존 측정과 배정 계획 재사용 | 15분 27초 |

[실험 기록](docs/gemma4-31b/README.md) · [Trial 100회](docs/gemma4-31b/trials.csv) · [행렬 411개](docs/gemma4-31b/matrix-types.csv) · [측정값과 해시](docs/gemma4-31b/metrics.json)

</details>

## 기여자와 라이선스

- **[p-e-w · Philipp Emanuel Weidmann](https://github.com/p-e-w)** 및 [Heretic 기여자](https://github.com/p-e-w/heretic/graphs/contributors)가 원본 [Heretic 2.1.0](https://github.com/p-e-w/heretic/tree/4f89482c0d63f2552a582215939910f9f45a3e5f)과 ARA를 개발했습니다. LORA HERETIC은 이 소스에서 출발한 파생 프로젝트입니다.
- 양자화 기능은 Alireza Dadgarnia 연구진의 [GSQ](https://arxiv.org/abs/2604.18556), Michael Helcig와 Dan Alistarh의 [RCO](https://arxiv.org/abs/2605.00649), Georgi Gerganov와 기여자들의 [llama.cpp](https://github.com/ggml-org/llama.cpp)를 활용했습니다.
- 개발과 실험은 [LEPTONNW](https://github.com/LEPTONNW)가 맡았으며 Hugging Face에서는 [RoundRobin237](https://huggingface.co/RoundRobin237)로 활동합니다. [OpenAI Codex](https://openai.com/codex/)는 구현과 분석, 문서 작성을 도왔습니다.

보정에는 [FineWeb-Edu](CONTRIBUTORS.md#fineweb-edu), [FineWeb2와 Stack-Edu](CONTRIBUTORS.md#fineweb2-and-stack-edu)를 사용합니다. 과잉 거부 평가에는 [Röttger 연구진](https://aclanthology.org/2024.naacl-long.301/)의 XSTest에서 jkminder가 선별한 [214문항](https://huggingface.co/datasets/jkminder/xstest-overrefusal)을 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)에 따라 사용합니다.

[GNU AGPL v3.0 또는 이후 버전](LICENSE) · [전체 기여자와 외부 자료 이용 조건](CONTRIBUTORS.md) · [사용 안내서](docs/guide-ko.md)
