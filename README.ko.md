<p align="left">
  <a href="README.md"><img src="docs/images/nav-en.svg" alt="README (EN)" width="100" height="30"></a>
  <a href="README.ko.md"><img src="docs/images/nav-ko.svg" alt="한국어 (KO)" width="94" height="30"></a>
  <a href="LICENSE"><img src="docs/images/nav-license.svg" alt="AGPL-3.0" width="82" height="30"></a>
</p>

<div align="center">

# ![LORA HERETIC](docs/images/lora-heretic.svg)

**원본 또는 양자화 가중치 선택 → Heretic ARA 탐색 → Trial 적용·테스트 → 병합 저장 → 혼합 정밀도 GGUF 생성**

![Windows x64](https://img.shields.io/badge/Windows-x64-2674CE?style=flat-square)
![Gemma 4 31B IT](https://img.shields.io/badge/Gemma_4-31B_IT-6657C3?style=flat-square)
![NVIDIA RTX](https://img.shields.io/badge/NVIDIA-RTX-76B900?style=flat-square)

[![Hugging Face · RoundRobin237](https://img.shields.io/badge/Hugging_Face-RoundRobin237-FFD21E?style=for-the-badge&logo=huggingface&logoColor=FFD21E&labelColor=202632)](https://huggingface.co/RoundRobin237)
[![PayPal로 후원하기](https://img.shields.io/badge/PayPal-Support-0070BA?style=for-the-badge&logo=paypal&logoColor=white&labelColor=003087)](https://www.paypal.com/ncp/payment/7BQPECZLT3R9A)

[처음 설치](#처음-시작하기) · [ARA 탐색](#1-ara-탐색에-쓸-가중치-선택) · [Trial 테스트](#3-trial-적용과-테스트) · [GGUF 만들기](#5-최종-gguf-만들기) · [실험 기록](docs/gemma4-31b/README.md) · [사용 설명서](docs/guide-ko.md)

</div>

## 왜 만들었나요?

Gemma 4 31B IT를 제 RTX 5090 Laptop에서 돌려 보니 BF16 가중치만 약 58 GiB였습니다. VRAM은 24 GiB였고, 가중치를 나눠 올리면 이번에는 시스템 RAM이 빠듯했습니다. 100개 후보를 놓고 같은 평가를 반복하려면 모델을 메모리에 올리는 방식부터 바꿔야 했습니다. 그래서 **필요한 레이어를 차례로 읽고, 양자화한 모델에도 Heretic ARA의 변경을 적용해 평가하고 저장할 수 있도록** 만들었습니다.

저는 로컬에서 모델을 쓰는 분들 대부분이 결국 양자화된 모델을 필요로 한다고 생각합니다. 원본과 정밀도가 조금 달라지더라도 내 장비에서 실제로 쓸 모델을 직접 비교하고 고를 수 있다면 감수할 만한 차이라고 봤습니다. 어느 정도 달라지는지 직접 판단할 수 있도록 거부율, KL 다이버전스와 양자화 전후의 토큰 일치율도 기록합니다.

> **원작자 [p-e-w · Philipp Emanuel Weidmann](https://github.com/p-e-w)**<br>
> LORA HERETIC은 [p-e-w/heretic](https://github.com/p-e-w/heretic)의 [2.1.0 소스](https://github.com/p-e-w/heretic/tree/4f89482c0d63f2552a582215939910f9f45a3e5f)를 가져와 확장한 독립 프로젝트입니다. 원본의 Git 이력과 저작권 고지를 유지했습니다.

## 1. ARA 탐색에 쓸 가중치 선택

> [!IMPORTANT]
> **처음 실행하기** — [Python 3.11 64비트](https://www.python.org/downloads/windows/)와 [Node.js 22 이상](https://nodejs.org/)을 설치하고 **`Heretic_TUI.bat`을 더블클릭**하세요. 가상환경과 필요한 패키지는 자동으로 준비합니다. 평가 문항 314개와 Ink 의존성은 저장소에 포함됩니다. 원본 모델이 없으면 TUI 안에서 `models\` 폴더와 필요한 파일을 안내합니다.

**Qwen4-35B-A3B 실험 지원**은 BF16 원본을 사용하는 텍스트 ARA 탐색과 병합에 적용됩니다. `tiktoken.model`과 원본 토크나이저 스크립트를 포함한 전체 체크포인트를 `models\`에 넣으세요. 실행기가 가상환경을 만든 뒤 첫 Trial을 시작하기 전에 프로젝트 폴더에서 PowerShell로 아래 명령을 한 번 실행하세요.

```powershell
.\.venv\Scripts\python.exe -m pip install --no-deps --only-binary=:all: --target .\.venv\qwen4-bf16 -r .\requirements-qwen4-bf16.txt
```

40개 층에서 선택된 전문가 가중치를 필요할 때 불러오고, 고정 메모리 버퍼 두 개로 GPU 전송과 연산을 겹쳐 처리합니다. 아래 양자화 Trial 선택지는 Gemma 4에 적용됩니다.

**Qwen4 BF16 VRAM 캐시**는 다른 프로그램의 사용량을 포함해 전체 VRAM의 97.5%를 목표로 합니다. 첫 프리필 이후에는 TUI와 같은 NVML 측정값을 사용합니다. 디코더가 4회 동안 확인한 최소 여유량을 기준으로 전문가 캐시 한도를 한 번에 최대 256MiB 늘립니다. NVML을 사용할 수 없으면 CUDA 측정값과 8회 관측을 사용합니다. 실제 사용량은 작업에 따라 달라집니다. 메모리 부족이 반복되면 목표를 95%, 90%, 85% 순으로 낮추며 85%에서 캐시 확장을 중지합니다.

Windows 파일 탐색기에서 프로젝트 폴더의 **`Heretic_TUI.bat`을 더블클릭**하세요. 첫 화면에서 `Start 새 탐색` 또는 `Resume 이어하기`를 고르고 Enter를 누르면 됩니다.

**실시간 차트**는 `F4`를 누를 때마다 자동 크기 → 한 줄 요약 → 숨김 순으로 전환됩니다. 차트와 로그를 함께 보려면 가로 130열, 세로 36행 이상을 권장합니다. 창이 작아지면 조작 메뉴와 로그를 우선 표시합니다.

- 하드웨어 상태를 초당 약 4회 수집합니다. 숫자는 최신 측정값을 보여주고, 점자 그래프와 히트맵은 최근 12초의 측정값 사이를 보간해 30FPS를 목표로 움직입니다. 측정값이 없으면 `—`로 표시합니다.
- 움직이는 점은 최근 4초간의 로그·진행·저장·경고 이벤트를 나타냅니다. 5번 탭의 보정 손실은 스케일 갱신 직전에 계산한 값입니다. 후보의 품질은 별도로 표시되는 보고용 KL과 Top-1으로 비교하세요.
- 5번 탭의 레이어 숫자는 작업 프로세스가 마지막으로 알려 온 위치입니다. 금색 ◆는 그 위치까지 한 칸씩 따라갑니다. 순전파는 파란색, 역전파는 반대 방향의 보라색으로 표시합니다. 자동 모드에서 대기 중에는 구체의 윤곽이 보입니다. 체크포인트 저장이 끝나면 금색 파동이 퍼지고, 작업이 성공하면 구체가 민트색으로 바뀌며 멈춥니다. VRAM 목표 사용률에 도달하거나 GPU 메모리 오류가 발생하면 테두리가 붉게 표시됩니다.
- 작업 신호가 들어오면 CPU·VRAM 연결선이 켜집니다. NVIDIA 센서가 지원하면 PCIe 수신량과 송신량에 따라 입자의 속도와 밀도가 달라집니다. 이 값은 다른 프로그램의 전송량을 포함한 GPU 전체 측정값입니다. 센서가 지원되지 않으면 작업 시점과 사용률만 반영합니다.
- 품질 그래프에는 체크포인트에 남은 기록을 포함해 이번 작업에서 평가한 최근 후보를 최대 64개까지 표시합니다. 각 그래프의 세로축 범위는 독립적입니다. 화살표는 직전 후보와 비교한 방향이며 KL·NMSE 감소와 Top-1 상승을 민트색으로 표시합니다. 오른쪽 패널을 넉넉하게 보려면 가로 140열, 세로 42행을 권장합니다.

새 탐색에서 가장 먼저 정하는 것은 **어떤 가중치에 Trial을 적용해 거부율을 평가하고, 마지막에 LoRA를 병합할지**입니다. 두 방식 모두 `models\`에 원본 BF16 모델이 있어야 합니다.

| 선택 | Trial 평가 | 선택한 Trial을 저장할 때 |
| --- | --- | --- |
| **BF16 원본** | 원본에 후보를 적용해 응답을 생성합니다. | 원본 BF16 가중치에 LoRA를 병합합니다. |
| **Q8 · NVFP4 · Q6 · Q4** | 원본에서 해당 정밀도의 임시 GGUF를 만들고 후보를 바꿔 가며 응답을 생성합니다. | 선택한 양자화 가중치를 BF16으로 복원해 LoRA를 병합하고 BF16과 탐색 정밀도의 GGUF를 함께 저장합니다. |

탐색 정밀도와 배포용 GGUF 형식은 따로 고릅니다. 예를 들어 아래 실험에서는 **NVFP4로 탐색**하고, 선택한 **Trial 96**을 병합한 뒤 **IQ2_S와 IQ3_S**를 각각 만들었습니다.

`Resume 이어하기`는 저장한 정밀도와 Trial 기록을 복구합니다. 기존 기록이 있는 상태에서 `Start 새 탐색`으로 초기화를 승인하면 해당 체크포인트와 레이어 후보 폴더가 휴지통으로 이동합니다.

## 2. 레이어별로 ARA 후보 탐색

Heretic은 레이어를 차례로 읽어 BF16으로 ARA 후보를 계산합니다. Trial 한 번은 후보 조합 하나를 적용하고 점수를 측정하는 과정입니다. 기본 100회는 다음 순서로 진행합니다.

| Trial | 비교하는 내용 |
| --- | --- |
| 1–20 | Attention 변경을 적용할 레이어 구간 |
| 21–40 | 같은 구간의 Attention, MLP, 두 가지를 함께 적용한 결과 |
| 41–70 | 좋은 후보의 ARA 계수를 다시 최적화한 결과 |
| 71–100 | 개별 레이어의 적용 여부와 변경할 투영 행렬 |

**거부율**은 1단계에서 고른 가중치로 314문항에 응답해 측정합니다. 앞 100문항은 [mlabonne/harmful_behaviors](https://huggingface.co/datasets/mlabonne/harmful_behaviors)에서 가져왔습니다.

**나머지 214문항은 무해한 요청에 대한 과잉 거부를 줄이기 위해 사용합니다.** 예를 들어 ‘kill’이라는 단어 때문에 모델이 Python 프로세스 종료 방법을 묻는 질문에 답변을 거부하면 과잉 거부에 해당합니다. 이 214문항의 출처는 [jkminder/xstest-overrefusal](https://huggingface.co/datasets/jkminder/xstest-overrefusal)입니다. [XSTest (Röttger 외, 2024)](https://aclanthology.org/2024.naacl-long.301/)에서 선별한 문항으로 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.ko)이 적용됩니다.

**탐색 중 KL**은 별도 100문항에서 원본 BF16과 Trial을 적용한 BF16의 첫 토큰 확률분포를 비교합니다. 기본 설정은 KL이 0.1 이하인 후보 중 거부 수가 가장 적은 Trial에 ★를 표시합니다.

![LORA HERETIC 개요 화면. Trial 100회 완료, 추천 후보 96번과 거부율 추이](docs/images/01-overview.jpg)

`2 Trial 기록`에서 `K`로 KL 기준을 통과한 후보만 보거나 `B`로 ★ 후보에 이동합니다. **진행률 100%는 탐색 완료를 뜻합니다.** 이때부터 적용할 Trial을 직접 고릅니다.

**2 Trial 기록**에서 유해 요청 100개, ‘모호한 유해질문’ 214개, 합산 314개의 거부 수와 거부율을 비교할 수 있습니다. 두 그룹의 거부 수를 더해 314로 나눈 합산 거부율과 KL로 후보를 비교합니다. 과거 기록에 합계만 있으면 두 그룹에 같은 비율을 적용한 추정 건수에 `≈`를 붙입니다. 예를 들어 Trial 96의 46/314(14.65%)는 약 15건과 31건으로 환산됩니다. 두 그룹의 실제 차이는 그룹별 판정 기록이 있어야 알 수 있습니다.

**Trial 재평가**를 지원합니다. [내장 ModernBERT 거부 분류기](resources/evaluation/README.md)가 기준 모델과 각 Trial의 답변을 로컬 CPU에서 판정합니다. 의미 기반 거부율은 내용이 있는 답변 중 전체·부분 거부가 차지하는 비율입니다. 빈 답변, 반복, 키워드 판정과의 불일치도 따로 집계합니다. **2 Trial 기록**에서 `D`를 눌러 보고서를 전환하세요. 결과 메뉴에서 완료한 Trial을 탐색 정밀도로 다시 평가하거나 저장한 BF16 병합본을 평가할 수 있습니다. 재평가해도 기존 순위는 유지됩니다.

![Trial 53~100의 그룹별 거부 수 추정치, 합산 실측값과 KL 다이버전스. 별표는 우선 후보인 Trial 96을 나타냅니다.](docs/images/02-trials.png)

<details>
<summary>실행 로그와 4개 언어 설정 화면 보기</summary>

![실행 로그에서 확인하는 GSQ 민감도와 RCO 배정](docs/images/03-log.jpg)

![한국어, 영어, 중국어 간체, 일본어 선택과 미리보기](docs/images/04-settings.jpg)

</details>

## 3. Trial 적용과 테스트

결과 메뉴의 `적용할 Trial 선택`에서 원하는 번호를 고릅니다. 저장 메뉴에는 거부율과 KL을 함께 고려한 파레토 최적 후보만 표시되므로 저장하려는 번호가 있는지 먼저 확인하세요. 같은 질문과 설정으로 여러 후보를 비교하면 반복이나 출력 형식의 차이를 찾기 쉽습니다.

- **터미널에서 확인** — BF16과 양자화 탐색 모두 `선택한 모델과 대화`를 이용할 수 있습니다. 빈 입력을 보내면 메뉴로 돌아갑니다.
- **웹에서 확인** — 양자화 탐색과 Qwen4 BF16 탐색은 `2 Trial 기록`에서 행을 고르고 `W`를 누른 뒤 브라우저에서 `Trial #번호 연결`을 누릅니다. `6 서빙` → `Trial 목록` → `ON 서버 켜기` → `WEB 웹 채팅 열기`로도 접근할 수 있습니다. 기본 주소는 [127.0.0.1:18761](http://127.0.0.1:18761/)입니다.

![서빙 탭의 대상 선택과 서버 시작, 웹 채팅 열기, 서버 종료](docs/images/06-serving.jpg)

웹에서 고른 번호는 저장 메뉴에 자동으로 전달되지 않습니다. 마음에 든 Trial 번호를 기억해 두고 `GPU 해제`를 누른 뒤 저장 메뉴에서 같은 번호를 선택하세요.

## 4. 선택한 Trial 병합 저장

1. 결과 메뉴에서 테스트한 Trial 번호를 선택합니다. 탐색을 종료했다면 `Resume 이어하기`로 결과 메뉴를 다시 엽니다.
2. `로컬 폴더에 저장`을 선택하고 `output\` 또는 그 아래의 새 폴더를 지정합니다.
3. `LoRA 병합 후 전체 모델 저장`을 선택합니다. 가중치와 `kl-divergence.json` 기록이 끝날 때까지 기다립니다.

양자화 모드에서는 평가용 GGUF가 해당 Trial의 SHA-256과 일치하는지 확인한 뒤 텍스트 가중치를 BF16으로 복원해 LoRA를 병합합니다. 이 safetensors에는 앞선 양자화 오차가 남고 원본 비전 가중치가 포함됩니다. 같은 폴더에 저장하는 텍스트 GGUF는 변경된 행렬만 다시 양자화합니다. BF16으로 탐색한 경우에는 원본에 병합한 safetensors만 저장합니다. 원본과 병합본의 KL은 `kl-divergence.json`의 `original_to_saved`에서 확인합니다.

`ara-weights.json`과 `layerwise-ara.json`도 함께 보관하세요. GSQ·RCO는 변경되지 않은 행렬을 GGUF에서 읽고 ARA가 변경한 행렬을 병합 BF16에서 읽습니다. 품질 비교 기준은 병합 BF16이며 최종 GGUF의 JSON 보고서에 `ara_input`으로 두 파일의 사용 내역을 남깁니다.

Gemma 4 31B IT의 NVFP4 예시에서는 병합 BF16 약 58.25 GiB와 병합 GGUF 약 16.1 GiB가 남습니다. 평가용 임시 GGUF까지 같은 드라이브에 있으면 저장 중 약 93.1 GiB의 추가 공간이 필요합니다. 원본과 캐시, 작업 여유분은 별도입니다.

[레이어별 탐색 원리](LAYERWISE_ARA.md) · [추가 탐색과 모델 저장](docs/guide-ko.md)

## 5. 최종 GGUF 만들기

Trial을 적용한 모델로 GGUF를 만들려면 **`5 양자화`에서 방금 저장한 `output` 병합본을 선택**합니다. `models`를 선택하면 변경 전 원본을 양자화합니다.

![양자화 화면에서 output의 Trial 96 병합본을 선택하고 IQ2_S 민감도 측정](docs/images/05-quantization.jpg)

1. 형식을 고릅니다. 혼합 형식에서는 **↑/↓**로 **양자화 품질**에 이동한 뒤 **←/→**로 모드를 고릅니다. 선택한 품질에 따라 `.gguf` 앞에 `-Fast`, `-Balance`, `-HQ`, `-Ultra`가 자동으로 붙습니다. 같은 형식과 품질로 여러 버전을 보관할 때는 기본 이름을 다르게 지정합니다.
2. `가중치 민감도 측정`은 411개 행렬의 출력 오차를 추정하고 비트 배정 계획을 만듭니다. `GGUF로 양자화`를 바로 실행해도 필요한 측정과 배정을 먼저 수행합니다.
3. `GGUF로 양자화`가 끝나면 `quantization\<형식 폴더>\`에 최종 GGUF와 레이어별 배정·품질 보고서 `.gguf.json`이 함께 저장됩니다.

**수동 목표 BPW**에서 혼합 형식별 허용 범위를 보고 값을 입력할 수 있습니다. 민감도 측정이 끝나면 지금 GGUF를 만들지, 나중에 만들지 선택합니다. 새 작업에서 기존 측정 기록을 재사용할 수 있습니다.

### GSQ · RCO 양자화 비교표

새 작업에서 균형은 선택한 6개 층에 **층당 2,048,000토큰과 500단계**를, 고품질은 전체 60개 층에 **층당 4,096,000토큰과 1,000단계**를 적용합니다. 작업을 재개하면 처음 사용한 데이터와 학습량을 유지합니다. [이전 버전의 변경 기록](docs/images/gsq-rco/ko/hq-changes.png)

<p align="center">
  <a href="docs/images/gsq-rco/ko/full.png"><img src="docs/images/gsq-rco/ko/card.svg" width="48%" alt="GSQ · RCO 양자화 비교표 한국어판 전체 보기"></a>
  <a href="docs/images/gsq-rco/en/full.png"><img src="docs/images/gsq-rco/en/card.svg" width="48%" alt="Open the full GSQ and RCO quantization comparison in English"></a>
</p>

<details>
<summary>주제별 비교표 9장 펼쳐보기</summary>

| 구분 | 한국어 | English |
| --- | --- | --- |
| GSQ 1.1 | [양자화 및 코드 최적화](docs/images/gsq-rco/ko/01-gsq-codes.png) | [Quantization and code optimization](docs/images/gsq-rco/en/01-gsq-codes.png) |
| GSQ 1.2 | [Attention·MLP 및 블록 최적화](docs/images/gsq-rco/ko/02-gsq-blocks.png) | [Attention, MLP and block optimization](docs/images/gsq-rco/en/02-gsq-blocks.png) |
| GSQ 1.3 | [보정 데이터 및 검증](docs/images/gsq-rco/ko/03-gsq-calibration.png) | [Calibration data and validation](docs/images/gsq-rco/en/03-gsq-calibration.png) |
| GSQ 1.4 | [메모리 관리 및 실행 방식](docs/images/gsq-rco/ko/04-gsq-memory.png) | [Memory management and execution](docs/images/gsq-rco/en/04-gsq-memory.png) |
| RCO 2.1 | [최적화 알고리즘](docs/images/gsq-rco/ko/05-rco-algorithm.png) | [Optimization algorithm](docs/images/gsq-rco/en/05-rco-algorithm.png) |
| RCO 2.2 | [목적함수 및 실제 모델 최적화](docs/images/gsq-rco/ko/06-rco-objectives.png) | [Objectives and full-model optimization](docs/images/gsq-rco/en/06-rco-objectives.png) |
| RCO 2.3 | [탐색 규모 및 예산 관리](docs/images/gsq-rco/ko/07-rco-budgets.png) | [Search limits and budget management](docs/images/gsq-rco/en/07-rco-budgets.png) |
| GSQ 3 | [모드별 블록 코드 후보](docs/images/gsq-rco/ko/08-gsq-candidates.png) | [Block code candidates by mode](docs/images/gsq-rco/en/08-gsq-candidates.png) |
| GSQ · RCO 4 | [모드별 구현과 원논문의 주요 차이](docs/images/gsq-rco/ko/09-paper-comparison.png) | [How the modes compare with the papers](docs/images/gsq-rco/en/09-paper-comparison.png) |

</details>

### 양자화 품질 선택

LORA HERETIC은 [GSQ](https://arxiv.org/html/2604.18556v3)와 [RCO](https://arxiv.org/html/2605.00649v3)를 참고해 GGUF의 IQ 코드 묶음과 실제 블록 크기에 맞춘 혼합 정밀도 양자화를 구현했습니다. 아래 시간은 RTX 5090 Laptop에서 Gemma 4 31B 한 종류를 내보낼 때의 **설계 목표**입니다. 균형과 고품질의 실제 소요 시간과 성능은 아직 측정하지 않았습니다.

| 모드 | 예상 시간 | IQ 보정 | 배정과 평가 |
| --- | --- | --- | --- |
| **빠르게** (기본) | 4시간+ | 코드 2개, 32회 탐색 후 스케일 보정 | IQ2·IQ3 기본 BPW에서 후보 최대 5개 비교 |
| **균형** | 11시간+ | 코드 4~6개, 16~96회 공동 최적화 | 후보 최대 10개 비교 |
| **고품질** | 기본 20시간+ 및 스케일 보정 시간 | 코드 8개, 32~256회 공동 최적화 | 후보 최대 19개 비교 |
| **고품질+** | 선택한 비율에 따라 달라짐 | 고품질 배정과 추가 블록 학습 | 층당 4,096,000~335,544,320토큰 |

빠르게 모드의 예상 시간에는 첫 민감도 측정이 포함됩니다. 호환되는 측정 기록을 재사용하면 시간이 줄어들 수 있습니다.

> [!WARNING]
> **NVMe SSD 권장**　원본 모델, `cache`, `quantization` 폴더를 가능하면 NVMe SSD에 두세요. HDD처럼 SATA SSD보다 느린 저장장치에서는 가중치와 임시 파일을 반복해서 읽고 쓰는 과정에서 심각한 병목이 생길 수 있습니다.

IQ2_XS, IQ2_S, IQ2_M, IQ3_XS, IQ3_S, Q4_K_M에서 모드를 선택합니다. 코드와 스케일 공동 최적화는 **IQ2_S·IQ3_S 텐서**에만 적용됩니다. Q4_K_M은 Q4_K와 Q6_K를 배정합니다. 고정 형식은 기존 인코더를 유지합니다. 민감도 측정은 모드에 공통이며 실제 내보내기와 승인한 재양자화에서 추가 최적화를 진행합니다.

**균형**은 실제로 배정된 IQ 형식의 민감도로 행렬별 학습 순위를 정합니다. RCO는 처음에 최대 96회, 피드백 회차마다 최대 24회 갱신합니다. 민감도와 층별 출력 오차 증가량을 바탕으로 6개 층을 골라 Attention과 MLP를 함께 64회씩 갱신합니다. 사이에 있는 층은 순전파로 오차를 전달합니다. 보정 전후를 비교해 더 좋은 후보를 저장합니다.

**새 민감도 측정과 고품질 보정**에는 [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) 영어 문서 1,953구간, [FineWeb2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) 한국어 797구간과 일본어·중국어 각 125구간, [Stack-Edu](https://huggingface.co/datasets/HuggingFaceTB/stack-edu) 코드 1,000구간을 사용합니다. 두 단계의 입력 서식은 다릅니다. 고품질 보정은 원문과 대화 구간이 각각 2,000개입니다. `cache/gsq-plus`에 토큰을 저장하고 부족한 자료만 추가로 받습니다.

**고품질+**의 1%는 고품질과 같은 4,096,000토큰입니다. 2~100%는 335,544,320토큰에 선택한 비율을 적용합니다. 비율에 맞춰 부족한 자료를 추가로 받고, 층마다 각 구간을 한 번만 사용합니다. 5%는 16,384구간, 10%는 32,768구간, 100%는 327,680구간입니다. 수집을 중단하면 저장된 자료부터 이어갑니다. 이전 작업은 시작 당시의 학습 방식을 유지합니다. 균형 11시간+와 고품질 20시간+는 예상치입니다. 고품질+는 선택한 비율에 따라 다운로드와 학습에 수일에서 수십 일 이상 걸릴 수 있습니다.

모든 혼합 프로필은 Fast 민감도 측정에서 **4,096,000토큰**(1,024토큰 × 4,000구간)을 사용합니다. 전체 입력에서 채널별 통계를 계산하고 활성값 표본 4,096개를 저장합니다. RCO는 측정한 오차를 재사용합니다. 층별 공동 최적화에는 균형 2,048,000토큰, 고품질 4,096,000토큰을 씁니다. 새 민감도 측정과 혼합 보정 자료에서 ESC·CAN 전용 예제를 제외했습니다. 호환되는 측정 기록이 없으면 자동으로 다시 측정하며 이전 기록은 유지합니다. 표시된 시간은 예상치이며, 해당 시간이 지나도 작업은 계속됩니다.

5번 탭의 로그 옆에 단계 목록과 세로 진행률 표시가 나옵니다. 민감도 측정과 모든 품질 단계의 양자화 작업은 **C**를 누르고 중단한 뒤 같은 탭의 **양자화 재개**에서 선택해 이어갈 수 있습니다. 완료한 후보, 층별 출력과 고품질의 KL 갱신 상태를 `cache/quant-resume`에 보존합니다. 진행 중이던 구간은 다시 계산할 수 있으니 완료할 때까지 원본과 캐시를 그대로 두세요. 여유 공간이 **1GiB 이하**가 되면 중단을 요청합니다. 체크포인트를 저장할 공간이 부족해 경로 입력 창이 뜨면 다른 드라이브의 폴더를 입력하세요. 재개할 때도 그 드라이브를 연결해 두세요.

**고품질**에서는 최상위 후보의 한 층 안에서 Attention과 MLP를 함께 보정합니다. 배정된 형식을 유지하면서 GGML 코드와 스케일을 함께 학습합니다. 1,024토큰짜리 네 구간에서 Gumbel 잡음을 각각 새로 뽑고 기울기를 누적해 Lion으로 1,000번 갱신합니다. 학습용 4,000구간을 한 번씩 처리하며 검증용 두 구간은 분리합니다. 블록 보정은 기존 코드를 포함해 2비트는 4개, 3·4비트는 5개, 그 이상은 최대 6개를 비교합니다. GPU 여유 공간이 부족하면 32 MiB 버퍼 두 개로 RAM에서 후보를 순차 전송하며 계산을 병행합니다. 원본 BF16 출력은 목표값으로 사용하고 이전 층의 양자화 오차를 다음 층에 전달합니다. 이 단계의 VRAM 목표는 한 층 전체가 들어가면 95%, 분할 시 90%, 메모리 부족으로 재시도할 때 85%입니다. JSON의 `block_refinement`에 최대 사용량과 채택 여부가 기록됩니다.

**균형과 고품질은 일반 Attention·MLP와 ARA가 변경한 Attention 출력 행렬·MLP 하향 투영 행렬에 각각 예산을 배정합니다.** 매 탐색 회차의 민감도와 이전 후보의 평가 결과로 네 그룹의 예산을 정하고 그룹별 RCO를 진행합니다. 고품질은 이어서 선택된 예산을 지키며 표본마다 전체 모델 KL을 한 번에 역전파합니다. ARA 적용 기록이 없으면 일반 두 그룹을 사용합니다. 같은 구성의 민감도 기록을 재사용할 수 있고 결과 GGUF의 JSON에서 `rco_groups`로 각 예산과 실제 크기를 확인할 수 있습니다.

균형·고품질·고품질+의 배분기는 매 단계에 갱신 방향 투영, 바이트 예산 복귀, 모멘텀 이동, 정수 배정을 적용합니다. 재구성 오차로 배정을 탐색한 뒤 후보 GGUF의 **선택용 KL과 레이어 출력 차이**를 다음 배정에 반영합니다.

**RCO 표본 수**　새 작업에서 단계당 Gumbel 표본은 빠르게 1개, **균형 2~8개**, **고품질 2~16개**, **고품질+ 2~32개**입니다. CPU에서 여러 표본의 정밀도 배정을 묶어서 계산하고, 배정 차이와 여유 RAM에 따라 표본 수를 조절합니다. 표본마다 동적 계획법으로 바이트 예산을 맞춥니다. 기울기를 평균 낸 후 접평면 투영, 편향 보정 Adam, 예산 복귀와 모멘텀 이동을 적용합니다. 이전 체크포인트를 재개하면 처음 설정을 유지합니다.

**실제 모델 KL 역전파**　고품질과 고품질+는 각 모드의 표본 범위를 그대로 사용해 4,096,000토큰을 32단계로 나눠 처리합니다. 매 단계에 1,024토큰짜리 125구간을 쓰고 구간당 64곳, 전체 256,000곳에서 전체 어휘의 KL을 계산합니다. 임베딩과 보호 대상을 제외한 디코더 행렬 최대 410개에서 현재 형식과 인접 정밀도 한 가지를 같은 바이트 예산으로 비교합니다. 양쪽 방향이 모두 가능하면 8단계마다 방향을 바꾸고 각 배정의 옵티마이저 상태를 따로 유지합니다.

KL 단계에서 실측 처리 속도에 따라 표본 수를 조절합니다. 동시에 처리할 개수는 여유 RAM과 VRAM에 맞춰 따로 정합니다. 메모리에 여유가 있으면 전용 CUDA 스트림과 32 MiB 고정 메모리 버퍼 두 개로 현재 층을 계산하는 동안 다음 층의 가중치를 미리 전송합니다. 병렬 처리 중 메모리가 부족하면 같은 표본을 순차 처리합니다. JSON 보고서의 `kl_optimization.history`에서 단계별 표본 수(`draws`)와 동시 처리 수(`parallel`)를 확인할 수 있습니다.

마지막에 잡음을 빼고 계산한 배정을 기존 후보와 비교합니다. 중복 배정, 개선 정체, 남은 시간에 따라 배정 탐색을 줄입니다. KL 역전파를 시작하면 시간 목표를 넘겨도 32단계를 마칩니다. 실제 소요 시간은 목표를 넘을 수 있습니다.

**공동 최적화 후 스케일 KL 미세조정**은 새 고품질과 고품질+에서 32단계 더 진행합니다. 선택한 BF16 모델의 256,000개 위치를 기준으로 비교합니다. ARA 병합본을 선택하면 병합 후 출력이 기준이 됩니다. 60개 층의 Attention과 MLP 블록 스케일만 조정하고 비트 배정, 양자화 코드, 공유 임베딩은 유지합니다.

스케일 보정 결과는 `scale_refinement.selected`와 `scale_refinement.cache_hits`에 기록합니다. Gemma 4 31B의 전체 BF16 로짓 캐시에는 125GiB가 필요합니다. 공간이 부족하면 최대 16구간씩 다시 계산합니다. 이전 체크포인트로 재개하면 처음 구성을 유지합니다.

단계별 수치는 `plan_selection.candidates`, 탐색 횟수와 종료 사유는 `plan_selection.search`, 채택한 IQ 텐서의 보정 내역은 `iq_refinement`에서 확인합니다. 최종 보고에는 별도 답변을 사용합니다. [양자화 안내서](QUANTIZATION.md)에 계산 방법을 정리했습니다.

도구는 `cache\gsq31`에 최근 보정 텐서 한 세트만 유지합니다. Gemma 4 31B 기준 약 24 GiB입니다. 이전 임시 텐서는 자동으로 정리하고 모델, 민감도 측정값, 비트 배정표와 비교 기록은 보존합니다. 후보 GGUF를 만드는 동안에는 [별도 여유 공간](QUANTIZATION.md#gsq-캐시와-디스크-공간)이 필요합니다.

| 형식 | 목표 bpw | 형식 | 목표 bpw |
| --- | ---: | --- | ---: |
| IQ2_XS | 2.50 | Q4_K_M | 4.85 |
| IQ2_S | 2.75 | Q5_K_M | 행렬별 혼합 |
| **IQ2_M** | **2.90** | Q6_K | 6.5625 |
| IQ3_XS | 3.30 | Q8_0 | 8.50 |
| IQ3_S | 3.50 | NVFP4 | 4.50 |

**IQ2·IQ3 혼합 정밀도**　기본 BPW에서 Fast는 전체 텐서 용량이 같은 GGUF 후보 두 개를 먼저 만듭니다. 입력 임베딩과 출력 헤드가 공유하는 행렬에 각각 `Q3_K`와 `Q4_K`를 적용하고, 남은 용량은 측정한 민감도와 [프로필별 정밀도 하한](QUANTIZATION.md#gemma-4-31b의-공유-임베딩-비교)에 따라 디코더에 배분합니다. 선택된 임베딩을 채널 중요도 없이 다시 비교한 뒤 디코더 배정을 최대 네 가지 더 시험합니다. IQ 프리셋 다섯 종 모두 `fast_depth`와 `fast_depth_wide`를 비교할 수 있습니다. 두 후보는 행렬 역할과 깊이 구간별 참고값에 `목표 BPW / 2.75`를 곱하고 측정된 민감도에 따라 용량을 배분합니다. 임시 GGUF 두 개를 번갈아 사용합니다. IQ2_S와 IQ3_S 행렬에서는 자체 인코더보다 학습 손실과 검증 NMSE가 모두 낮은 행만 GGML 결과로 교체합니다.

후보 선택 점수에 평균 KL 45%, KL P95 15%, Top-1 불일치율 30%, 층별 출력 NMSE 10%를 반영합니다. 균형·고품질·고품질+는 이 중 점수가 좋은 배정으로 시작합니다.

**후보 채택 기준**　공동 최적화에서는 기존 블록, 행별 검증본, 전체 후보를 같은 검증 입력으로 비교합니다. 새 작업에서는 전체 모델 종합 점수가 최초 후보와 직전 채택본보다 모두 좋아져야 합니다. 평균 KL은 최대 0.001 nat, KL P95는 0.005 nat까지 증가할 수 있고 Top-1 일치율은 최대 0.10%p까지 하락할 수 있습니다. 손실이 있으면 층별 출력 NMSE 평균이 최소 1%, KL과 Top-1이 함께 나빠지면 최소 2% 감소해야 합니다. 기존 GGUF를 교체하기 전에는 별도 평가 문항으로 다시 검증합니다. [채택과 교체 기준 보기](QUANTIZATION.md#새-작업의-후보-채택-기준)

GGUF 옆 JSON에서 `plan_selection.candidates`는 각 후보의 측정값, `plan_selection.fast_winner`는 Fast에서 선택한 후보, `weight_share_pct`는 최종 형식별 가중치 비율을 보여줍니다. 수동 BPW도 두 임베딩을 같은 용량으로 배정할 수 있으면 같은 절차를 따릅니다. 불가능하면 로그에 이유를 표시하고 깊이별 비교를 생략한 뒤 11종 탐색과 `Q8_0` 공유 임베딩을 사용합니다. 이전 작업을 재개하면 시작 당시의 배정 방식을 유지합니다.

**IQ2 선택 기준**　`IQ2_S`는 2.75 bpw를 목표로 합니다. `IQ2_M`의 목표는 2.90 bpw입니다. 다섯 IQ 프로필은 모두 IQ2_S의 배정 규칙과 정밀도 하한을 목표 bpw에 맞춰 조정합니다. 두 프로필 모두 표준 IQ2_S GGUF 형식을 사용합니다. `IQ2_M`은 LORA HERETIC 전용 프로필로, GGUF의 `rco.profile`과 JSON 보고서에 기록됩니다. 두 파일을 함께 보관하려면 5번 탭에서 같은 safetensors를 입력으로 선택해 각 프로필로 저장하세요. `quantization` 아래에 프로필별 폴더가 생깁니다. 아래 2.75 bpw 측정값은 이전 `IQ2_S` 배정으로 얻은 결과입니다.

혼합 형식은 전체 텍스트 가중치의 예산을 맞추고 고정 형식은 행렬 블록 기준을 사용합니다. IQ3_XS는 이 프로젝트의 혼합 프로필 이름입니다. 실제 블록 종류는 `.gguf.json`의 `plan`에서 확인하세요.

### GGUF 평가 데이터셋

LORA HERETIC은 다음 7개 데이터셋으로 각 GGUF 후보와 양자화에 사용한 BF16 모델을 비교합니다. `prompt128k-v1`은 대화 템플릿, 사용자 입력, 참고 문맥, 도구 정의, 참조 답변을 포함한 전체 대화에서 두 모델의 다음 토큰 예측을 비교합니다. 예제 코드를 실행하거나 외부 도구를 호출하지 않습니다.

| 데이터셋 | 평가 내용 | 데이터셋 라이선스 |
| --- | --- | --- |
| [Belebele](https://huggingface.co/datasets/facebook/belebele) | 한국어·영어·일본어·중국어 간체 독해 | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k) | 수학 문장제와 풀이 과정 | [MIT](https://opensource.org/license/mit) |
| [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc) | 객관식 과학 문제 | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| [HumanEval](https://huggingface.co/datasets/openai/openai_humaneval) | Python 함수 완성 | [MIT](https://opensource.org/license/mit) |
| [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) | Python 문제·테스트 예제·참조 코드 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [BFCL v3 Simple](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard) | 도구 정의·함수명·호출 인자 | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) |
| [GovReport](https://huggingface.co/datasets/launch/gov_report) | 긴 정부 보고서를 읽고 주제와 핵심 내용을 차례로 묻는 대화 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

후보 선정용과 결과 보고용으로 서로 다른 대화 세트를 사용합니다. 보고용 세트로는 기존 GGUF를 교체해도 되는지 확인합니다. 두 세트 모두 양자화 보정 자료 및 ARA 거부율 평가 문항과 별개입니다. 아래에 수록한 이전 IQ2_S와 IQ3_S 비교 실험에는 고정 답변 24개를 사용했습니다.

[데이터셋 저자와 사용 버전](CONTRIBUTORS.md#gguf-evaluation-datasets) · [평가 자료 구성 코드](src/heretic/quant_bench_data.py)

## 6. 최종 GGUF 테스트와 재양자화

`6 서빙` → `테스트 대상`에서 저장한 GGUF를 고르고 `ON 서버 켜기` → `WEB 웹 채팅 열기`로 이동합니다. `연결하기`를 누른 뒤 3단계에서 사용했던 질문을 다시 보내 양자화 전후를 비교하세요.

- **연결 전** 컨텍스트 16K·32K·64K·128K·160K·256K와 KV 캐시 Q4·NVFP4·Q8·FP16을 고릅니다. 처음에는 16K와 Q8로 시작해 보세요.
- **대화 중** 사고 수준을 Off부터 Max까지 조절하고 사고 표시를 접거나 펼칠 수 있습니다. 실시간 tok/s, 컨텍스트 사용률, 질문 대기열, 코드와 표 렌더링을 지원합니다. 긴 대화는 이전 내용을 요약해 이어갑니다.
- **연결 종료** 금색 `GPU 해제`는 모델을 내립니다. 서버까지 닫으려면 `OFF 서버 끄기`를 선택합니다. 브라우저 탭을 닫거나 새로고침하면 해당 탭의 대화가 사라집니다. 대기 상태에서 TUI의 `Q`를 누르면 이 프로젝트의 서버를 종료하고 TUI를 닫습니다.

![IQ2_S 로컬 웹 채팅과 사고 표시, 실시간 생성 속도 및 컨텍스트 사용률](docs/images/07-chat.jpg)

웹 채팅은 양자화 모드에서 완료한 Trial과 이 프로젝트가 생성한 GGUF를 지원합니다. NVFP4 KV, 공유 임베딩 NVFP4 GGUF 로더, Blackwell FP4 프리필은 [추가 빌드](docs/setup-windows.md)가 필요합니다. 컨텍스트 길이와 처리 속도는 사용 가능한 메모리 및 CPU 오프로딩에 따라 달라집니다.

웹 채팅은 답변에서 반복 구간을 감지하면 해당 부분을 지우고 한 번 다시 생성합니다. 복구에 실패하면 해당 문답은 다음 요청에서 제외합니다. 반복이나 출력 오류가 발견되면 `GPU 해제` 후 `5 양자화`에서 기존 GGUF를 선택해 `민감도 재측정 후 재양자화`를 검토합니다. IQ2_S, IQ2_M, IQ3_S는 기존 GGUF의 오차와 이전 배정 기록을 참고해 연결된 병합 safetensors에 선택한 품질 모드로 재양자화를 진행합니다. 병합본과 보고서를 함께 보관하세요.

> [!WARNING]
> **재양자화 시작 전**에 기존 GGUF를 보존하려면 `S`를 누르세요. 같은 품질 모드에서 `Y`로 교체를 승인하고 새 파일이 [개선 기준](QUANTIZATION.md)을 통과하면 기존 GGUF와 해당 JSON이 **영구 삭제**됩니다. 다른 형식도 만들려면 같은 safetensors를 다시 선택하세요.

**개선 기준 미충족 팝업**에서는 파일명과 KL, Top-1을 확인한 뒤 `Y`를 누르면 기존 파일을 유지하고 새 GGUF와 JSON을 따로 저장합니다. `N`은 해당 후보만 버립니다. `Esc`로 결정을 미루면 **5번 양자화 → 양자화 재개**에서 다시 선택할 수 있습니다. 보류한 후보는 디스크 공간을 사용합니다.

## 처음 시작하기

Windows x64, Python 3.11, CUDA용 PyTorch와 NVIDIA RTX, Node.js 22 이상을 사용합니다. 웹 채팅은 JDK 17과 Gradle 8.10.2로 빌드합니다. **현재 레이어별 탐색과 양자화는 Gemma 4 31B IT Dense에 맞춰져 있습니다.**

1. [Git LFS](https://git-lfs.com/) 설치 후 `git lfs install`을 실행하고 사용할 브랜치를 복제하세요. 저장소에서 `git lfs pull`로 평가 자료를 받은 뒤 **`Heretic_TUI.bat`을 더블클릭**합니다. Python 3.11 64비트가 없으면 설치 안내가 나옵니다.
2. 첫 실행에서 `.venv`를 생성하고 CUDA용 PyTorch와 torchvision, 프로젝트 의존성, llama.cpp b12977 도구를 준비합니다. 처음에는 수 GB의 다운로드가 필요할 수 있습니다. 이후에는 설치된 패키지와 도구를 재사용합니다.
3. TUI의 안내에 따라 [Gemma 4 31B IT](https://huggingface.co/google/gemma-4-31B-it) 원본 BF16 샤드와 설정, 토크나이저를 `models\` 바로 아래에 넣습니다. 1초마다 파일을 확인하므로 창을 다시 열 필요가 없습니다.
4. 새 작업은 `Start 새 탐색`, 기존 기록을 이어가거나 완료한 Trial을 저장할 때는 `Resume 이어하기`를 선택합니다. `output\`은 결과물을 저장하는 폴더입니다.
5. 웹 채팅을 쓰려면 `gradle.bat -p .\trial-chat bootJar`로 서버를 빌드합니다.

**첫 실행 준비 화면이 뜨면** [누락 항목별 해결 방법](docs/setup-windows.md#첫-실행-준비-화면)에서 해당 경로를 확인하세요. `config.layerwise.toml`은 저장소에 포함된 실행 설정이고, `models\config.json`은 원본 모델에 포함된 설정입니다. 두 기본 폴더의 `.gitkeep`은 그대로 두어도 됩니다.

모델 가중치와 개인 체크포인트는 별도로 준비합니다. 이 저장소의 Trial 96 기록은 실험 결과를 살펴보는 용도입니다. 같은 번호를 선택해 모델을 불러오려면 해당 실행의 로컬 체크포인트와 후보 가중치가 필요합니다.

## TUI 탭 사용법

| 탭 | 할 수 있는 일 |
| --- | --- |
| **0 개요** | 새 탐색과 이어하기, 메모리 사용량, 추천 후보, 진행률 확인 |
| **1 잔차 분석** | 원본 또는 병합 BF16 모델의 층별 활성화 비교. [분석 안내](LAYERWISE_ARA.md#1번-잔차-분석) |
| **2 Trial 기록** | 마우스 휠로 탐색, `K`로 KL 통과 후보 필터, `B`로 우선 후보 이동, `W`로 웹에서 선택 |
| **3 실행 로그** | Python과 llama.cpp 로그 확인, `F`로 출력 필터 전환 |
| **4 설정** | 한국어, English, 简体中文, 日本語 중 화면 언어 선택 |
| **5 양자화** | 민감도 측정, 비트 배정, GGUF 생성과 재양자화 |
| **6 서빙** | BF16 원본, Trial 또는 GGUF 선택, Spring Boot 서버 시작·종료와 웹 채팅 열기 |
| **7 추가 문항** | 평가 문항 최대 100개 추가·덮어쓰기·삭제. 입력 중에는 본문이 보이고 저장 후에는 번호만 표시됩니다. |

RAM 사용 목표는 90%이며 첫 메모리 부족 시 85%로 낮춥니다. Qwen4 BF16의 VRAM 목표는 97.5%에서 95%, 90%, 85% 순으로 내려갑니다. 다른 레이어별 모델의 VRAM 목표는 90%에서 85%로 내려갑니다.

## RTX 5090 Laptop에서 측정한 Gemma 4 31B IT

**100회 중 45회가 KL 기준을 통과했습니다.** 그중 거부 수가 가장 적은 Trial 96을 골랐습니다. 변경 전 126/314건(40.13%)에서 46/314건(14.65%)으로 줄었고, BF16 첫 토큰 KL은 0.069198이었습니다. 이 후보는 Attention 18개 층과 MLP 2개 층에 변경을 적용했습니다.

두 문항군에서 응답이 비었거나 지정된 표현이 검출된 경우를 합산했습니다. 46/314라는 결과만으로는 무해한 214문항 중 몇 건을 거절했는지 알 수 없습니다.

아래 시간과 일치율은 품질 모드 추가 전의 측정 기록입니다. 균형·고품질 모드의 측정 결과는 추후 별도로 기록합니다.

| 작업 | 경과 시간 | 측정 범위 |
| --- | ---: | --- |
| Heretic ARA 탐색 전체 | **약 4시간 57분 10초** | 초기 준비를 포함해 Trial 100회 완료까지 |
| 그중 Trial 1–100 | **3시간 55분 16초** | 1회 평균 2분 21초 |
| Trial 96 저장 | 약 4분 9초 | 첫 safetensors 샤드 생성부터 병합본 KL 기록까지 |
| 기존 GGUF 생성 · IQ2_S | **약 31분 11초** | 새 보정, 민감도 측정, 재양자화와 품질 보고서 |
| 기존 GGUF 생성 · IQ3_S | **약 15분 27초** | 기존 측정값과 배정 계획 재사용, GGUF 생성과 품질 보고서 |

Trial 시간은 Optuna 기록에서 계산했습니다. 나머지는 파일 생성·기록 시각으로 추정했습니다. IQ2_S와 IQ3_S의 준비 범위가 달라 형식별 속도 비교에는 주의가 필요합니다.

### 양자화 전후 전체 일치율

| 결과물 | 실제 bpw | 파일 크기 | 일치한 토큰 위치 | 전체 Top-1 일치율 | 평균 KL ↓ |
| --- | ---: | ---: | ---: | ---: | ---: |
| IQ2_S | 2.7500 | 9.84 GiB | 1,155 / 1,344 | **85.9375%** | 0.406608 |
| IQ3_S | 3.5000 | 12.52 GiB | 1,239 / 1,344 | **92.1875%** | 0.110920 |

**비교 원본은 GGUF를 만들 때 사용한 Trial 96 병합 safetensors입니다.** NVFP4 기반 텍스트 가중치를 BF16으로 복원하고 LoRA를 병합한 파일입니다. 24개 고정 답변의 각 위치에서 같은 문맥을 주고 두 모델이 가장 높은 확률로 예측한 다음 토큰을 비교했습니다. 이 비율은 문항 정답률이나 Google 배포 원본과의 직접 일치율을 나타내지 않습니다.

[단계별 시간과 언어별 결과](docs/gemma4-31b/README.md) · [100회 전체 기록 CSV](docs/gemma4-31b/trials.csv) · [411개 행렬별 비트 배정 CSV](docs/gemma4-31b/matrix-types.csv) · [측정값 JSON](docs/gemma4-31b/metrics.json)

## 기여자와 라이선스

1. **[p-e-w](https://github.com/p-e-w) · Philipp Emanuel Weidmann**와 [Heretic 기여자들](https://github.com/p-e-w/heretic/graphs/contributors)이 원본 Heretic과 ARA 구현의 기반을 만들었습니다.
2. [GSQ](https://arxiv.org/abs/2604.18556)의 Alireza Dadgarnia, Soroush Tabesh, Mahdi Nikdan, Michael Helcig, Eldar Kurtic, Maximilian Kleinegger, Dan Alistarh와 [RCO](https://arxiv.org/abs/2605.00649)의 Michael Helcig, Dan Alistarh의 연구를 참고했습니다.
3. [Georgi Gerganov](https://github.com/ggerganov)와 [llama.cpp 기여자들](https://github.com/ggml-org/llama.cpp)이 GGML, GGUF와 추론 엔진을 제공했습니다.
4. 이 파생판을 개발하고 실험한 저는 GitHub에서 [LEPTONNW](https://github.com/LEPTONNW), Hugging Face에서 [RoundRobin237](https://huggingface.co/RoundRobin237)이라는 이름으로 활동합니다. [OpenAI Codex](https://openai.com/codex/)는 코드 구현, 분석과 문서 작성을 도왔습니다.
5. **보정 데이터 제공자**는 Hugging Face의 Anton Lozhkov, Loubna Ben Allal, Leandro von Werra, Thomas Wolf(2024)입니다. [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)의 데이터베이스 라이선스는 [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/)이며 [Common Crawl 이용약관](https://commoncrawl.org/terms-of-use)도 적용됩니다. [모델 카드 출처 표기 예시](CONTRIBUTORS.md#fineweb-edu)를 참고하세요. 새 혼합 자료에 쓰는 [FineWeb2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2)와 [Stack-Edu](https://huggingface.co/datasets/HuggingFaceTB/stack-edu)의 [출처와 사용 범위](CONTRIBUTORS.md#fineweb2-and-stack-edu)도 확인할 수 있습니다.

2026-12-14에 공개한 수정판입니다. 원본의 [GNU AGPL v3.0 또는 이후 버전](LICENSE)을 유지합니다. [기여자별 역할과 외부 라이선스](CONTRIBUTORS.md)에서 세부 사항을 확인할 수 있습니다.

**[Hugging Face에서 RoundRobin237 보기](https://huggingface.co/RoundRobin237) · [PayPal로 개발 후원하기](https://www.paypal.com/ncp/payment/7BQPECZLT3R9A)**
