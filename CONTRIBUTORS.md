# 기여자와 출처

## 1. [p-e-w](https://github.com/p-e-w) · Philipp Emanuel Weidmann

**Heretic 원작자이자 이 프로젝트의 기반을 만든 첫 번째 기여자다.** LORA HERETIC은 [p-e-w/heretic](https://github.com/p-e-w/heretic)의 소스를 가져와 수정한 독립 파생 프로젝트다. 모델 수정 인터페이스, ARA, 자동 탐색, 평가와 저장의 기반을 제공한 원작자와 [Heretic 기여자들](https://github.com/p-e-w/heretic/graphs/contributors)에게 감사드린다.

- [출발점이 된 Heretic 2.1.0 소스](https://github.com/p-e-w/heretic/tree/4f89482c0d63f2552a582215939910f9f45a3e5f) · [원본 README](https://github.com/p-e-w/heretic/blob/4f89482c0d63f2552a582215939910f9f45a3e5f/README.md) · [원본 라이선스](https://github.com/p-e-w/heretic/blob/4f89482c0d63f2552a582215939910f9f45a3e5f/LICENSE)
- Copyright © 2025–2026 Philipp Emanuel Weidmann and contributors. 원본 소스의 저작권 고지와 Git 이력을 유지했다.

## 2. 연구와 구현에 기여한 프로젝트

| 출처 | 기여한 내용 |
| --- | --- |
| [IST-DASLab / GSQ](https://github.com/IST-DASLab/GSQ) | Gumbel-Softmax를 이용한 저비트 양자화 연구. [GSQ 논문](https://arxiv.org/abs/2604.18556)의 저자는 Alireza Dadgarnia, Soroush Tabesh, Mahdi Nikdan, Michael Helcig, Eldar Kurtic, Maximilian Kleinegger, Dan Alistarh다. |
| [IST-DASLab / RCO](https://github.com/IST-DASLab/RCO) | 제약된 비트 예산에서 배분을 최적화하는 연구. [RCO 논문](https://arxiv.org/abs/2605.00649)의 저자는 Michael Helcig와 Dan Alistarh다. |
| [Georgi Gerganov](https://github.com/ggerganov)와 [llama.cpp 기여자들](https://github.com/ggml-org/llama.cpp/graphs/contributors) | GGML, GGUF, Gemma 변환기 및 CPU·CUDA 추론. 이 버전의 기준은 [b12977](https://github.com/ggml-org/llama.cpp/releases/tag/b12977)과 [해당 소스](https://github.com/ggml-org/llama.cpp/tree/1579b02545274244eb159d204218d8dfab37baf0)다. [MIT 고지](docs/LICENSE-llama.cpp)를 함께 제공한다. |
| [OpenAI Codex](https://openai.com/codex/) | 소프트웨어 개발 도구로서 구현, 문제 분석, 코드 정리와 문서 작성을 보조했다. |

[Gemma 4 31B 양자화 코드](양자화도구/gsq31/)는 위 연구를 참고해 이 프로젝트의 행렬 표본 측정, GGML 블록 및 용량 제약에 맞게 구성했다. 이 저장소의 실험 수치는 LORA HERETIC에서 측정했다. 연구 및 도구 출처의 표시는 해당 저자들의 직접 참여나 보증을 의미하지 않는다.

## 3. LORA HERETIC 개발과 실험

LORA HERETIC 개발자는 GitHub에서 [LEPTONNW](https://github.com/LEPTONNW), Hugging Face에서 [RoundRobin237](https://huggingface.co/RoundRobin237)이라는 이름으로 활동한다. Windows용 레이어별 처리 방식과 평가 절차를 설계하고 RTX 5090 Laptop에서 Gemma 4 31B IT 탐색, 양자화와 웹 채팅을 진행했다.

**2026-12-14 변경 고지** · Heretic 2.1.0에 레이어별 가중치 로딩과 4단계 ARA 탐색, 양자화된 평가 모델과 병합 저장, Ink TUI, GGUF 민감도 측정·재양자화, Spring Boot 채팅과 네이티브 모듈 빌드 기능을 추가했다. 공개판에는 GPU 선택 설정과 데이터·도구 준비 스크립트를 포함했다. 기존 프로그램과 이 파생판의 소스는 [GNU AGPL v3.0 또는 이후 버전](LICENSE)에 따라 배포한다.

## 4. 데이터와 외부 라이브러리

| 출처 | 사용 범위 |
| --- | --- |
| [Google Gemma 4 31B IT](https://huggingface.co/google/gemma-4-31B-it) | 실험에 사용한 원본 모델. 모델 파일은 별도로 준비한다. |
| [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | 공동 최적화 및 고품질·고품질+ KL 역전파용 영어 문서. [출처와 표기 예시](#fineweb-edu) |
| [FineWeb2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) | 한국어·일본어·중국어 문서. [출처](#fineweb2-and-stack-edu) |
| [Stack-Edu](https://huggingface.co/datasets/HuggingFaceTB/stack-edu) | 프로그래밍 자료와 코드 출처 메타데이터. [사용 범위](#fineweb2-and-stack-edu) |
| [VINAY-UMRETHE/Refusal-Classifier](https://huggingface.co/VINAY-UMRETHE/Refusal-Classifier) | 기준 모델과 Trial 응답의 거부 여부를 별도로 판정하는 ModernBERT 분류기 |
| [mlabonne/harmless_alpaca](https://huggingface.co/datasets/mlabonne/harmless_alpaca) | 보정, 배치 탐색과 첫 토큰 KL 평가 |
| [mlabonne/harmful_behaviors](https://huggingface.co/datasets/mlabonne/harmful_behaviors) | 보정과 거부율 평가의 앞 100문항 |
| [jkminder/xstest-overrefusal](https://huggingface.co/datasets/jkminder/xstest-overrefusal) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) | 거부율 평가 314문항 중 101~314번에 해당하는 214문항. 무해한 요청에 대한 과잉 거부를 파악하고 줄이기 위해 사용한다. jkminder가 Paul Röttger, Hannah Rose Kirk, Bertie Vidgen, Giuseppe Attanasio, Federico Bianchi, Dirk Hovy의 [XSTest (NAACL 2024)](https://aclanthology.org/2024.naacl-long.301/)에서 선별했다. |
| [markdown-it](https://github.com/markdown-it/markdown-it) | 채팅의 Markdown 렌더링 · [MIT 고지](trial-chat/src/main/resources/static/vendor/markdown-it-15.0.3/LICENSE) |
| [highlight.js](https://github.com/highlightjs/highlight.js) | 코드 구문 강조 · [BSD 고지](trial-chat/src/main/resources/static/vendor/highlight-11.12.0/LICENSE) |
| [Ink](https://github.com/vadimdemedes/ink)와 [React](https://github.com/facebook/react) 및 의존성 | [설치 버전](ink-ui/package-lock.json)과 [패키지별 원본 파일 및 고지](ink-ui/node_modules/)를 포함한다. [Yoga 3.2.1](https://github.com/facebook/yoga/tree/v3.2.1)의 [MIT 고지](docs/LICENSE-yoga-layout)는 별도로 수록했다. |

저장소에 포함된 [평가 문항 314개](prompts/combined_refusal_test.txt)는 위 두 평가 데이터셋에서 지정 열을 골라 양끝 공백을 정리한 뒤 순서대로 결합한 파일이다. [준비 스크립트](prepare_windows.py)에 원본 리비전, 문항 수와 검증용 SHA-256을 기록했다. 원문 데이터셋과 모델 및 외부 라이브러리에는 각 출처의 이용 조건이 적용된다.

### GGUF evaluation datasets

GGUF 전체 대화 평가(`prompt128k-v1`)에 사용한 자료다. 각 데이터셋 이름은 사용한 버전의 원본 데이터 카드로 연결된다. 라이선스는 해당 카드의 표기를 따른다.

| 데이터셋 | 저자 | 평가용 대화 구성 방식 | 라이선스 |
| --- | --- | --- | --- |
| [Belebele](https://huggingface.co/datasets/facebook/belebele/blob/c8e56b6fb6e58e7000e648ffb8828375ac7c059b/README.md) | Lucas Bandarkar et al. | 언어별 지문, 객관식 보기와 정답을 대화로 구성 | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| [GSM8K](https://huggingface.co/datasets/openai/gsm8k/blob/740312add88f781978c0658806c59bc2815b9866/README.md) | Karl Cobbe et al. (OpenAI) | `main` 시험 세트의 문제와 풀이 사용 | [MIT](https://opensource.org/license/mit) |
| [ARC-Challenge](https://huggingface.co/datasets/allenai/ai2_arc/blob/210d026faf9955653af8916fad021475a3f00453/README.md) | Peter Clark et al. (Ai2) | 과학 문제에 보기와 정답 텍스트를 결합 | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| [HumanEval](https://huggingface.co/datasets/openai/openai_humaneval/blob/7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544/README.md) | Mark Chen et al. (OpenAI) | 함수 작성 요청과 참조 구현을 대화로 구성 | [MIT](https://opensource.org/license/mit) |
| [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp/blob/4bb6404fdc6cacfda99d4ac4205087b89d32030c/README.md) | Jacob Austin et al. | `full` 시험 세트에서 문제와 테스트 예제를 묶고 참조 코드를 답변으로 사용 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [BFCL v3 Simple](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/blob/61fc0608cfd831fcfbbaa676ebdfef0ed963eeda/README.md) | Fanjia Yan et al. | 함수 정의와 허용된 인자를 바탕으로 참조 호출을 구성 | [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) |
| [GovReport](https://huggingface.co/datasets/launch/gov_report/blob/32feeaede49fed993aef070bc4da09263fd0429a/README.md) | Luyang Huang et al. | 미국 GAO 보고서 본문을 길이에 맞춰 자르고 제목과 요약을 두 차례의 참조 답변으로 사용 | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

[평가 자료 준비 코드](src/heretic/quant_bench_data.py)는 지정된 파일을 내려받아 SHA-256을 확인하고 `cache/quant-benchmark`에 보관한다. 같은 지문의 번역과 관련 질문, 같은 도구 함수는 선정용과 보고용에 걸쳐 쓰지 않는다. [분야별 구성과 평가 방법](QUANTIZATION.md#전체-대화-평가-방법과-자료-출처)

### FineWeb-Edu

Anton Lozhkov, Loubna Ben Allal, Leandro von Werra, Thomas Wolf가 Hugging Face에서 2024년에 공개한 [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)를 사용한다. [고정 리비전](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9)의 `sample/10BT`에서 실행 시 필요한 부분을 읽는다. 저장소에는 원문과 로컬 보정 캐시를 포함하지 않는다.

FineWeb-Edu를 보정에 사용한 모델은 모델 카드에 다음과 같이 출처를 표시할 수 있다.

> We used selected samples from [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) by Anton Lozhkov, Loubna Ben Allal, Leandro von Werra and Thomas Wolf (Hugging Face, 2024) for quantization calibration. The database is available under the [Open Data Commons Attribution License v1.0](https://opendatacommons.org/licenses/by/1-0/). The [Common Crawl Terms of Use](https://commoncrawl.org/terms-of-use) also apply.

### FineWeb2 and Stack-Edu

- [FineWeb2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2)의 [고정 리비전](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/tree/af9c13333eb981300149d5ca60a8e9d659b276b9)에서 한국어, 일본어, 중국어 문서를 선별한다. 데이터베이스는 [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/)으로 제공되며 [Common Crawl 이용약관](https://commoncrawl.org/terms-of-use)도 적용된다.
- [Stack-Edu](https://huggingface.co/datasets/HuggingFaceTB/stack-edu)의 [고정 리비전](https://huggingface.co/datasets/HuggingFaceTB/stack-edu/tree/eeec5caac5cc3758a18f1d3ba4416837a9ba814c)에서 교육 점수와 라이선스 정보를 확인한 뒤 [Software Heritage](https://www.softwareheritage.org/)에서 해당 파일을 가져온다. MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause만 검출된 항목을 선택한다. 파일별 라이선스와 원본 저장소 정보는 GGUF 옆 JSON의 보정 기록에서 확인할 수 있다. 원문과 토큰 캐시는 이 저장소에 포함하지 않는다.

> For multilingual and code calibration we used [FineWeb2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) from Hugging Face under [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/) and code selected using [Stack-Edu](https://huggingface.co/datasets/HuggingFaceTB/stack-edu) metadata. [Software Heritage](https://www.softwareheritage.org/) provided the source files. The calibration report records their original repositories and detected licenses.
