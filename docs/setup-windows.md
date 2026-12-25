# Windows 설치 안내

[README](../README.md) · [전체 사용 설명서](guide-ko.md) · [네이티브 모듈 소스](../trial-chat/native/)

## 첫 실행 준비 화면

1. [Python 3.11 64비트](https://www.python.org/downloads/windows/)와 [Node.js 22 이상](https://nodejs.org/)을 설치한다. 지원되는 NVIDIA RTX와 드라이버가 필요하다.
2. [Git LFS](https://git-lfs.com/) 설치 후 `git lfs install`을 실행하고 사용할 브랜치를 복제한다. 저장소에서 `git lfs pull`로 평가 자료를 받은 뒤 **`Heretic_TUI.bat`을 더블클릭**한다. 첫 실행에는 인터넷 연결과 수 GB의 여유 공간이 필요하다.
3. 실행기가 프로젝트 안의 `.venv`를 만들고 CUDA용 PyTorch와 torchvision, 프로젝트 의존성, 필요한 llama.cpp b12977 도구를 준비한다. 314개 평가 문항과 Ink 의존성은 저장소에 포함된다. 이후 실행할 때는 설치한 패키지와 도구를 재사용한다.
4. 원본 모델이 없어도 TUI가 열린다. 개요 화면의 안내에 따라 아래 3단계의 파일을 `models\`에 넣으면 1초마다 다시 확인한다. 파일이 갖춰지면 안내가 사라지고 Start와 Resume을 사용할 수 있다. 결과물은 `output\`에 저장한다.

이미 `Heretic_TUI.bat`을 열었다면 화면에 표시된 프로젝트 경로와 누락 항목을 확인한다. 같은 PC에 다른 사본이 있어도 현재 실행한 폴더를 기준으로 검사한다.

이전 버전에서 한글 경로 때문에 `UnicodeDecodeError` 또는 `계속하려면 아무 키나 누르십시오`만 보였다면 최신 버전의 `Heretic_TUI.bat`을 다시 연다. 실행기가 Python 3.11의 패키지 초기화 전에 이 프로젝트의 `heretic_llm.pth` 경로를 상대 경로로 바꾼다. 기존 `.venv`를 그대로 사용할 수 있다.

| 표시된 경로 | 해결 방법 |
| --- | --- |
| Python 3.11 x64 | Windows용 64비트 Python 3.11을 설치하고 실행기를 다시 연다. |
| 설치 실패 | 표시된 오류와 인터넷 연결, 디스크 여유 공간을 확인한 뒤 실행기를 다시 연다. CUDA 조합을 별도로 지정해야 하는 환경은 1단계의 수동 설치를 참고한다. |
| `config.layerwise.toml` | 같은 버전의 [기본 실행 설정](../config.layerwise.toml)을 복원해 `Heretic_TUI.bat` 옆에 둔다. |
| `prompts\combined_refusal_test.txt` | 파일이 없으면 자동으로 복구한다. 기존 내용이 기준과 다르면 덮어쓰지 않는다. 변경본을 백업한 뒤 저장소의 원본 파일을 복원한다. |
| `models\config.json` | 3단계의 원본 모델 파일을 `models\` 바로 아래에 둔다. `models\gemma-4-31B-it\config.json`처럼 하위 폴더에 넣으면 실행기가 찾을 수 없다. |

실행기가 모델 가중치나 NVIDIA 그래픽 드라이버를 설치하지는 않는다. 모델 파일과 토크나이저는 직접 준비한다.

## 필요한 환경

| 용도 | 준비할 도구 |
| --- | --- |
| 모델 처리 | Windows x64, Python 3.11 x64, 지원되는 NVIDIA RTX와 드라이버, CUDA용 PyTorch |
| 양자화 저장장치 | **NVMe SSD 권장**. HDD처럼 SATA SSD보다 느린 장치에서는 모델과 캐시를 반복해서 읽고 쓸 때 심각한 병목이 생길 수 있다. |
| 6개 탭 TUI | Node.js 22 이상. 기본 배포본에는 Ink 의존성이 포함된다. Node.js가 없거나 버전이 낮으면 Python 콘솔이 열린다. |
| 로컬 웹 채팅 | JDK 17과 Gradle 8.10.2. `java.exe`와 `gradle.bat`가 PATH에 있어야 한다. |
| 선택 기능 빌드 | Visual Studio C++ 도구, MSVC 14.44, Windows SDK, CMake, Ninja. GPU 확장은 CUDA Toolkit 12.8도 필요하다. |

개발 환경은 RTX 5090 Laptop 23.9 GiB, 시스템 RAM 약 63.3 GiB였다. 이 사양은 실험 환경이다. 실제 메모리는 평가 형식, 배치, KV 캐시와 오프로딩 위치에 따라 달라진다. 원본 샤드와 캐시, 임시 파일, 출력 모델을 둘 공간을 먼저 확보한다. 빠른 로컬 SSD가 유리하다.

## 1. 프로젝트와 가상환경 수동 설치

일반적인 설치는 첫 실행 안내만 따르면 된다. Python 환경을 직접 구성하려면 PowerShell에서 아래 명령을 실행한다. 이미 저장소를 복제하고 Git LFS 자료까지 받았다면 `Heretic_TUI.bat`이 있는 폴더에서 `py -3.11 -m venv .venv`부터 시작한다. 이후 모든 명령은 이 폴더 기준이다.

```powershell
git lfs install
git clone https://github.com/LEPTONNW/LORA-HERETIC.git
Set-Location -LiteralPath .\LORA-HERETIC
git lfs pull
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

아래는 실험에 사용한 CUDA 13.2 빌드다. 드라이버와 GPU가 해당 빌드를 지원하는지 먼저 확인한다. 다른 장비라면 [PyTorch 공식 설치 페이지](https://pytorch.org/get-started/locally/)에서 호환되는 Windows CUDA용 `torch`와 `torchvision`을 이 가상환경에 설치한다. `uv.lock`에 있는 원본 프로젝트의 기본 CPU 설정만 설치하면 이 TUI의 레이어 탐색을 실행할 수 없다.

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.15.0+cu132 torchvision==0.29.2+cu132 --index-url https://download.pytorch.org/whl/cu132
.\.venv\Scripts\python.exe -I -S -X utf8 .\prepare_windows.py --startup
```

프로젝트를 편집 가능한 상태로 설치하면 `heretic-llm` 패키지 메타데이터와 현재 폴더의 소스가 연결된다. 배치 파일은 프로젝트 안의 `.venv\Scripts\python.exe`를 사용한다. 기존 Heretic과 가상환경을 분리한다.

## 2. 평가 파일과 양자화 도구

```powershell
.\.venv\Scripts\python.exe .\prepare_windows.py
```

[준비 스크립트](../prepare_windows.py)는 가중치를 읽거나 모델을 실행하지 않는다. 위 명령은 도구를 수동으로 갱신할 때 사용한다.

- `--startup`은 TUI가 사용하는 자동 설치 경로다. 첫 실행이 중단되면 배치 파일을 다시 열어 이어서 준비한다.
- `--only prompts`는 저장소에 포함된 평가 파일을 검증한다. 파일이 없을 때만 두 데이터셋의 고정 리비전에서 100개와 214개 문항을 원래 순서로 합친다. 입력 파일과 완성된 314문항의 SHA-256을 검사한다. 이미 다른 파일이 있으면 보존하고 중단한다.
- `--only quantization`은 [llama.cpp b12977](https://github.com/ggml-org/llama.cpp/releases/tag/b12977) 소스와 Windows x64 CPU 패키지를 받아 해시를 확인한다. `양자화도구\llama.cpp-b12977`에 Gemma 변환기와 GGUF 모듈을, `양자화도구\bin-b12977`에 양자화 작업용 라이브러리를 설치한다. 다시 실행하면 이 버전의 도구 파일을 갱신한다.
- 옵션을 생략하면 평가 문항 검증과 양자화 도구 준비를 차례로 한다. Trial과 웹 채팅에 필요한 CUDA 런타임은 [런타임 관리 코드](../src/heretic/trial_runtime.py)가 필요한 시점에 내려받는다.

평가 문항의 출처와 이용 조건은 [기여자와 출처](../CONTRIBUTORS.md)에 정리했다. `prompts\combined_refusal_test.txt`의 기준 해시는 `aabcea089c72588a259d882d7117f372fcdda2278982bb8c357ca1c649c090e5`다.

## 3. 모델 폴더

[Gemma 4 31B IT](https://huggingface.co/google/gemma-4-31B-it) 이용 조건을 확인하고 원본 BF16 모델 폴더의 **내용**을 `models` 바로 아래에 둔다. 이 저장소에는 모델, 토크나이저, 이전 Trial의 가중치가 없다. `models\config.json`이 한 단계 더 안쪽에 있으면 TUI에 안내가 계속 표시된다.

```text
LORA-HERETIC\
  Heretic_TUI.bat
  config.layerwise.toml
  .venv\Scripts\python.exe
  models\
    .gitkeep
    config.json
    generation_config.json
    model.safetensors.index.json
    model-00001-of-00002.safetensors
    model-00002-of-00002.safetensors
    tokenizer.json
    tokenizer_config.json
    chat_template.jinja
    processor_config.json
  output\
    .gitkeep
  prompts\
    combined_refusal_test.txt
```

두 기본 폴더의 빈 `.gitkeep`은 폴더를 Git에 포함하기 위한 파일이다. 그대로 두어도 `output\`에 첫 결과를 저장할 수 있다. 이전 결과가 있다면 새 하위 폴더를 선택한다. 기본 폴더가 없으면 실행기가 다시 만든다.

원본과 같은 토크나이저, 채팅 템플릿, 프로세서 설정을 함께 유지한다. 5번 탭의 양자화 경로는 60개 디코더 층과 BF16 텍스트 텐서 832개를 검사한다. 임의의 31B 모델이나 LoRA 어댑터만 둔 폴더는 이 형식과 호환되지 않는다.

## 4. 웹 채팅과 TUI

웹 기능을 쓰려면 최초 한 번 서버를 빌드한다. Java 코드를 변경했을 때도 같은 명령을 실행한다.

```powershell
gradle.bat -p .\trial-chat bootJar
.\Heretic_TUI.bat
```

설치 후에는 **파일 탐색기에서 프로젝트 폴더의 `Heretic_TUI.bat`을 더블클릭**해도 같은 화면이 열린다. 새 설치는 Trial 기록이 비어 있다. `1 개요`에서 `Start 새 탐색`을 고르거나 `5 양자화`에서 원본을 선택해 GGUF를 만들 수 있다. 기존 기록을 불러올 때는 `Resume 이어하기`를 고른다.

`trial-chat\build\libs\trial-chat-gguf.jar`가 생성되면 `6 서빙`에서 서버를 시작할 수 있다. 기본 주소는 [127.0.0.1:18761](http://127.0.0.1:18761/)이다.

기존 방식의 `Start_Heretic.bat`을 사용할 때만 `config.cpu-gpu.toml`을 검토한 뒤 `config.toml`로 별도 복사한다. 기본 TUI는 `config.layerwise.toml`을 사용한다.

## 5. 장치 선택과 선택 기능

`nvidia-smi.exe -L`로 GPU 목록을 확인한다. 지원되는 RTX가 여러 대이면 기본으로 VRAM이 가장 큰 장치를 고른다. 특정 GPU를 원하면 TUI를 시작할 PowerShell 창에서 `$env:HERETIC_PREFERRED_GPU`에 전체 GPU UUID를 지정한다. `$env:HERETIC_EXCLUDED_GPU`로 특정 장치 하나를 제외할 수 있다. `CUDA_VISIBLE_DEVICES`에 지정한 단일 GPU UUID가 우선한다. 실제 연산 가능 여부는 GPU, 드라이버와 PyTorch 빌드에도 의존한다.

네이티브 모듈은 소스로 제공한다. 2단계에서 준비한 원본 압축 파일을 검증하고 `trial-chat\build`에 빌드용 소스를 구성한다. 사용하려는 기능에 해당하는 명령만 실행한다.

| 기능 | 프로젝트 루트에서 실행할 명령 |
| --- | --- |
| 공유 임베딩을 가진 저장용 NVFP4 GGUF 로더 | `.\trial-chat\native\build-tied.cmd` |
| Blackwell SM 12.0의 NVFP4 KV | `.\trial-chat\native\build-kv.cmd` |
| 이전 아키텍처용 NVFP4 KV | `.\trial-chat\native\build-kv.cmd legacy` |
| IQ2_S·IQ3_S의 Blackwell FP4 프리필 | `.\trial-chat\native\build-kv.cmd iq-fp4` |

결과물은 `trial-chat\native\bin`에서 읽는다. NVFP4 **가중치**, NVFP4 **KV 캐시**, FP4 **연산 입력**은 각각 선택 조건이 다르다. Blackwell에서 CUDA 12.8 이상 13.0 미만 드라이버로 실행할 때도 자체 KV 모듈이 필요하다. 해당 GPU에서 표준 CUDA 13 경로와 Q8 KV를 사용하면 별도 KV 모듈 없이 시작할 수 있다.

## 공간과 문제 해결

- 원본 BF16은 약 58.25 GiB다. NVFP4로 탐색한 Trial을 저장하면 BF16과 NVFP4 병합본에 약 74.4 GiB가 더 필요하다. 평가용 임시 GGUF까지 같은 드라이브에 두면 저장 중 추가 공간은 약 93.1 GiB다. 이후 IQ2_S 최초 양자화에는 보정 캐시와 후보 파일에 약 46 GiB가 더 필요하며 고품질 모드의 임시 파일은 별도다.
- Qwen4 BF16의 VRAM 목표는 97.5%이며 메모리가 부족할 때마다 95%, 90%, 85% 순으로 낮춘다. 다른 레이어별 모델의 VRAM 목표와 모든 모델의 RAM 목표는 90%에서 85%로 낮춘다. 처리 중인 레이어와 필수 버퍼를 담을 공간은 여전히 필요하다.
- 웹 연결 문제는 `trial-chat\build\server.log`와 `worker.log`에서 확인한다. 공개 이슈를 작성하기 전에 사용자 경로, 토큰과 대화 내용을 제거한다.
- [전체 사용 설명서](guide-ko.md)에서 추가 탐색, 경로 이동, 저장, 각종 오류의 확인 절차를 볼 수 있다.
