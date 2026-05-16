# Anime Character Similarity GUI

Windows 기준의 Python GUI 도구입니다. 기준 캐릭터 이미지 1장과 생성 이미지 여러 장을 OpenCLIP 이미지 임베딩으로 비교하고, cosine similarity 기반 score를 0~100으로 표시합니다.

## 기능

- OpenCLIP 기반 이미지 임베딩
- cosine similarity 계산
- 얼굴 영역 우선 비교
- anime style 이미지 대응용 upper-center face fallback crop
- Tkinter GUI
- 이미지/폴더 드래그 앤 드롭
- 유사도 높은 순 정렬
- 결과 썸네일 표시
- score 0~100 출력
- 기준 이미지와 비교 이미지별 수동 얼굴 영역 지정

## 설치 및 실행

Windows PowerShell 또는 명령 프롬프트에서:

```bat
run_windows.bat
```

직접 실행하려면:

```bat
py -3 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python app.py
```

CPU 전용 PyTorch가 필요하면 PyTorch 설치를 먼저 이렇게 바꿔도 됩니다.

```bat
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

## CUDA 사용

`Device`에서 `cuda`를 쓰려면 NVIDIA GPU와 CUDA 지원 PyTorch가 필요합니다.

현재 설치된 PyTorch가 CPU 전용인지 확인하려면:

```bat
.venv\Scripts\python.exe -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.version.cuda)"
```

`2.x.x+cpu`, `False`, `None`처럼 나오면 CPU 전용 PyTorch입니다. 이 경우 GUI에서는 `auto` 또는 `cpu`를 사용하세요.

NVIDIA GPU로 가속하려면 PyTorch 공식 설치 페이지에서 `Windows`, `Pip`, 원하는 `CUDA` 버전을 선택한 뒤 표시되는 명령어로 `.venv` 안의 PyTorch를 다시 설치하세요.

공식 설치 페이지: https://pytorch.org/get-started/locally/

## 사용법

1. `기준 캐릭터 이미지` 영역에 기준 이미지를 드롭하거나 버튼으로 선택합니다.
2. `생성 이미지들` 영역에 비교할 이미지 또는 폴더를 드롭합니다.
3. 필요하면 `기준 얼굴 지정` 또는 `비교 얼굴 지정` 버튼으로 얼굴 영역을 직접 드래그 지정합니다.
4. 필요하면 Model, Pretrained, Device, Face weight를 드롭다운/슬라이더로 조정합니다.
5. `유사도 계산`을 누릅니다.
6. 결과가 score 높은 순으로 정렬됩니다. 행을 더블클릭하면 원본 이미지가 열립니다.
7. 결과 표의 헤더(`Score`, `Cosine`, `Face`, `Full` 등)를 클릭하면 오름차순/내림차순 정렬을 바꿀 수 있습니다.

## 모델 선택 기준

GUI의 `Model`과 `Pretrained`는 직접 입력하지 않고 드롭다운에서 선택합니다. 모델을 선택하면 사용 가능한 pretrained 가중치 목록만 표시됩니다.

- `ViT-B-32`: 기본 추천. 빠르고 가벼워 CPU나 대량 비교에 무난합니다.
- `ViT-B-16`: B/32보다 조금 더 세밀합니다. 속도와 품질 균형이 좋습니다.
- `ViT-L-14`: 더 큰 모델입니다. 품질은 좋아질 수 있지만 CPU에서는 느리고 VRAM을 더 씁니다.
- `ViT-H/G/bigG` 계열: 대형 모델입니다. 의미 이해력은 강하지만 RTX 3060에서도 VRAM 부담이 큽니다.
- `RN` 계열: ResNet 기반 구형 CLIP입니다. 가볍지만 ViT 계열보다 성능이 낮을 수 있습니다.
- `ConvNeXt`, `EVA`, `SigLIP`, `CoCa` 계열: OpenCLIP에 포함된 다른 구조의 모델입니다. 품질은 좋을 수 있지만 모델별 속도와 메모리 사용량 차이가 큽니다.

Pretrained 기준은 다음처럼 보면 됩니다.

- `laion2b`: 대규모 웹 이미지 기반. 기본값으로 쓰기 좋습니다.
- `openai`: 원본 CLIP 가중치입니다. 안정적인 비교 기준으로 쓸 수 있습니다.
- `datacomp`, `metaclip`, `commonpool`: 비교적 최신/정제 데이터 기반의 범용 가중치입니다.
- `yfcc`, `laion400m`: 구형 또는 더 작은 데이터 기반 가중치입니다.

## 수동 얼굴 영역 지정

`기준 얼굴 지정`은 기준 이미지의 얼굴 crop을 직접 지정합니다.

`비교 얼굴 지정`은 선택된 비교 이미지의 얼굴 crop을 직접 지정합니다. 비교 이미지가 여러 장이면 선택된 이미지부터 시작하고, 선택된 이미지가 없으면 첫 번째 이미지부터 시작합니다.

얼굴 영역 지정 창에서 `저장`은 현재 이미지만 저장하고 닫습니다. `다음 이미지`는 현재 얼굴 영역을 저장한 뒤 다음 비교 이미지로 넘어갑니다. `취소`는 더 진행하지 않고 닫습니다.

수동으로 지정한 얼굴 영역은 자동 얼굴 검출보다 우선 사용됩니다. 얼굴 영역 지정 창에서 `자동 검출 사용`을 누르면 해당 이미지의 수동 지정이 해제되고 기존 자동 검출/fallback 방식으로 돌아갑니다.

수동 crop은 원본 이미지 픽셀 좌표로 저장됩니다. 선택 영역이 가로/세로로 긴 경우 OpenCLIP 전처리에서 얼굴이 잘리지 않도록 정사각형으로 패딩한 뒤 face 임베딩을 계산합니다.

## 점수 계산

각 이미지는 두 가지 임베딩으로 비교합니다.

- 얼굴 우선 crop 임베딩
- 전체 이미지 임베딩

기본값은 얼굴 70%, 전체 이미지 30% 가중 평균입니다.

```text
combined_cosine = 0.70 * face_cosine + 0.30 * full_cosine
score = clamp((combined_cosine + 1) * 50, 0, 100)
```

OpenCV 얼굴 검출이 성공하면 가장 큰 얼굴 주변을 확장 crop합니다. 실패하면 anime 캐릭터 이미지에서 얼굴이 자주 위치하는 상단 중앙 영역을 fallback crop으로 사용합니다.

이미지별 수동 얼굴 영역이 저장되어 있으면 위 자동 검출 단계는 건너뛰고 수동 영역을 바로 사용합니다.

## 기본 OpenCLIP 모델

기본값:

```text
model: ViT-B-32
pretrained: laion2b_s34b_b79k
```

더 무거운 모델을 쓰고 싶으면 GUI에서 예를 들어 `ViT-L-14`, `laion2b_s32b_b82k`처럼 바꿀 수 있습니다. 첫 실행 시 모델 가중치를 내려받기 때문에 시간이 걸릴 수 있습니다.
