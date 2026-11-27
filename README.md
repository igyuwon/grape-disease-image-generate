# 포도 병해충 이미지 생성 (Grape Disease Image Generate)

포도 병해충 탐지 모델을 학습시킬 병해 이미지가 부족해서, 부족한 클래스의 학습 이미지를 만들어 내는 프로젝트.
드론으로 찍은 포도밭 사진과 비슷한 장면에 병해 증상이 들어간 이미지를 생성하고, 생성한 이미지에 YOLO 라벨을 자동으로 붙인다.

대상 병해는 포도나무혹응애(Erineum mite, *Colomerus vitis*), 회색곰팡이병(Gray mold, *Botrytis cinerea*), 마그네슘 결핍(Magnesium deficiency)이다.

## 생성 방식

네 가지 방식을 시도했고, 방식마다 스크립트가 따로 있다.

| 방식 | 스크립트 | 내용 |
|---|---|---|
| 텍스트 → 이미지 (Gemini) | `Em_only_nanobanana_gen.py`, `Em_only_nanobanana_gen_long.py`, `Gm_only_nanobanana_gen.py`, `Mg_only_nanobanana_gen.py` | 프롬프트만으로 병해가 있는 포도밭 장면을 생성 |
| 텍스트 → 이미지 (FLUX) | `flux.py` | 위 혹응애 생성을 FLUX.1-dev(diffusers)로 옮긴 버전 |
| 이미지 편집 (Gemini) | `gen_img_nano_api.py`, `generate_both_prompts.py` | 실제 드론 사진을 입력으로 주고 증상만 입힘 |
| 복사-붙여넣기 합성 | `grape_disease_generate/` | 병해 사진에서 배경을 지운 패치를 드론 사진의 지정 위치에 합성 |

### 텍스트 → 이미지 (Gemini)

`gemini-3.1-flash-image-preview` 모델로 초기(early)·말기(late) 단계를 차례로 생성한다.
2K로 생성한 뒤 2048×1365로 줄여 JPEG(quality 90)로 저장해 DJI 드론 원본과 규격을 맞춘다.
프롬프트는 단계별 증상 묘사에 시점·거리·자세·조명 변형을 조합해 만들고, 저고도 드론 스카우팅 시점을 강제한다.
출력 폴더에는 이미지와 함께 `prompt_catalog.csv`(이미지별 프롬프트), `failed_items.csv`(실패 목록)가 남는다.

| 스크립트 | 병해 | 단계별 장수 | 비고 |
|---|---|---|---|
| `Em_only_nanobanana_gen.py` | 혹응애 | 1500 | 캐노피 위 5~10m 근접 시점, 증상을 잎 바깥쪽 몇 군데에 모음 |
| `Em_only_nanobanana_gen_long.py` | 혹응애 | 1500 | 잎이 작게 보이고 고랑 바닥까지 담기는 넓은 구도, 증상을 잎 전체에 성기게 흩음 |
| `Gm_only_nanobanana_gen.py` | 회색곰팡이병 | 1500 | 청포도만 허용, 포도알 단위 증상 |
| `Mg_only_nanobanana_gen.py` | 마그네슘 결핍 | 1000 | 엽맥 사이 황화 |

### 텍스트 → 이미지 (FLUX)

`flux.py`는 `black-forest-labs/FLUX.1-dev`로 혹응애 이미지를 2048×1365로 바로 생성한다.
RTX 3090 24GB 기준 bfloat16 설정이며, 메모리가 부족하면 `ENABLE_CPU_OFFLOAD = True`로 바꾼다.

### 이미지 편집 (Gemini)

- `gen_img_nano_api.py`: 입력 폴더의 이미지를 차례로 돌려 가며 마그네슘 결핍 증상을 입힌다 (초기 1000장, 말기 750장).
- `generate_both_prompts.py`: 입력 이미지마다 회색곰팡이병 초기·말기 프롬프트 두 개를 모두 적용한다.
  기존 포도알 위에만 증상을 입히고 새 포도송이를 만들지 않도록 지시한다.

### 복사-붙여넣기 합성 (`grape_disease_generate/`)

1. `erase_background.py`: 병해 사진의 배경을 BiRefNet(`ZhengPeng7/BiRefNet`)으로 지워 RGBA PNG 패치로 저장한다.
2. `grape_augment.py`: 배경 이미지와 같은 이름의 bbox JSON(0~1 정규화 좌표)을 읽어, 지정된 위치에 패치를 크기·각도를 바꿔 합성한다.
   배경의 밝기·색조·선명도에 패치를 맞추고 모션 블러·노이즈·JPEG 열화를 넣는다.
   배경 한 장당 2장, 한 장에 4~6개를 합성하며, bbox를 그린 확인용 이미지는 `<출력 폴더>_bbox`에 저장한다.
3. `sample/vis_bbox.py`: bbox JSON을 이미지 위에 그려 확인한다.

## 자동 라벨링 (`autolabeling/`)

SAM3에 텍스트 프롬프트를 주어 병해 영역을 찾고, YOLO bbox 라벨(txt)과 시각화 이미지를 저장한다.

```bash
python autolabeling/src/main.py \
  --input <이미지 폴더> --output ./yolo_dataset \
  --prompt Magnesium_deficiency='magnesium deficient grape leaf' \
  --copy-images --save-dataset-yaml
```

- `main.py`: 기본 버전. `--prompt 라벨='프롬프트'`를 여러 번 줄 수 있다.
- `main_em.py`: 혹응애용. `--default-prompts`에 혹응애 묘사 프롬프트 여러 개가 들어 있고, 체크포인트 기본 경로가 NAS로 지정돼 있다.
- 신뢰도(`--score-thr`), 최소 면적, 이미지 대비 최대 면적 비율, IoU·포함 비율 기준 중복 제거 옵션이 있다. 전체 옵션은 `--help` 참고.

## 디렉터리 구성

```
Em_only_nanobanana_gen.py        혹응애 생성 (근접 시점)
Em_only_nanobanana_gen_long.py   혹응애 생성 (넓은 구도)
Gm_only_nanobanana_gen.py        회색곰팡이병 생성
Mg_only_nanobanana_gen.py        마그네슘 결핍 생성
flux.py                          혹응애 생성 (FLUX.1-dev)
gen_img_nano_api.py              마그네슘 결핍 이미지 편집
generate_both_prompts.py         회색곰팡이병 이미지 편집 (초기·말기 프롬프트)
grape_disease_generate/
  erase_background.py            병해 사진 배경 제거
  grape_augment.py               배경 + 패치 합성
  original_data/background/      배경 이미지의 bbox JSON (grape: 포도송이 위치, leaves: 잎 위치)
  processed_data/composited/     합성 결과 대표 예시 2장
  sample/                        bbox 예시 이미지, JSON, 시각화 스크립트
autolabeling/
  src/main.py, main_em.py        SAM3 자동 라벨링
  utils/sam3/                    SAM3 (git 서브모듈, facebookresearch/sam3)
```

## 실행 환경

```bash
git clone --recurse-submodules https://github.com/igyuwon/grape-disease-image-generate.git
pip install -e autolabeling/utils/sam3        # 자동 라벨링을 쓸 때만
```

- 생성·편집 (Gemini): `google-genai`, `pillow`
- 생성 (FLUX): `torch`, `diffusers`
- 복사-붙여넣기 합성: `torch`, `torchvision`, `transformers`, `opencv-python`, `numpy`, `pillow` (AVIF 입력은 `pillow-heif`)
- 자동 라벨링: `torch`, `numpy`, `pillow`, `tqdm`, `sam3`

### 환경변수

| 이름 | 용도 |
|---|---|
| `GEMINI_API_KEY` | Gemini 생성·편집 스크립트 |
| `HF_TOKEN` | `flux.py`. FLUX.1-dev가 접근 승인이 필요한 모델이라 토큰이 있어야 한다 |

### 경로

입력·출력 경로는 인자가 아니라 각 스크립트 위쪽의 상수(`INPUT_DIR`, `OUTPUT_ROOT`, `BACKGROUND_DIR` 등)로 지정한다.
작성 당시의 서버·NAS 경로가 그대로 적혀 있으므로 실행 전에 자기 환경에 맞게 고쳐야 한다.

## 데이터

원본 병해 사진, 배경 드론 사진, 배경 제거 패치, 합성·생성 결과 이미지는 저장소에 포함하지 않는다.
Gemini 생성·편집 스크립트의 출력 위치는 NAS(`/mnt/nas1/Datasets_modified/grape_image_generate/`)로 지정돼 있다.
저장소에는 `sample/`의 예시 이미지와 합성 결과 대표 2장, 배경 bbox JSON만 들어 있다.
