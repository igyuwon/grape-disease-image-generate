#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
포도 마그네슘 결핍 증상 합성 이미지 생성 (이미지 입력 + 프롬프트 편집)
- 입력 이미지를 순차 순환하며 편집
- 초기(early) 1000장, 말기(late) 750장 생성
- 2K 생성 → 2048×1365 다운스케일 저장
- JPEG quality=90, subsampling=2, optimize=True (DJI 원본과 동일)
"""

from __future__ import annotations

import os
import time
from io import BytesIO
from pathlib import Path
from typing import Dict, List

from google import genai
from google.genai import types
from PIL import Image as PILImage

# ============================================================
# Configuration
# ============================================================
MODEL_NAME = "gemini-3.1-flash-image-preview"

INPUT_DIR = Path(
    "/mnt/nas3/Datasets_modified/generated_image_for_grape/datasets/"
    "gen_data/magnesium_deficiency/gen_md_early_dates/images"
)

OUTPUT_ROOT = Path(
    "/mnt/nas1/Datasets_modified/grape_image_generate/"
    "nanobanana/pest_image/Magnesium_deficiency/image_origin3"
)

STAGE_COUNTS: Dict[str, int] = {
    "early": 1000,
    "late": 750,
}

STAGE_START_OFFSET: Dict[str, int] = {
    "early": 0,
    "late": 1000,
}

DISEASE_NAME = "mg_deficiency"
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")

IMAGE_ASPECT_RATIO = "3:2"
IMAGE_SIZE = "2K"
TARGET_SIZE = (2048, 1365)       # 저장 시 다운스케일 크기 (None이면 원본 그대로)
RESPONSE_MODALITIES = ["Image"]

OVERWRITE = False
MAX_RETRIES = 5
BASE_RETRY_WAIT_SEC = 3
SUCCESS_WAIT_SEC = 0.5
JPEG_QUALITY = 90

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

# ============================================================
# Stage-specific prompts (이미지 편집용)
# ============================================================
PROMPTS: Dict[str, str] = {
    "early": (
        """
Edit only the grape leaves in the image that will show magnesium deficiency symptoms.
Add mild, early-stage magnesium deficiency symptoms to the affected grape leaves only. Show subtle interveinal chlorosis that begins at the leaf tip and outer leaf margins first. The primary and secondary veins must remain visibly green and structurally readable, while only limited interveinal tissue near the outer edges and tips becomes chlorotic.
Render the chlorotic tissue using a muted yellow-green color centered on hex #8E9D68. Allow only brightness variation within approximately ±20% of this base color, ranging from about #727E53 to #AABC7D. Use this restricted color range only for the chlorotic interveinal tissue.
Keep the yellowing sparse, peripheral, and localized to the outer edge zones of each affected leaf, without spreading into the central interior of the leaf. The symptom should cover only a small portion of each affected leaf, roughly 5% to 15% of the visible leaf area. Keep most of the inner leaf blade green and healthy.
Ensure the chlorosis follows a natural vein-guided pattern along the margins and tip regions rather than appearing as random patches. Preserve small irregular islands and strips of remaining green tissue so the leaf does not appear flat, solid, or uniformly recolored.
The symptom must look biological and agriculturally realistic, not like glare, washed-out sunlight, overexposure, gray desaturation, or a flat painted overlay. Maintain a natural muted chlorotic appearance based on #8E9D68 and avoid neon, fluorescent, or highly saturated yellow
Preserve the original leaf shape, serration, lighting, texture, shadows, camera angle, composition, resolution, and all non-leaf areas exactly as they are. Do not alter the grass, wires, trunk, canopy structure, or background.
Do not add browning, necrosis, red or purple pigmentation, edge burn, spots, mildew, rust, holes, insect damage, curling, tearing, wilting, labels, boxes, arrows, masks, text, or collage. Do not make any leaf completely solid yellow or uniformly tinted.
Output exactly 1 clean edited image with no annotations.
        """
    ),
    "late": (
        """
Edit only selected mature grape leaves in the input image to show severe, late-stage magnesium deficiency symptoms. Apply symptoms primarily to older basal and mid-canopy leaves, while keeping younger leaves and unaffected leaves natural.
Show strong interveinal chlorosis typical of grape magnesium deficiency. Keep the primary and secondary veins visibly green and structurally readable, while broad connected regions of tissue between the veins shift to a muted chlorotic color centered on hex #8E9D68. Allow only brightness variation within approximately ±20% of this base color, ranging from about #727E53 to #AABC7D. Use this restricted color range only for the chlorotic interveinal tissue.
Make the chlorosis extensive and clearly dominant, covering about 5% to 15% of the visible area of each affected leaf. Distribute the discoloration across the central blade and lateral lobes in a natural vein-guided pattern, not only at the tips or margins. Keep the veins greener and slightly darker than the chlorotic tissue, and preserve small irregular islands and strips of remaining green tissue so the leaves do not become flat, solid, or uniformly recolored.
The chlorosis must look biological and agriculturally realistic, not like glare, washed-out sunlight, overexposure, gray desaturation, or a flat painted overlay. Use a natural muted yellow-green / olive chlorotic appearance based on #8E9D68, avoiding neon, fluorescent, or highly saturated yellow.
Preserve the original leaf shape, serration, lighting, texture, shadows, camera angle, composition, resolution, and all non-leaf areas exactly as they are. Do not alter the grass, wires, trunk, canopy structure, or background.
Do not add browning, necrosis, red or purple pigmentation, edge burn, spots, mildew, rust, holes, insect damage, curling, tearing, wilting, labels, boxes, arrows, masks, text, or collage. Do not make any leaf completely solid yellow or uniformly tinted.
Output exactly 1 clean edited image with no annotations.
        """
    ),
}

# ============================================================
# Image response helpers
# ============================================================
def extract_generated_image(response):
    for part in getattr(response, "parts", None) or []:
        try:
            img = part.as_image()
        except Exception:
            img = None
        if img is not None:
            return img

    for candidate in getattr(response, "candidates", None) or []:
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", None) or []:
            try:
                img = part.as_image()
            except Exception:
                img = None
            if img is not None:
                return img

    return None


def extract_text(response) -> str:
    texts: List[str] = []
    for part in getattr(response, "parts", None) or []:
        text = getattr(part, "text", None)
        if text:
            texts.append(text)
    for candidate in getattr(response, "candidates", None) or []:
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", None) or []:
            text = getattr(part, "text", None)
            if text:
                texts.append(text)
    return "\n".join(texts).strip()


def to_pil_image(img_obj) -> PILImage.Image:
    if isinstance(img_obj, PILImage.Image):
        return img_obj
    image_bytes = getattr(img_obj, "image_bytes", None)
    if image_bytes:
        with BytesIO(image_bytes) as bio:
            im = PILImage.open(bio)
            im.load()
        return im
    raise TypeError(
        f"지원하지 않는 이미지 객체 타입입니다: {type(img_obj).__name__}. "
        "google.genai.types.Image 또는 PIL.Image.Image 여야 합니다."
    )


# ============================================================
# Generation and persistence
# ============================================================
def list_input_images(input_dir: Path) -> List[Path]:
    files = sorted(
        p for p in input_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMG_EXTS
    )
    if not files:
        raise FileNotFoundError(f"입력 이미지가 없습니다: {input_dir}")
    return files


def generate_one(prompt: str, src_img: PILImage.Image):
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=[prompt, src_img],
        config=types.GenerateContentConfig(
            response_modalities=RESPONSE_MODALITIES,
            image_config=types.ImageConfig(
                aspect_ratio=IMAGE_ASPECT_RATIO,
                image_size=IMAGE_SIZE,
            ),
        ),
    )
    generated_image = extract_generated_image(response)
    if generated_image is None:
        text_msg = extract_text(response)
        if text_msg:
            raise RuntimeError(
                f"응답에서 이미지가 생성되지 않았습니다. 텍스트 응답: {text_msg}"
            )
        raise RuntimeError("응답에서 이미지가 생성되지 않았습니다.")
    return generated_image


def save_as_jpg(img_obj, out_file: Path) -> None:
    im = to_pil_image(img_obj).convert("RGB")

    # 다운스케일 (2K → 2048×1365)
    if TARGET_SIZE is not None and im.size != TARGET_SIZE:
        im = im.resize(TARGET_SIZE, PILImage.LANCZOS)

    out_file.parent.mkdir(parents=True, exist_ok=True)
    im.save(
        out_file,
        format="JPEG",
        quality=JPEG_QUALITY,
        subsampling=2,       # 4:2:0 (DJI 원본과 동일)
        optimize=True,       # 허프만 최적화 (화질 손실 없이 용량 감소)
    )


def make_filename(stage: str, index_1based: int, src_name: str) -> str:
    return f"{DISEASE_NAME}_{stage}_{index_1based:05d}_{src_name}.jpg"


def process_one(
    stage: str,
    prompt: str,
    index_1based: int,
    total: int,
    src_path: Path,
    out_dir: Path,
) -> str:
    src_name = src_path.stem
    out_file = out_dir / make_filename(stage, index_1based, src_name)

    if out_file.exists() and not OVERWRITE:
        print(f"[{stage}][{index_1based}/{total}] 건너뜀(이미 존재): {out_file.name}")
        return "skipped"

    try:
        src_img = PILImage.open(src_path).convert("RGB")
    except Exception as e:
        print(f"[{stage}][{index_1based}/{total}] 입력 로드 실패({src_path.name}): {e}")
        return "failed"

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            result_img = generate_one(prompt, src_img)
            save_as_jpg(result_img, out_file)
            print(f"[{stage}][{index_1based}/{total}] 저장 완료: {out_file.name}")
            if SUCCESS_WAIT_SEC > 0:
                time.sleep(SUCCESS_WAIT_SEC)
            return "saved"
        except Exception as e:
            wait_sec = BASE_RETRY_WAIT_SEC * attempt
            print(f"[{stage}][{index_1based}/{total}] 실패 {attempt}/{MAX_RETRIES}: "
                  f"{out_file.name} -> {e}")
            if attempt < MAX_RETRIES:
                time.sleep(wait_sec)

    return "failed"


# ============================================================
# Main
# ============================================================
def run_stage(stage: str, count: int, inputs: List[Path]) -> tuple[int, int, int]:
    out_dir = OUTPUT_ROOT / stage
    out_dir.mkdir(parents=True, exist_ok=True)
    prompt = PROMPTS[stage]
    n_in = len(inputs)
    start = STAGE_START_OFFSET[stage]

    print(f"\n{'=' * 50}")
    print(f" STAGE = {stage} ({count}장)")
    print(f"{'=' * 50}")
    print(f"출력 폴더: {out_dir}")
    print(f"시작 인덱스: {start + 1}번째 사진부터")

    saved = skipped = failed = 0
    for idx in range(1, count + 1):
        src_path = inputs[(start + idx - 1) % n_in]
        status = process_one(stage, prompt, idx, count, src_path, out_dir)
        if status == "saved":
            saved += 1
        elif status == "skipped":
            skipped += 1
        else:
            failed += 1

    print(f"\n--- [{stage}] 완료 --- 성공:{saved} 건너뜀:{skipped} 실패:{failed}")
    return saved, skipped, failed


def main() -> None:
    print(f"모델: {MODEL_NAME}")
    print(f"입력 폴더: {INPUT_DIR}")
    print(f"출력 루트: {OUTPUT_ROOT}")
    print(f"단계: {STAGE_COUNTS}")
    print(f"aspect_ratio={IMAGE_ASPECT_RATIO}, image_size={IMAGE_SIZE}")
    print(f"target_size={TARGET_SIZE}, jpeg_quality={JPEG_QUALITY}")
    print(f"OVERWRITE={OVERWRITE}")

    inputs = list_input_images(INPUT_DIR)
    print(f"입력 이미지 {len(inputs)}장 로드 완료")

    grand_saved = grand_skipped = grand_failed = 0
    for stage, count in STAGE_COUNTS.items():
        s, k, f = run_stage(stage, count, inputs)
        grand_saved += s
        grand_skipped += k
        grand_failed += f

    print(f"\n{'=' * 50}")
    print(" 전체 완료")
    print(f"{'=' * 50}")
    print(f"총 성공: {grand_saved}")
    print(f"총 건너뜀: {grand_skipped}")
    print(f"총 실패: {grand_failed}")


if __name__ == "__main__":
    main()