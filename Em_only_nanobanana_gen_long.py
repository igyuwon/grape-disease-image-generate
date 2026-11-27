#!/usr/bin/env python3
"""
마그네슘결핍증 포도밭 이미지 생성 스크립트
- 초기(early) / 말기(late) 순차 생성
- 저고도 드론 스카우팅 시점 강제
- 2K 생성 → 2048×1365 다운스케일 저장
- JPEG quality=90, subsampling=2, optimize=True
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import time
from io import BytesIO
from itertools import product
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from google import genai
from google.genai import types
from PIL import Image as PILImage

# ============================================================
# Configuration
# ============================================================
MODEL_NAME = "gemini-3.1-flash-image-preview"
NUM_IMAGES_PER_STAGE = 1500
STAGES: List[str] = ["early", "late"]

DISEASE_NAME = "Erineum_mite"

OUTPUT_ROOT = Path(
    "/mnt/nas1/Datasets_modified/grape_image_generate/nanobanana/pest_image/Erineum_mite/Em_only_prompt_v2"
)

IMAGE_ASPECT_RATIO = "3:2"
IMAGE_SIZE = "2K"
TARGET_SIZE = (2048, 1365)       # 저장 시 다운스케일 크기 (None이면 원본 그대로)
RESPONSE_MODALITIES = ["Image"]

OVERWRITE = False
SEED = 80
MAX_RETRIES = 5
BASE_RETRY_WAIT_SEC = 3
SUCCESS_WAIT_SEC = 0.5
JPEG_QUALITY = 90

# 런타임에 스테이지 루프에서 갱신
STAGE: str = STAGES[0]
OUTPUT_DIR: Path = OUTPUT_ROOT / STAGE / "text_only_results"

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

# ============================================================
# Stage-specific symptom blocks
# ============================================================
SYMPTOM_BLOCKS: Dict[str, Dict[str, str]] = {
    "early": {
        "target": (
            "Show very mild, earliest-stage grape erineum mite (Colomerus vitis) symptoms on only a small number "
            "of visible grape leaves, preferring mature mid-canopy and basal leaves over young shoot-tip leaves. "
            "The infestation must look like the very first traces of damage that a scout would notice only on close "
            "inspection. The vast majority of leaves in the frame must remain completely healthy and unaffected, "
            "and even among affected leaves the damage must be sparse and easy to overlook at first glance."
        ),
        "appearance": (
            "The symptom must appear as a purely geometric surface deformation: a very small number of tiny, "
            "shallow, tissue-integrated micro-blisters that rise upward from the upper leaf surface as part of "
            "the leaf tissue itself, resembling a few isolated millet-grain-like bumps. "
            "Each blister should occupy roughly 2% to 3% of the visible leaf width, with very low height and "
            "soft rounded contours, reading as faint puckering rather than discrete nodules. "
            "On distant or out-of-focus leaves, the blistering must be essentially imperceptible.\n\n"
            "Scatter the blisters as individual bumps and very small loose groups spread thinly across much of the "
            "interveinal tissue of the leaf, rather than concentrating them into one or two patches. The blisters "
            "should appear sparsely DISPERSED — separated from one another by smooth healthy tissue — across both "
            "the inner and outer halves of the leaf, while still leaving the overall density low so the leaf reads "
            "as mostly healthy. Avoid clumping the symptom into a single localized cluster or corner of the leaf. The blisters must sit only in the interveinal panels "
            "between veins; the primary and secondary veins themselves and the narrow strip of tissue immediately "
            "along each vein must remain visibly smooth and untouched. The total affected area should cover only "
            "roughly 3% to 5% of each affected leaf, leaving the leaf overwhelmingly healthy in appearance.\n\n"
            "The blistered tissue must be exactly the same green color as the surrounding healthy leaf tissue. "
            "Do not shift hue, desaturate, lighten, or darken the affected region, and do not introduce yellow, "
            "yellow-green, pale, brown, tan, gray, or whitish tones. The blisters should be visible only through "
            "the subtle shading, highlights, and shadows produced by the raised micro-relief under the existing "
            "scene lighting.\n\n"
            "If the underside of a leaf is incidentally visible, render a tiny felt-like erineum patch directly "
            "beneath a few blistered zones, with its color matched to the surrounding underside tone. "
            "Do not create pea-sized, bead-like, droplet-like, or grape-like protrusions, or any detached 3D objects. "
            "Do not cover the leaf with a dense or continuous field of bumps. Do not place blistering directly on "
            "the primary or secondary veins, on the narrow tissue immediately along the veins, or uniformly across "
            "the whole leaf."
        ),
    },
    "late": {
        "target": (
            "Show advanced, late-stage grape erineum mite (Colomerus vitis) symptoms on a small subset of "
            "mature leaves, primarily older basal and mid-canopy leaves. Keep younger shoot-tip leaves and "
            "the majority of other leaves natural and completely unaffected. Distribute affected leaves "
            "across the leaf sizes present in the frame, not only the largest or closest ones. "
            "Only a limited number of clearly visible leaves should show symptoms, and even on those leaves "
            "the symptoms must remain partial — never covering the entire leaf."
        ),
        "appearance": (
            "The symptom must appear as a purely geometric surface deformation: small, shallow, "
            "tissue-integrated blister galls that rise upward from the upper leaf surface as part of the "
            "leaf tissue itself, resembling fine millet-grain-like bumps scattered across the interveinal "
            "tissue. Each individual blister must occupy roughly 1% to 2% of the visible leaf width and "
            "must never look like a pea, bead, marble, droplet, or attached ball. On distant or blurry "
            "leaves, the blistering must remain subtle and easily overlooked.\n\n"
            "Coverage and distribution are critical. On each affected leaf, the blistering must cover only "
            "about 5% to 10% of the leaf surface in total — the remaining 80% or more of the leaf must "
            "stay visibly smooth, healthy, and unaffected. Spread the blisters broadly across the interveinal tissue of the leaf — covering both the inner and "
            "outer halves — as a thin, sparse, irregular scattering rather than one or two dense patches. The "
            "density may vary naturally across the leaf, with some areas slightly more populated than others, but "
            "the symptom must read as DISPERSED over a wide portion of the leaf, not clumped into a single localized "
            "cluster or corner. The blisters must sit only in the interveinal panels between "
            "veins; the primary and secondary veins themselves and the narrow strip of tissue immediately "
            "along each vein must remain visibly smooth and untouched, so the vein network reads as a "
            "clean green skeleton.\n\n"
            "The blistered tissue must be exactly the same green color as the surrounding healthy leaf "
            "tissue. Do not shift hue, desaturate, lighten, or darken the affected region, and do not "
            "introduce yellow, yellow-green, pale, brown, tan, gray, or whitish tones. The blisters should "
            "be visible only through the subtle shading, highlights, and shadows produced by the raised "
            "relief under the existing scene lighting. Do not introduce curling, wilting, or necrosis.\n\n"
            "If the underside of a leaf is incidentally visible, render small felt-like erineum patches "
            "directly beneath the blistered zones, with their color matched to the surrounding underside "
            "tone. Do not add felt, fuzz, mildew, or powdery residue on the upper surface. Do not create "
            "oversized galls, large spherical bumps, grape-like nodules, bead-like or droplet-like "
            "protrusions, or any detached 3D objects. Do not place blistering directly on the primary or "
            "secondary veins, on the narrow tissue immediately along the veins, or uniformly across the "
            "whole leaf. Do not let the symptoms cover more than 20% of any single leaf."
        ),
    },
}

# ============================================================
# Prompt engineering blocks
# ============================================================
MASTER_PROMPT_TEMPLATE = """
Generate exactly one photorealistic image captured by low-flying scouting drone inspecting a single grapevine row in a real outdoor vineyard, looking obliquely down at the vine and the ground beside it.

Scene type:
The image must look like an authentic real-world vineyard scouting photo: slightly imperfect, with natural summer haze, occasional mild overexposure, soft focus in places, and a faintly washed-out color cast — NOT a clean studio render and NOT poster art. The camera looks down and across at a moderate oblique angle so that both the lower part of the vine canopy AND the weedy inter-row ground are visible together. It must NOT be a high-altitude field overview, an orthomosaic, a map tile, or a long corridor of rows receding to a vanishing point. The horizon and the open sky must NOT be visible.

Framing:
The vine canopy occupies roughly the upper third to upper half of the frame (sometimes only along one side or corner), while the inter-row ground — tall weeds, clover, plantain, dry grass, straw mulch, and patches of bare soil — fills a large portion of the lower and middle frame. In some samples the ground may dominate the frame with the vine only entering from one edge. Trellis structure must be clearly present: thick weathered wooden posts, multiple thin metal trellis wires crossing the frame diagonally, and occasional turnbuckles, chains, or wire clips. Green or developing grape clusters may hang naturally in the canopy.

Leaf scale distribution:
Leaves must appear SMALL to MEDIUM in the frame, as seen from a couple of meters away looking down — many leaves visible at once, none hand-sized, NO single hero leaf. A natural mix of leaf sizes from canopy depth is expected. Include a natural range of leaf color: deep mature green leaves, lighter yellow-green shoot-tip leaves, and a few naturally senescing or sun-scorched brown leaves at the canopy base. Do NOT render a tight carpet of uniform foreground leaves, and do NOT zoom into one leaf.

Symptom target:
{symptom_target}

Leaf orientation diversity:
Apply symptoms across naturally varied leaf orientations already present in the canopy. Include some affected leaves that are front-facing, some oblique, some tilted, some partially horizontal or lying, some drooping, and some side-turned. Do not make all symptomatic leaves face the camera directly.

Lighting diversity:
Apply symptoms across varied illumination within the same scene: bright direct summer sun, dappled light through the canopy, soft shadow, and occasional slightly blown-out highlights. Do not place all symptoms only on evenly lit leaves, and let the overall exposure feel like a real field photo rather than perfectly balanced.

Symptom appearance:
{symptom_appearance}

Symptom scale realism:
Each erineum-mite symptom must read as a SMALL localized patch occupying only part of a single small-to-medium leaf — comparable in size to a small region within one leaf, never spanning multiple leaves and never large enough to dominate the leaf. On smaller or partially occluded or shaded leaves, the symptom must remain small, soft, and resolution-consistent with that leaf. Do not enlarge, sharpen, brighten, or exaggerate symptoms for visibility. The affected region must read as an internal tissue surface deformation, not as a painted overlay.

Texture and realism:
Every affected region must inherit the exact local blur, focus, compression, lighting, shadows, haze, and texture of the leaf surface where it appears. No affected region should be sharper, cleaner, more saturated, more contrasty, or more graphic than the nearby leaf tissue. The symptom must look biological and agriculturally realistic, not like glare, washed-out sunlight, overexposure, gray desaturation, or a flat painted overlay. The final image must feel like a real imperfect drone scouting capture from a vineyard, not CGI and not synthetic poster art.

Camera and composition:
{view_block}

Distance emphasis for this sample:
{distance_block}

Leaf pose emphasis for this sample:
{pose_block}

Lighting emphasis for this sample:
{lighting_block}

Avoid:
Do not generate a high-altitude field overview, a landscape shot of the full vineyard, a visible horizon, an open sky, a long corridor of rows receding to a vanishing point, an orthomosaic or map-like top-down tile, a tight close-up crop, a centered hero leaf, hand-sized foreground leaves filling the frame, a clean studio-balanced exposure, a white background, or a front-facing textbook plate.
Do not use neon, fluorescent, or highly saturated yellow. Do not make any leaf completely solid yellow or uniformly tinted. Do not recolor entire leaves flat.
Do not add necrosis, red or purple pigmentation, edge burn, leaf spots, mildew, rust, powdery residue, white fungal growth, holes, insect chewing, curling, tearing, wilting, labels, arrows, masks, text, or collage artifacts. (Naturally senescing brown basal leaves are acceptable as background context but must NOT be treated as the erineum symptom.)

Output:
Return exactly one clean photorealistic image with no annotations.
""".strip()

# ============================================================
# View / Distance / Pose / Lighting variants
# ============================================================
VIEW_VARIANTS: Dict[str, str] = {
    "topdown": (
        "Oblique downward drone angle, a couple of meters above and beside ONE vine row, tilted steeply "
        "downward so the weedy inter-row ground fills much of the frame and the vine canopy occupies the "
        "upper portion or one side. Trellis wires cross the frame. No horizon, no sky, no receding rows."
    ),
    "oblique_row": (
        "Oblique drone angle looking down and across ONE vine row, with a thick wooden trellis post and "
        "several diagonal metal wires clearly visible. The vine canopy sits in the upper half and the "
        "grassy weedy ground in the lower half. Only a short segment of the row appears. No horizon, no sky."
    ),
    "diagonal_pass": (
        "Diagonal oblique framing of ONE vine row from a couple of meters out, with trellis wires running "
        "diagonally across the frame and a natural mix of canopy above and weedy ground below. Many "
        "small-to-medium leaves visible. No horizon, no sky, no long vanishing row lines."
    ),
}

DISTANCE_VARIANTS: Dict[str, str] = {
    "balanced_scale": (
        "Show many small-to-medium leaves at once across the canopy and balance symptomatic leaves among "
        "them. All leaves belong to the same nearby row, not a distant field. No hero leaf."
    ),
    "small_leaf_bias": (
        "Favor placing symptoms on smaller shoot-tip and mid-size leaves scattered through the canopy "
        "rather than on the largest leaves. Keep all leaves small-to-medium in the frame. No hero leaf."
    ),
    "mixed_scale_strong": (
        "Place symptoms on leaves at clearly different depths within the SAME nearby row — some nearer, "
        "some deeper in the canopy, some small shoot-tip leaves — while keeping every leaf small-to-medium "
        "in the frame and showing substantial weedy ground. Do NOT use a receding field of distant rows."
    ),
}

POSE_VARIANTS: Dict[str, str] = {
    "balanced_pose": (
        "Balance symptomatic leaves across front-facing, oblique, tilted, drooping, and partially horizontal leaf surfaces already visible in the canopy."
    ),
    "nonfrontal_bias": (
        "Slightly favor oblique, side-turned, drooping, and partially horizontal or lying leaves over perfectly front-facing leaves."
    ),
    "angled_mix": (
        "Ensure that a noticeable portion of symptomatic leaves are not front-facing; use angled, tilted, and lying leaf surfaces whenever naturally visible."
    ),
}

LIGHTING_VARIANTS: Dict[str, str] = {
    "balanced_light": (
        "Balance symptomatic leaves across direct sunlight, partial shade, and deeper shadow already present within the same scene."
    ),
    "shade_bias": (
        "Slightly favor shaded and mixed-light leaves so the disease does not appear only on bright sunlit foliage."
    ),
    "sunshade_mix": (
        "Ensure a visible mix of symptoms under direct sun, dappled shade, and soft shadow, without changing the natural vineyard lighting."
    ),
}


# ============================================================
# Prompt builder
# ============================================================
def build_prompt(
    *,
    view_tag: str,
    distance_tag: str,
    pose_tag: str,
    lighting_tag: str,
) -> str:
    stage_blocks = SYMPTOM_BLOCKS[STAGE]
    return MASTER_PROMPT_TEMPLATE.format(
        symptom_target=stage_blocks["target"],
        symptom_appearance=stage_blocks["appearance"],
        view_block=VIEW_VARIANTS[view_tag],
        distance_block=DISTANCE_VARIANTS[distance_tag],
        pose_block=POSE_VARIANTS[pose_tag],
        lighting_block=LIGHTING_VARIANTS[lighting_tag],
    )


def build_job_plan(num_images: int, seed: int) -> List[Tuple[str, str, str, str]]:
    combos = list(
        product(VIEW_VARIANTS, DISTANCE_VARIANTS, POSE_VARIANTS, LIGHTING_VARIANTS)
    )
    rng = random.Random(seed)
    rng.shuffle(combos)

    jobs: List[Tuple[str, str, str, str]] = []
    for idx in range(num_images):
        jobs.append(combos[idx % len(combos)])
    return jobs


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
def generate_one(prompt: str):
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=[prompt],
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


def prompt_sha1(prompt: str) -> str:
    return hashlib.sha1(prompt.encode("utf-8")).hexdigest()


def make_filename(
    index_1based: int,
    view_tag: str,
    distance_tag: str,
    pose_tag: str,
    lighting_tag: str,
) -> str:
    return (
        f"{DISEASE_NAME}_{STAGE}_{index_1based:05d}_"
        f"{view_tag}_{distance_tag}_{pose_tag}_{lighting_tag}.jpg"
    )


def process_one(
    index_1based: int,
    total: int,
    job: Tuple[str, str, str, str],
) -> dict:
    view_tag, distance_tag, pose_tag, lighting_tag = job
    prompt = build_prompt(
        view_tag=view_tag,
        distance_tag=distance_tag,
        pose_tag=pose_tag,
        lighting_tag=lighting_tag,
    )
    filename = make_filename(index_1based, view_tag, distance_tag, pose_tag, lighting_tag)
    out_file = OUTPUT_DIR / filename

    if out_file.exists() and not OVERWRITE:
        print(f"[{index_1based}/{total}] 건너뜀(이미 존재): {out_file.name}")
        return {
            "status": "skipped",
            "filename": filename,
            "view_tag": view_tag,
            "distance_tag": distance_tag,
            "pose_tag": pose_tag,
            "lighting_tag": lighting_tag,
            "prompt_sha1": prompt_sha1(prompt),
            "error": "",
        }

    last_error = ""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            result_img = generate_one(prompt)
            save_as_jpg(result_img, out_file)
            print(
                f"[{index_1based}/{total}] 저장 완료: {out_file.name} "
                f"(view={view_tag}, dist={distance_tag}, pose={pose_tag}, light={lighting_tag})"
            )
            if SUCCESS_WAIT_SEC > 0:
                time.sleep(SUCCESS_WAIT_SEC)
            return {
                "status": "saved",
                "filename": filename,
                "view_tag": view_tag,
                "distance_tag": distance_tag,
                "pose_tag": pose_tag,
                "lighting_tag": lighting_tag,
                "prompt_sha1": prompt_sha1(prompt),
                "error": "",
            }
        except Exception as e:
            last_error = str(e)
            wait_sec = BASE_RETRY_WAIT_SEC * attempt
            print(
                f"[{index_1based}/{total}] 실패 {attempt}/{MAX_RETRIES}: "
                f"{filename} -> {e}"
            )
            if attempt < MAX_RETRIES:
                time.sleep(wait_sec)

    return {
        "status": "failed",
        "filename": filename,
        "view_tag": view_tag,
        "distance_tag": distance_tag,
        "pose_tag": pose_tag,
        "lighting_tag": lighting_tag,
        "prompt_sha1": prompt_sha1(prompt),
        "error": last_error,
    }


# ============================================================
# Manifest writers
# ============================================================
def write_prompt_catalog(job_plan: Sequence[Tuple[str, str, str, str]]) -> Path:
    catalog_file = OUTPUT_DIR / "prompt_catalog.csv"
    with catalog_file.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "index_1based",
            "filename",
            "view_tag",
            "distance_tag",
            "pose_tag",
            "lighting_tag",
            "prompt_sha1",
            "prompt",
        ])
        for idx, (view_tag, distance_tag, pose_tag, lighting_tag) in enumerate(
            job_plan, start=1
        ):
            prompt = build_prompt(
                view_tag=view_tag,
                distance_tag=distance_tag,
                pose_tag=pose_tag,
                lighting_tag=lighting_tag,
            )
            filename = make_filename(idx, view_tag, distance_tag, pose_tag, lighting_tag)
            writer.writerow([
                idx,
                filename,
                view_tag,
                distance_tag,
                pose_tag,
                lighting_tag,
                prompt_sha1(prompt),
                prompt,
            ])
    return catalog_file


def write_failed_items(rows: Iterable[dict]) -> Path | None:
    failed_rows = [row for row in rows if row["status"] == "failed"]
    if not failed_rows:
        return None
    failed_csv = OUTPUT_DIR / "failed_items.csv"
    with failed_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "filename",
            "view_tag",
            "distance_tag",
            "pose_tag",
            "lighting_tag",
            "prompt_sha1",
            "error",
        ])
        for row in failed_rows:
            writer.writerow([
                row["filename"],
                row["view_tag"],
                row["distance_tag"],
                row["pose_tag"],
                row["lighting_tag"],
                row["prompt_sha1"],
                row["error"],
            ])
    return failed_csv


# ============================================================
# Main
# ============================================================
def main() -> None:
    global STAGE, OUTPUT_DIR

    print(f"모델: {MODEL_NAME}")
    print(f"출력 루트: {OUTPUT_ROOT}")
    print(f"단계 순서: {STAGES} (각 {NUM_IMAGES_PER_STAGE}장)")
    print(f"aspect_ratio={IMAGE_ASPECT_RATIO}, image_size={IMAGE_SIZE}")
    print(f"target_size={TARGET_SIZE}, jpeg_quality={JPEG_QUALITY}")
    print(f"OVERWRITE={OVERWRITE}, SEED={SEED}")

    grand_saved = 0
    grand_skipped = 0
    grand_failed = 0

    for stage in STAGES:
        STAGE = stage
        OUTPUT_DIR = OUTPUT_ROOT / stage / "text_only_results"
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        print(f"\n{'=' * 50}")
        print(f" STAGE = {stage}")
        print(f"{'=' * 50}")
        print(f"출력 폴더: {OUTPUT_DIR}")

        # stage별로 다른 셔플 (동일한 조합이지만 순서가 다름)
        stage_seed = SEED + (0 if stage == "early" else 1)
        job_plan = build_job_plan(NUM_IMAGES_PER_STAGE, stage_seed)

        catalog_file = write_prompt_catalog(job_plan)
        print(f"prompt catalog: {catalog_file}")

        results: List[dict] = []
        saved = skipped = failed = 0
        total = len(job_plan)

        for idx, job in enumerate(job_plan, start=1):
            result = process_one(idx, total, job)
            results.append(result)
            if result["status"] == "saved":
                saved += 1
            elif result["status"] == "skipped":
                skipped += 1
            else:
                failed += 1

        failed_csv = write_failed_items(results)
        if failed_csv is not None:
            print(f"[{stage}] 실패 목록 저장: {failed_csv}")

        print(f"\n--- [{stage}] 완료 ---")
        print(f"성공: {saved}")
        print(f"건너뜀: {skipped}")
        print(f"실패: {failed}")

        grand_saved += saved
        grand_skipped += skipped
        grand_failed += failed

    print(f"\n{'=' * 50}")
    print(" 전체 완료")
    print(f"{'=' * 50}")
    print(f"총 성공: {grand_saved}")
    print(f"총 건너뜀: {grand_skipped}")
    print(f"총 실패: {grand_failed}")


if __name__ == "__main__":
    main()