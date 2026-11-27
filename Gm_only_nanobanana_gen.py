#!/usr/bin/env python3
"""
회색곰팡이병(Gray mold, Botrytis cinerea) 포도밭 이미지 생성 스크립트
- 초기(early) / 말기(late) 순차 생성
- 청포도(green/white grapes) 강제, 적포도·흑포도·혼색 송이 차단
- 베리(berry) 단위 증상 (송이 전체 곰팡이화 금지)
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

DISEASE_NAME = "gray_mold"

OUTPUT_ROOT = Path(
    "/mnt/nas1/Datasets_modified/grape_image_generate/"
    "nanobanana/pest_image/Gray_mold"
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
            "Depict early-stage gray mold (Botrytis cinerea) symptoms on only a very limited subset "
            "of the visible green grape berries. Keep nearly all grape berries healthy and unchanged. "
            "Only about 2% to 3% of the visible berries should show infection. "
            "Treat infection strictly at the individual berry level. Only a few isolated berries should be affected, "
            "or a very small number of touching berries within an otherwise healthy cluster. "
            "Do not make entire grape clusters diseased. Do not turn clusters into large moldy masses. "
            "Distribute affected berries across more than one cluster when multiple clusters are visible, "
            "rather than concentrating all symptoms on a single hero cluster."
        ),
        "appearance": (
            "The infected berries should show biologically plausible early Botrytis symptoms: "
            "slightly dulled berry skin, faint gray-brown to tan-gray discoloration, mild surface decay, "
            "and a very thin trace of soft gray fungal growth. At this viewing distance, the symptom should read "
            "mainly as tiny, subtle, dusty gray-brown matte infected patches attached directly to the berry surface.\n\n"
            "The infected areas must follow the curved skin of the berry and remain integrated into the berry surface. "
            "The mold must not look like separate objects. Do not create perfectly round mold spots, circular stickers, "
            "target patterns, floating blobs, pasted disks, or new grape-like spheres.\n\n"
            "Because the berries are relatively small in the scene, keep the fungal growth subtle and surface-attached. "
            "Do not render thick cotton-like fungus, long fibers, fluffy woolly masses, or exaggerated white mold. "
            "Use restrained, low-saturation colors only: pale ash-gray, dusty gray, muted taupe-gray, "
            "faint gray-brown, and soft tan-brown. Do not use neon, fluorescent, or highly saturated tones. "
            "Preserve the natural translucent green of healthy berries adjacent to infected ones."
        ),
    },
    "late": {
        "target": (
            "Depict advanced-stage gray mold (Botrytis cinerea) symptoms across selected green grape clusters. "
            "Roughly 5% to 8% of the visible berries should show clear infection, with infection concentrated "
            "on a subset of clusters rather than evenly scattered everywhere. Allow some clusters to be more heavily "
            "affected (especially around the cluster shoulder where berries are tightly packed) while leaving other "
            "clusters in the same frame mostly healthy. "
            "Treat infection at the individual berry level so that infected and healthy berries can still be told "
            "apart within the same cluster. Do not turn an entire cluster into a single uniform moldy mass, "
            "and do not destroy cluster shape entirely."
        ),
        "appearance": (
            "Affected berries should show pronounced but biologically plausible Botrytis symptoms: "
            "dulled and softened berry skin, brownish-gray to tan-gray discoloration, partial surface collapse "
            "or slight shriveling on some berries, and a visible but restrained layer of soft gray fungal growth. "
            "Where infected berries directly touch each other, the fungal growth may bridge between adjacent berries "
            "as a thin, low-profile gray fuzzy coating, but must not balloon into oversized cotton-like masses "
            "or fluffy white balls.\n\n"
            "All fungal growth must follow the curved skin of the berries and remain anchored to the berry surface. "
            "Do not create perfectly round mold spots, circular stickers, target patterns, floating blobs, "
            "pasted disks, painted halos, or new grape-like spheres made of mold.\n\n"
            "Use restrained, low-saturation colors only: pale ash-gray, dusty gray, muted taupe-gray, "
            "faint gray-brown, and soft tan-brown. Avoid bright white fluffy mold, neon colors, or oversaturated "
            "discoloration. Preserve a clear visual contrast between healthy translucent green berries and infected "
            "gray-brown berries within the same frame, including within the same cluster when possible."
        ),
    },
}

# ============================================================
# Prompt engineering blocks
# ============================================================
MASTER_PROMPT_TEMPLATE = """
Generate exactly one photorealistic image captured by a low-altitude scouting drone hovering between two vine rows in a real outdoor vineyard, with the drone elevated above the cluster zone and tilted strongly downward to look at one vine row.

Scene type:
The image must look like an authentic low-altitude drone scouting frame, captured by a drone hovering roughly 2 to 4 meters above the inter-row ground, tilted 60 to 75 degrees downward, looking at ONE adjacent vine row. The result is a strongly downward-looking view in which a wide strip of the inter-row grass and bare ground occupies the LOWER 40 to 55 percent of the frame, while one vine row (trunk to upper canopy) occupies the UPPER portion. It must NOT look like a ground-level photographer's photo, a side-on cluster portrait, a high-altitude field overview, an orthomosaic, a map tile, or a wide landscape shot. The horizon must NOT be visible. Distant vineyard rows extending toward the sky must NOT be visible. Sky must NOT be visible.

Framing:
Lower 40 to 55 percent of the frame: a broad area of inter-row ground showing dry grass, weeds, straw, bare soil, or pebbly ground, with natural ground texture. Some out-of-focus leaves from the OPPOSITE (camera-side) vine row may intrude into the bottom corners of the frame as a soft, blurred green foreground, slightly out of focus due to the drone's shallow effective depth of field.
Upper 45 to 60 percent of the frame: ONE vine row, including a portion of the trunk near the bottom of the canopy, the cordon, the cluster zone, and the upper foliage. Many small green grape clusters hang along the cluster zone, scattered across the row. Each individual cluster occupies only a small portion of the frame, roughly 4 to 9 percent of the frame width — never filling the frame and never serving as a hero subject. The image must read first as a vineyard row inspection scene, NOT as a fruit portrait.

Grape variety (mandatory):
The grape variety must clearly appear as green grapes / white grapes, with berries in light green, pale green, yellow-green, or slightly translucent green tones. Every visible grape cluster in the frame must be a green grape cluster. Do NOT generate red grapes, purple grapes, black grapes, dark blue grapes, ripe-purple Cabernet/Merlot/Pinot-style berries, or mixed-color clusters. Do NOT mix red and green berries in the same cluster.

Cluster scale distribution:
Many green grape clusters must be visible scattered along the visible portion of the row, all rendered at SMALL apparent size consistent with the elevated downward drone view. Individual berries on the larger foreground clusters should still be just barely resolvable for symptom evaluation, but berries should NOT appear large, sharp, or close-up. Most clusters along the row appear smaller still. Do NOT zoom in on any single cluster. Do NOT fill the frame with large clusters. The grape clusters together should occupy clearly less area than the foliage and the inter-row ground combined.

Symptom target:
{symptom_target}

Cluster position diversity:
Apply symptoms across naturally varied cluster positions and orientations already present in the canopy. Include some affected berries on freely hanging clusters, some on clusters tilted at an angle, some on clusters partially occluded by leaves or shoots, and vary which part of the cluster carries the symptoms (shoulder, middle, or tip). Do not concentrate all symptoms only on the largest, closest, fully-exposed front-facing cluster.

Lighting diversity:
Apply symptoms across varied illumination conditions within the same vineyard scene. Include some affected berries in direct sunlight, some in partial shade, and some in deeper shadow or dappled light under leaves. Do not place all symptoms only on evenly lit bright clusters.

Symptom appearance:
{symptom_appearance}

Distance realism:
On smaller or partially occluded berries, fungal symptoms must remain small, soft, and resolution-consistent with that berry. Do not enlarge, sharpen, brighten, or exaggerate symptoms on smaller berries for visibility. The infected regions must read as a tissue-attached surface change on the curved berry skin, not as a painted overlay or a separate sticker pasted on top of the fruit.

Texture and realism:
Every infected region must inherit the exact local blur, focus, compression, lighting, shadows, and texture of the berry surface where it appears. No infected region should be sharper, cleaner, more saturated, more contrasty, or more graphic than nearby healthy tissue. The symptom must look biological and agriculturally realistic, not like glare, washed-out sunlight, overexposure, gray desaturation, or a flat painted overlay. The final image must feel like a real low-altitude drone capture from a vineyard, not CGI and not synthetic poster art.

Camera and composition:
{view_block}

Distance emphasis for this sample:
{distance_block}

Cluster pose emphasis for this sample:
{pose_block}

Lighting emphasis for this sample:
{lighting_block}

Avoid:
Do not generate a high-altitude field overview, a landscape shot of the full vineyard, a horizon, a visible sky, receding rows of vines shrinking toward a vanishing point, an orthomosaic or map-like top-down tile, an extreme single-berry diagnostic crop, a centered hero cluster on a white background, or a front-facing textbook plate.
Do not generate red grapes, purple grapes, black grapes, dark blue grapes, ripe-purple wine grapes, or mixed-color grape clusters. Every visible cluster must be a green / white grape cluster.
Do not turn entire clusters into uniform moldy masses. Do not render thick cotton-like fluffy white fungus, oversized fuzzy balls, woolly masses, long fibers, or exaggerated bright-white growth.
Do not create perfectly round mold spots, circular stickers, target patterns, floating blobs, pasted disks, painted halos, or new grape-like spheres made of mold.
Do not add unrelated diseases as the primary focus: no leaf chlorosis as the main symptom, no powdery mildew dust on leaves, no downy mildew oilspots, no leaf necrosis, no leaf burn, no leaf spots, no holes, no insect chewing, no curling, no tearing, no wilting, no torn leaves.
Do not add labels, bounding boxes, arrows, masks, text, annotations, watermarks, or collage artifacts.
Do not produce a side-on photographer's view at cluster height. Do not place the camera at the same level as the grape clusters. Do not crop tightly to grape clusters. Do not produce a fruit portrait. The inter-row ground (grass / bare soil / straw) must be a clearly visible, large area in the lower portion of the frame.

Output:
Return exactly one clean photorealistic image with no annotations.
""".strip()

# ============================================================
# View / Distance / Pose / Lighting variants (cluster-oriented)
# ============================================================
VIEW_VARIANTS: Dict[str, str] = {
    "high_oblique": (
        "Drone hovering between two vine rows at roughly 2.5 to 3.5 meters above the ground, tilted approximately "
        "65 to 75 degrees downward, looking at ONE adjacent vine row. The lower half of the frame shows the "
        "inter-row grass and bare ground; the upper half shows the vine row with trunk, cordon, cluster zone, and "
        "upper canopy all visible. Out-of-focus foreground leaves from the camera-side row may softly intrude into "
        "the bottom corners. No horizon, no sky, no receding rows."
    ),
    "side_oblique_cluster_zone": (
        "Drone hovering between two vine rows at roughly 2 to 3 meters above the ground, tilted approximately "
        "55 to 65 degrees downward, looking at ONE adjacent vine row from a slight side offset along the row "
        "direction. The inter-row ground (grass, soil, straw) clearly fills the lower 40 to 50 percent of the "
        "frame. The vine row trunk, cordon, and cluster zone with many small green grape clusters fill the upper "
        "portion. Soft out-of-focus foliage may appear at the bottom edge from the camera-side row. No horizon, "
        "no sky."
    ),
    "diagonal_pass": (
        "Drone hovering between two vine rows at roughly 2.5 to 3.5 meters above the ground, tilted approximately "
        "60 to 70 degrees downward, with a gentle diagonal heading along the row so the row visibly extends "
        "across the frame. The lower 40 to 55 percent of the frame is inter-row grass and bare ground; the upper "
        "portion shows the vine row with full vertical structure (trunk, cordon, cluster zone, upper canopy) and "
        "many small green grape clusters scattered along its length. Soft out-of-focus foliage may appear at the "
        "bottom corners. No horizon, no sky, no long vanishing row lines."
    ),
}

DISTANCE_VARIANTS: Dict[str, str] = {
    "balanced_clusters": (
        "Within this single-row close-range frame, balance symptomatic berries across foreground clusters and "
        "slightly deeper clusters in the same row. All clusters referenced here belong to the same row at close "
        "range, not a distant field."
    ),
    "deep_cluster_bias": (
        "Slightly favor placing some symptomatic berries on clusters that sit slightly deeper in the same row's "
        "canopy, in addition to foreground clusters. Do NOT invoke far-away clusters from distant rows."
    ),
    "mixed_cluster_scale": (
        "Ensure symptomatic berries appear on clusters at slightly different depths within the SAME close-range row: "
        "some on clearly foreground clusters, some on clusters partially occluded by leaves, and some on clusters "
        "just behind the foreground in the same canopy. "
        "Do NOT distribute symptoms across a receding field of distant rows."
    ),
}

POSE_VARIANTS: Dict[str, str] = {
    "balanced_cluster_pose": (
        "Balance symptomatic berries across hanging clusters, tilted clusters, and clusters partially occluded by "
        "leaves. Vary which part of the cluster shows symptoms (shoulder, middle, or tip)."
    ),
    "occluded_bias": (
        "Slightly favor symptomatic berries on clusters that are partially occluded by leaves or shoots, rather "
        "than only on fully exposed foreground clusters. Symptoms hidden behind a leaf edge are realistic."
    ),
    "varied_cluster_position": (
        "Ensure symptomatic berries appear at varied positions within their clusters (shoulder, middle, tip) and "
        "that some clusters hang freely while others are tucked behind leaves or against a trellis wire."
    ),
}

LIGHTING_VARIANTS: Dict[str, str] = {
    "balanced_light": (
        "Balance symptomatic berries across direct sunlight, partial shade, and deeper shadow already present "
        "within the same scene."
    ),
    "shade_bias": (
        "Slightly favor shaded and mixed-light clusters so the disease does not appear only on bright sunlit fruit."
    ),
    "sunshade_mix": (
        "Ensure a visible mix of symptoms under direct sun, dappled shade, and soft shadow, without changing the "
        "natural vineyard lighting."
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
    print(f"질병: {DISEASE_NAME}")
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