#!/usr/bin/env python3
"""
Erineum mite 포도밭 이미지 생성 스크립트 (FLUX.1-dev / diffusers)
- 기존 Gemini 버전에서 마이그레이션
- RTX 3090 24GB 대응: bfloat16 + enable_model_cpu_offload
- 초기(early) / 말기(late) 순차 생성
- 2K(2048×1365) 직접 생성 → JPEG quality=90 저장
"""

from __future__ import annotations

import csv
import hashlib
import os
import random
import time
from itertools import product
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import torch
from diffusers import FluxPipeline
from PIL import Image as PILImage

# ============================================================
# Configuration
# ============================================================
MODEL_ID = "black-forest-labs/FLUX.1-dev"   # HF Hub ID (또는 로컬 경로)
HF_TOKEN = os.environ.get("HF_TOKEN", None) # FLUX.1-dev는 gated model → 토큰 필요

NUM_IMAGES_PER_STAGE = 1500
STAGES: List[str] = ["early", "late"]

DISEASE_NAME = "Erineum_mite"

OUTPUT_ROOT = Path(
    "/home/kevin/grape_disease_image_generate/output/Erineum_mite"
)

# 2K 생성 파라미터
WIDTH  = 2048
HEIGHT = 1365

# Inference 파라미터
NUM_INFERENCE_STEPS = 28      # FLUX.1-dev 권장: 20~50
GUIDANCE_SCALE      = 3.5     # FLUX.1-dev 권장: 3.5~7.0
MAX_SEQUENCE_LENGTH = 512     # T5 encoder 최대 토큰 수

# VRAM 절감 옵션 (RTX 3090 24GB → offload 없이 전부 올림)
# 24GB이면 bfloat16으로 전부 GPU에 올라감
# 만약 OOM 발생 시 ENABLE_CPU_OFFLOAD = True 로 전환
ENABLE_CPU_OFFLOAD  = False
TORCH_DTYPE         = torch.bfloat16

OVERWRITE           = False
BASE_SEED           = 80
MAX_RETRIES         = 5
BASE_RETRY_WAIT_SEC = 3
SUCCESS_WAIT_SEC    = 0.3
JPEG_QUALITY        = 90

# 런타임에 스테이지 루프에서 갱신
STAGE: str = STAGES[0]
OUTPUT_DIR: Path = OUTPUT_ROOT / STAGE / "text_only_results"

# ============================================================
# Pipeline 초기화 (전역 1회)
# ============================================================
def load_pipeline() -> FluxPipeline:
    print(f"[FLUX] 모델 로딩: {MODEL_ID}")
    pipe = FluxPipeline.from_pretrained(
        MODEL_ID,
        torch_dtype=TORCH_DTYPE,
        token=HF_TOKEN,
    )
    if ENABLE_CPU_OFFLOAD:
        pipe.enable_model_cpu_offload()
        print("[FLUX] CPU offload 활성화")
    else:
        pipe = pipe.to("cuda")
        print("[FLUX] 전체 모델 GPU 로딩 완료")
    return pipe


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
            "Place only one to three small, loose clusters of blisters per affected leaf, with each cluster "
            "containing only a handful of widely spaced blisters rather than a dense field. Position the clusters "
            "preferentially in the interveinal tissue toward the outer half of the leaf (near the margins, leaf "
            "tip, or outer lateral lobes), with most of the leaf — including nearly all of the inner half toward "
            "the petiole — remaining completely smooth. The blisters must sit only in the interveinal panels "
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
            "stay visibly smooth, healthy, and unaffected. Concentrate the blisters into two to four "
            "distinct localized patches or clusters rather than spreading them evenly across the leaf. "
            "These patches should sit preferentially along the outer half of the leaf (near the leaf edge, "
            "leaf tip, or outer portions of the lateral lobes), with the inner half toward the petiole "
            "remaining largely clean and smooth. Each patch itself may show denser blister concentration "
            "at its core and fade out toward its boundary, so the transition between blistered and healthy "
            "tissue is gradual and natural. The blisters must sit only in the interveinal panels between "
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
Photorealistic close-range drone inspection photograph, low-altitude scouting drone hovering 1.5 to 3 meters above a single grapevine row in a real outdoor vineyard. The frame is dominated by the canopy of one vine row, with grape leaves filling most of the image at a clearly readable size. Trellis wires, cordons, and occasional grape clusters are naturally visible. No horizon, no sky, no distant rows receding to a vanishing point, no orthomosaic style.

{symptom_target}

{symptom_appearance}

{view_block}

{distance_block}

{pose_block}

{lighting_block}

Photorealistic agricultural field photography, natural outdoor vineyard lighting, Canon or Nikon DSLR quality, sharp detail on foreground leaves, natural depth of field. No text, no arrows, no labels, no annotations, no CGI look, no poster art.
""".strip()

# ============================================================
# View / Distance / Pose / Lighting variants  (기존 동일)
# ============================================================
VIEW_VARIANTS: Dict[str, str] = {
    "topdown": (
        "Low-altitude near-top-down drone angle hovering roughly 1.5 to 2.5 meters above the top of ONE vine row. "
        "The canopy of that single row fills most of the frame, with at most a narrow strip of the inter-row ground visible at the edge. "
        "No horizon, no sky, no receding rows."
    ),
    "oblique_row": (
        "Low-altitude oblique drone angle, about 2 to 3 meters above the canopy, tilted roughly 30 to 45 degrees downward, looking along or slightly across ONE vine row. "
        "The near portion of that row dominates the frame; only a short segment of the row is visible, not a long receding corridor. "
        "No horizon, no sky, no distant field."
    ),
    "diagonal_pass": (
        "Low-altitude diagonal drone framing close to ONE vine row, about 2 to 3 meters above the canopy, with gentle perspective so nearer leaves are slightly larger than leaves a bit deeper in the same row. "
        "The frame is filled by that single row's canopy. No horizon, no sky, no long vanishing row lines."
    ),
}

DISTANCE_VARIANTS: Dict[str, str] = {
    "balanced_scale": (
        "Within this single-row close-range frame, balance symptomatic leaves across foreground and slightly deeper canopy leaves. "
        "All leaves referenced here belong to the same row at close range, not a distant field."
    ),
    "small_leaf_bias": (
        "Slightly favor placing symptoms on smaller shoot-tip leaves and medium leaves within the same close-range canopy, rather than only on the largest foreground leaves. "
        "Do NOT invoke far-away leaves from distant rows."
    ),
    "mixed_scale_strong": (
        "Ensure symptoms appear on leaves at slightly different depths within the SAME close-range row: some on clearly foreground leaves, some on leaves just behind them in the same canopy, and some on small shoot-tip leaves. "
        "Do NOT distribute symptoms across a receding field of distant rows."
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
# Generation helpers
# ============================================================
def generate_one(
    pipe: FluxPipeline,
    prompt: str,
    seed: int,
) -> PILImage.Image:
    """FLUX.1-dev로 이미지 1장 생성"""
    generator = torch.Generator("cuda").manual_seed(seed)
    result = pipe(
        prompt=prompt,
        width=WIDTH,
        height=HEIGHT,
        num_inference_steps=NUM_INFERENCE_STEPS,
        guidance_scale=GUIDANCE_SCALE,
        max_sequence_length=MAX_SEQUENCE_LENGTH,
        generator=generator,
        num_images_per_prompt=1,
    )
    return result.images[0]


def save_as_jpg(im: PILImage.Image, out_file: Path) -> None:
    im = im.convert("RGB")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    im.save(
        out_file,
        format="JPEG",
        quality=JPEG_QUALITY,
        subsampling=2,    # 4:2:0
        optimize=True,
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
    pipe: FluxPipeline,
    index_1based: int,
    total: int,
    job: Tuple[str, str, str, str],
    stage_seed_offset: int,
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

    # 이미지마다 재현 가능한 고유 seed
    img_seed = BASE_SEED + stage_seed_offset + index_1based

    last_error = ""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            im = generate_one(pipe, prompt, seed=img_seed)
            save_as_jpg(im, out_file)
            print(
                f"[{index_1based}/{total}] 저장 완료: {out_file.name} "
                f"(seed={img_seed}, view={view_tag}, dist={distance_tag}, "
                f"pose={pose_tag}, light={lighting_tag})"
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
                "seed": img_seed,
                "error": "",
            }
        except Exception as e:
            last_error = str(e)
            wait_sec = BASE_RETRY_WAIT_SEC * attempt
            print(
                f"[{index_1based}/{total}] 실패 {attempt}/{MAX_RETRIES}: "
                f"{filename} → {e}"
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
        "seed": img_seed,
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
            "index_1based", "filename",
            "view_tag", "distance_tag", "pose_tag", "lighting_tag",
            "prompt_sha1", "prompt",
        ])
        for idx, (view_tag, distance_tag, pose_tag, lighting_tag) in enumerate(
            job_plan, start=1
        ):
            prompt = build_prompt(
                view_tag=view_tag, distance_tag=distance_tag,
                pose_tag=pose_tag, lighting_tag=lighting_tag,
            )
            filename = make_filename(idx, view_tag, distance_tag, pose_tag, lighting_tag)
            writer.writerow([
                idx, filename,
                view_tag, distance_tag, pose_tag, lighting_tag,
                prompt_sha1(prompt), prompt,
            ])
    return catalog_file


def write_failed_items(rows: Iterable[dict]) -> Path | None:
    failed_rows = [r for r in rows if r["status"] == "failed"]
    if not failed_rows:
        return None
    failed_csv = OUTPUT_DIR / "failed_items.csv"
    with failed_csv.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow([
            "filename", "view_tag", "distance_tag",
            "pose_tag", "lighting_tag", "seed", "prompt_sha1", "error",
        ])
        for row in failed_rows:
            writer.writerow([
                row["filename"], row["view_tag"], row["distance_tag"],
                row["pose_tag"], row["lighting_tag"],
                row.get("seed", ""),
                row["prompt_sha1"], row["error"],
            ])
    return failed_csv


# ============================================================
# Main
# ============================================================
def main() -> None:
    global STAGE, OUTPUT_DIR

    print(f"모델: {MODEL_ID}")
    print(f"출력 루트: {OUTPUT_ROOT}")
    print(f"단계 순서: {STAGES} (각 {NUM_IMAGES_PER_STAGE}장)")
    print(f"해상도: {WIDTH}×{HEIGHT}, steps={NUM_INFERENCE_STEPS}, "
          f"guidance={GUIDANCE_SCALE}")
    print(f"OVERWRITE={OVERWRITE}, BASE_SEED={BASE_SEED}")
    print(f"ENABLE_CPU_OFFLOAD={ENABLE_CPU_OFFLOAD}, dtype={TORCH_DTYPE}")

    # 파이프라인은 스테이지 공유 (모델 재로딩 방지)
    pipe = load_pipeline()

    grand_saved = grand_skipped = grand_failed = 0

    for stage_idx, stage in enumerate(STAGES):
        STAGE = stage
        OUTPUT_DIR = OUTPUT_ROOT / stage / "text_only_results"
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        print(f"\n{'=' * 50}")
        print(f" STAGE = {stage}")
        print(f"{'=' * 50}")
        print(f"출력 폴더: {OUTPUT_DIR}")

        stage_seed = BASE_SEED + (0 if stage == "early" else 1)
        job_plan = build_job_plan(NUM_IMAGES_PER_STAGE, stage_seed)

        catalog_file = write_prompt_catalog(job_plan)
        print(f"prompt catalog: {catalog_file}")

        results: List[dict] = []
        saved = skipped = failed = 0
        total = len(job_plan)

        for idx, job in enumerate(job_plan, start=1):
            result = process_one(
                pipe=pipe,
                index_1based=idx,
                total=total,
                job=job,
                stage_seed_offset=stage_idx * 10000,
            )
            results.append(result)
            if result["status"] == "saved":
                saved += 1
            elif result["status"] == "skipped":
                skipped += 1
            else:
                failed += 1

        failed_csv = write_failed_items(results)
        if failed_csv:
            print(f"[{stage}] 실패 목록 저장: {failed_csv}")

        print(f"\n--- [{stage}] 완료 ---")
        print(f"성공: {saved} / 건너뜀: {skipped} / 실패: {failed}")

        grand_saved   += saved
        grand_skipped += skipped
        grand_failed  += failed

    print(f"\n{'=' * 50}")
    print(" 전체 완료")
    print(f"{'=' * 50}")
    print(f"총 성공: {grand_saved} / 건너뜀: {grand_skipped} / 실패: {grand_failed}")


if __name__ == "__main__":
    main()