from __future__ import annotations

import json
import random
from pathlib import Path
from typing import cast

import cv2
import numpy as np

# 이 스크립트는 "배경 잎 이미지 + 질병 RGBA 패치"를 합성해
# 학습용 증강 이미지를 생성한다.
# 핵심 흐름:
# 1) 배경 이미지와 bbox(json)를 읽음
# 2) bbox 위치에 질병 패치를 랜덤 크기/각도로 변형해 배치
# 3) 배경 밝기/톤/선명도에 맞춰 패치를 보정
# 4) 합성 결과와(선택 시) bbox 시각화 이미지를 저장

# =========================
# Config
# =========================
BACKGROUND_DIR = Path("/home/kevin/grape_disease_generate/original_data/background/grape")
DISEASE_RGBA_DIR = Path(
    "/home/kevin/grape_disease_generate/processed_data/no_background/gray_mold_rgba"
)
OUTPUT_DIR = Path("/home/kevin/grape_disease_generate/processed_data/composited/gray_mold")
SAVE_BBOX = True  # True면 OUTPUT_DIR + "_bbox"에 bbox 시각화 이미지 저장
BBOX_COLOR = (0, 255, 0)
BBOX_THICKNESS = 2

AUGS_PER_BACKGROUND = 2
MIN_PLACEMENTS = 4
MAX_PLACEMENTS = 6

RANDOM_SEED: int | None = None
JPEG_QUALITY = 95

BACKGROUND_EXTS = {".jpg", ".jpeg"}
DISEASE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}

# 합성 현실감 프리셋: low | medium | high
REALISM_PRESET = "low"

# 품질 매칭(배경 ROI 선명도에 맞춰 질병 패치 선명도 자동 저하)
ENABLE_QUALITY_MATCH = True
QUALITY_MATCH_STRENGTH = 1.0

# 질병 고유 색상(색조/채도) 보존: True면 밝기(명암)만 맞춤
PRESERVE_DISEASE_COLOR = True
LIGHTING_MATCH_STRENGTH = 1.0
# 색상 톤은 완전 매칭하지 않고, 배경 톤 쪽으로 일부만 이동
COLOR_TONE_MATCH_STRENGTH = 1.0  # 0.0~1.0
MAX_COLOR_SHIFT_AB = 15.0  # LAB A/B 채널 최대 이동량

# 저화질/흔들림 효과(모션 블러, 노이즈, JPEG 열화)
ENABLE_SYNTHETIC_DEGRADATION = True
DEGRADATION_STRENGTH = 1.0

PRESET_CONFIG = {
    "low": {
        "match_sigma_gain": 0.9,
        "match_sigma_cap": 1.8,
        "motion_prob": 0.25,
        "motion_len": (3, 7),
        "noise_std": (1.5, 4.0),
        "jpeg_q": (70, 90),
        "alpha_blur_sigma": 0.4,
        "blend_kernel_small": 3,
        "blend_kernel_large": 5,
    },
    "medium": {
        "match_sigma_gain": 1.4,
        "match_sigma_cap": 2.8,
        "motion_prob": 0.5,
        "motion_len": (5, 11),
        "noise_std": (3.0, 7.5),
        "jpeg_q": (50, 78),
        "alpha_blur_sigma": 0.8,
        "blend_kernel_small": 5,
        "blend_kernel_large": 7,
    },
    "high": {
        "match_sigma_gain": 2.1,
        "match_sigma_cap": 4.2,
        "motion_prob": 0.75,
        "motion_len": (7, 15),
        "noise_std": (5.0, 12.0),
        "jpeg_q": (35, 65),
        "alpha_blur_sigma": 1.2,
        "blend_kernel_small": 7,
        "blend_kernel_large": 9,
    },
}


def adjust_bbox_randomly(
    bbox: dict[str, float],
    min_scale: float = 0.95,
    max_scale: float = 1.10,
    shift_ratio: float = 0.02,
) -> dict[str, float]:
    """정규화 bbox(0~1)를 약간 확대/축소 + 이동해 위치 다양성을 만든다."""
    x1, y1, x2, y2 = bbox["x1"], bbox["y1"], bbox["x2"], bbox["y2"]
    w, h = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

    scale = random.uniform(min_scale, max_scale)
    dx = random.uniform(-w * shift_ratio, w * shift_ratio)
    dy = random.uniform(-h * shift_ratio, h * shift_ratio)

    new_w, new_h = w * scale, h * scale
    return {
        "x1": max(0.0, (cx + dx) - new_w / 2.0),
        "y1": max(0.0, (cy + dy) - new_h / 2.0),
        "x2": min(1.0, (cx + dx) + new_w / 2.0),
        "y2": min(1.0, (cy + dy) + new_h / 2.0),
    }


def sync_color_and_lighting(
    roi_bg: np.ndarray,
    leaf_rgb: np.ndarray,
    leaf_mask: np.ndarray,
) -> np.ndarray:
    """
    배경 ROI와 패치의 밝기/톤을 맞춘다.
    - 기본: L 채널(명암) 통계(mean/std)를 맞춰 밝기 일치
    - 옵션:
      - PRESERVE_DISEASE_COLOR=True  -> 색조는 최대한 보존, 필요한 만큼만 A/B 이동
      - False -> LAB 3채널 전체를 통계 매칭
    """
    bg_lab = cv2.cvtColor(roi_bg, cv2.COLOR_BGR2LAB).astype(np.float32)
    leaf_lab = cv2.cvtColor(leaf_rgb, cv2.COLOR_BGR2LAB).astype(np.float32)
    bg_l = bg_lab[:, :, 0]
    leaf_l = leaf_lab[:, :, 0]

    bg_mean = float(bg_l.mean())
    bg_std = float(bg_l.std()) + 1e-5

    mask_bool = leaf_mask > 0
    if np.any(mask_bool):
        leaf_l_pixels = leaf_l[mask_bool]
    else:
        leaf_l_pixels = leaf_l.reshape(-1)

    leaf_mean = float(leaf_l_pixels.mean())
    leaf_std = float(leaf_l_pixels.std()) + 1e-5

    matched_l = (leaf_l - leaf_mean) * (bg_std / leaf_std) + bg_mean
    strength = float(np.clip(LIGHTING_MATCH_STRENGTH, 0.0, 1.0))
    matched_l = leaf_l * (1.0 - strength) + matched_l * strength

    if PRESERVE_DISEASE_COLOR:
        synced_lab = leaf_lab.copy()
        synced_lab[:, :, 0] = matched_l
        tone_strength = float(np.clip(COLOR_TONE_MATCH_STRENGTH, 0.0, 1.0))
        if tone_strength > 0.0:
            bg_a_mean = float(bg_lab[:, :, 1].mean())
            bg_b_mean = float(bg_lab[:, :, 2].mean())
            if np.any(mask_bool):
                leaf_ab = leaf_lab[:, :, 1:3][mask_bool]
            else:
                leaf_ab = leaf_lab[:, :, 1:3].reshape(-1, 2)
            leaf_a_mean = float(leaf_ab[:, 0].mean())
            leaf_b_mean = float(leaf_ab[:, 1].mean())

            delta_a = np.clip(bg_a_mean - leaf_a_mean, -MAX_COLOR_SHIFT_AB, MAX_COLOR_SHIFT_AB)
            delta_b = np.clip(bg_b_mean - leaf_b_mean, -MAX_COLOR_SHIFT_AB, MAX_COLOR_SHIFT_AB)
            synced_lab[:, :, 1] = synced_lab[:, :, 1] + delta_a * tone_strength
            synced_lab[:, :, 2] = synced_lab[:, :, 2] + delta_b * tone_strength
    else:
        bg_pixels = bg_lab.reshape(-1, 3)
        bg_mean_3 = bg_pixels.mean(axis=0)
        bg_std_3 = bg_pixels.std(axis=0) + 1e-5
        if np.any(mask_bool):
            leaf_pixels_3 = leaf_lab[mask_bool]
        else:
            leaf_pixels_3 = leaf_lab.reshape(-1, 3)
        leaf_mean_3 = leaf_pixels_3.mean(axis=0)
        leaf_std_3 = leaf_pixels_3.std(axis=0) + 1e-5
        full_synced = (leaf_lab - leaf_mean_3) * (bg_std_3 / leaf_std_3) + bg_mean_3
        synced_lab = leaf_lab * (1.0 - strength) + full_synced * strength

    synced_lab = np.clip(synced_lab, 0, 255).astype(np.uint8)
    return cv2.cvtColor(synced_lab, cv2.COLOR_LAB2BGR)


def get_preset() -> dict[str, float | int | tuple[int, int]]:
    """REALISM_PRESET 문자열로 품질/열화 파라미터 묶음을 가져온다."""
    key = REALISM_PRESET.strip().lower()
    if key not in PRESET_CONFIG:
        valid = ", ".join(sorted(PRESET_CONFIG.keys()))
        raise ValueError(f"Invalid REALISM_PRESET '{REALISM_PRESET}'. Use one of: {valid}")
    return PRESET_CONFIG[key]


def _masked_laplacian_score(image_bgr: np.ndarray, mask: np.ndarray | None = None) -> float:
    """라플라시안 절대값 평균으로 선명도(고주파 성분)를 추정한다."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_32F)
    if mask is None:
        return float(np.mean(np.abs(lap)))
    valid = mask > 0
    if int(valid.sum()) < 30:
        return float(np.mean(np.abs(lap)))
    return float(np.mean(np.abs(lap[valid])))


def _odd_kernel_size(length: int) -> int:
    """OpenCV 블러 커널은 홀수가 안정적이므로 최소 3의 홀수로 맞춘다."""
    return max(3, length | 1)


def _apply_motion_blur(image: np.ndarray, length: int, angle_deg: float) -> np.ndarray:
    """임의 각도의 선형 커널을 만들어 모션 블러를 적용한다."""
    k = _odd_kernel_size(length)
    kernel = np.zeros((k, k), dtype=np.float32)
    cv2.line(kernel, (0, k // 2), (k - 1, k // 2), 1.0, thickness=1)
    center = (k / 2.0 - 0.5, k / 2.0 - 0.5)
    rot_mat = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
    kernel = cv2.warpAffine(kernel, rot_mat, (k, k))
    denom = float(kernel.sum())
    if denom > 0:
        kernel /= denom
    return cv2.filter2D(image, -1, kernel)


def _jpeg_degrade(image_bgr: np.ndarray, quality: int) -> np.ndarray:
    """JPEG 재인코딩으로 압축 아티팩트를 추가한다(전체 채널)."""
    ok, enc = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return image_bgr
    dec = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return image_bgr if dec is None else dec


def _jpeg_degrade_luma_only(image_bgr: np.ndarray, quality: int) -> np.ndarray:
    """Y(밝기) 채널만 JPEG 열화해 색조 변형은 줄이고 질감만 거칠게 만든다."""
    ycc = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
    y = ycc[:, :, 0]
    ok, enc = cv2.imencode(".jpg", y, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        return image_bgr
    y_dec = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    if y_dec is None or y_dec.shape != y.shape:
        return image_bgr
    ycc[:, :, 0] = y_dec
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)


def quality_match_and_degrade(
    roi_bg: np.ndarray,
    leaf_rgb: np.ndarray,
    leaf_alpha: np.ndarray,
    preset: dict[str, float | int | tuple[int, int]],
) -> tuple[np.ndarray, np.ndarray]:
    """
    배경과 패치의 화질을 맞추고(너무 선명하면 블러),
    필요 시 저화질 효과(모션블러/노이즈/JPEG 열화)를 추가한다.
    """
    out_rgb = leaf_rgb.copy()
    out_alpha = leaf_alpha.copy()

    if ENABLE_QUALITY_MATCH:
        # 배경보다 패치가 너무 선명하면 sigma를 계산해 가우시안 블러를 준다.
        bg_score = _masked_laplacian_score(roi_bg, None)
        leaf_score = _masked_laplacian_score(out_rgb, out_alpha)
        if leaf_score > bg_score * 1.03:
            ratio = leaf_score / (bg_score + 1e-6)
            sigma_gain = float(preset["match_sigma_gain"])
            sigma_cap = float(preset["match_sigma_cap"])
            sigma = min(
                sigma_cap,
                max(0.0, np.log2(ratio + 1e-6) * sigma_gain * QUALITY_MATCH_STRENGTH),
            )
            if sigma > 0.1:
                k = _odd_kernel_size(int(round(sigma * 4)))
                out_rgb = cv2.GaussianBlur(out_rgb, (k, k), sigmaX=sigma, sigmaY=sigma)
                alpha_sigma = float(preset["alpha_blur_sigma"]) * QUALITY_MATCH_STRENGTH
                if alpha_sigma > 0.05:
                    ka = _odd_kernel_size(int(round(alpha_sigma * 4)))
                    out_alpha = cv2.GaussianBlur(out_alpha, (ka, ka), sigmaX=alpha_sigma, sigmaY=alpha_sigma)

    if ENABLE_SYNTHETIC_DEGRADATION:
        # 카메라 흔들림/노이즈/압축으로 생기는 저화질 요인을 랜덤하게 합성한다.
        motion_prob = float(preset["motion_prob"]) * DEGRADATION_STRENGTH
        if random.random() < min(1.0, max(0.0, motion_prob)):
            motion_vals = cast(tuple[int, int], preset["motion_len"])
            min_len, max_len = int(motion_vals[0]), int(motion_vals[1])
            length = random.randint(min_len, max_len)
            angle = random.uniform(-180.0, 180.0)
            out_rgb = _apply_motion_blur(out_rgb, length, angle)
            out_alpha = _apply_motion_blur(out_alpha, max(3, length - 2), angle)

        noise_vals = cast(tuple[int, int], preset["noise_std"])
        noise_min, noise_max = float(noise_vals[0]), float(noise_vals[1])
        noise_std = random.uniform(float(noise_min), float(noise_max)) * DEGRADATION_STRENGTH
        if noise_std > 0:
            if PRESERVE_DISEASE_COLOR:
                ycc = cv2.cvtColor(out_rgb, cv2.COLOR_BGR2YCrCb).astype(np.float32)
                noise = np.random.normal(0.0, noise_std, ycc[:, :, 0].shape).astype(np.float32)
                ycc[:, :, 0] = np.clip(ycc[:, :, 0] + noise, 0, 255)
                out_rgb = cv2.cvtColor(ycc.astype(np.uint8), cv2.COLOR_YCrCb2BGR)
            else:
                noise = np.random.normal(0.0, noise_std, out_rgb.shape).astype(np.float32)
                out_rgb = np.clip(out_rgb.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        q_vals = cast(tuple[int, int], preset["jpeg_q"])
        q_min, q_max = float(q_vals[0]), float(q_vals[1])
        jpeg_q = int(round(random.uniform(float(q_min), float(q_max))))
        if PRESERVE_DISEASE_COLOR:
            out_rgb = _jpeg_degrade_luma_only(out_rgb, jpeg_q)
        else:
            out_rgb = _jpeg_degrade(out_rgb, jpeg_q)

    return out_rgb, out_alpha


def collect_background_pairs(background_dir: Path) -> list[tuple[Path, Path]]:
    """배경 이미지(.jpg/.jpeg)와 같은 이름의 .json이 있는 파일만 수집한다."""
    pairs: list[tuple[Path, Path]] = []
    for img_path in sorted(background_dir.iterdir()):
        if not img_path.is_file() or img_path.suffix.lower() not in BACKGROUND_EXTS:
            continue
        json_path = img_path.with_suffix(".json")
        if json_path.exists():
            pairs.append((img_path, json_path))
    return pairs


def collect_disease_images(disease_dir: Path) -> list[Path]:
    """합성에 사용할 질병 패치 이미지 목록을 확장자 기준으로 모은다."""
    return sorted(
        p
        for p in disease_dir.iterdir()
        if p.is_file() and p.suffix.lower() in DISEASE_EXTS
    )


def load_bboxes(json_path: Path) -> list[dict[str, float]]:
    """json에서 [x1,y1,x2,y2] 정규화 bbox 목록을 읽고 유효한 항목만 반환한다."""
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    bboxes = data.get("bboxes", [])
    valid: list[dict[str, float]] = []
    for bbox in bboxes:
        if all(k in bbox for k in ("x1", "y1", "x2", "y2")):
            valid.append(
                {
                    "x1": float(bbox["x1"]),
                    "y1": float(bbox["y1"]),
                    "x2": float(bbox["x2"]),
                    "y2": float(bbox["y2"]),
                }
            )
    return valid


def load_leaf_bgra(path: Path) -> np.ndarray | None:
    """
    질병 패치를 BGRA(4채널)로 로드한다.
    - 그레이/3채널은 4채널로 변환
    - 알파가 0보다 큰 영역의 최소 사각형으로 trim해 불필요 여백 제거
    """
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None

    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:
        alpha = np.full(img.shape[:2], 255, dtype=np.uint8)
        img = np.dstack([img, alpha])
    elif img.shape[2] != 4:
        return None

    alpha = img[:, :, 3]
    ys, xs = np.where(alpha > 0)
    if len(xs) == 0 or len(ys) == 0:
        return None

    x1, x2 = xs.min(), xs.max() + 1
    y1, y2 = ys.min(), ys.max() + 1
    return img[y1:y2, x1:x2]


def bbox_to_pixels(bbox: dict[str, float], width: int, height: int) -> tuple[int, int, int, int]:
    """정규화 좌표(0~1)를 실제 픽셀 좌표로 변환하고 이미지 범위로 clamp한다."""
    x1 = int(round(bbox["x1"] * width))
    y1 = int(round(bbox["y1"] * height))
    x2 = int(round(bbox["x2"] * width))
    y2 = int(round(bbox["y2"] * height))
    x1 = np.clip(x1, 0, width - 1)
    y1 = np.clip(y1, 0, height - 1)
    x2 = np.clip(x2, x1 + 1, width)
    y2 = np.clip(y2, y1 + 1, height)
    return int(x1), int(y1), int(x2), int(y2)


def resize_leaf_keep_aspect_in_roi(leaf_bgra: np.ndarray, roi_w: int, roi_h: int) -> np.ndarray | None:
    """
    패치 종횡비를 유지한 채 ROI 안으로 스케일링한다.
    min_scale~mid_scale에서 랜덤 선택해 크기 다양성을 확보한다.
    """
    src_h, src_w = leaf_bgra.shape[:2]
    if src_w <= 0 or src_h <= 0 or roi_w <= 1 or roi_h <= 1:
        return None

    scale_w = roi_w / float(src_w)
    scale_h = roi_h / float(src_h)
    min_scale = min(scale_w, scale_h)
    max_scale = max(scale_w, scale_h)
    mid_scale = (min_scale + max_scale) * 0.5
    chosen_scale = random.uniform(min_scale, mid_scale)

    dst_w = max(1, int(round(src_w * chosen_scale)))
    dst_h = max(1, int(round(src_h * chosen_scale)))

    interp = cv2.INTER_AREA if dst_w < src_w or dst_h < src_h else cv2.INTER_LINEAR
    resized = cv2.resize(leaf_bgra, (dst_w, dst_h), interpolation=interp)

    # ROI 캔버스 중앙에 배치하고, 범위를 넘는 부분은 잘라서 넣는다.
    canvas = np.zeros((roi_h, roi_w, 4), dtype=np.uint8)
    off_x = (roi_w - dst_w) // 2
    off_y = (roi_h - dst_h) // 2

    dst_x1 = max(0, off_x)
    dst_y1 = max(0, off_y)
    dst_x2 = min(roi_w, off_x + dst_w)
    dst_y2 = min(roi_h, off_y + dst_h)
    if dst_x1 >= dst_x2 or dst_y1 >= dst_y2:
        return None

    src_x1 = max(0, -off_x)
    src_y1 = max(0, -off_y)
    src_x2 = src_x1 + (dst_x2 - dst_x1)
    src_y2 = src_y1 + (dst_y2 - dst_y1)
    canvas[dst_y1:dst_y2, dst_x1:dst_x2] = resized[src_y1:src_y2, src_x1:src_x2]
    return canvas


def composite_leaf(
    bg_img: np.ndarray,
    bbox: dict[str, float],
    leaf_bgra: np.ndarray,
    preset: dict[str, float | int | tuple[int, int]],
) -> tuple[bool, tuple[int, int, int, int] | None]:
    """
    단일 bbox 위치에 패치 1개를 실제로 합성한다.
    반환값:
    - 성공 여부
    - 실제 패치가 차지한 픽셀 bbox(시각화/디버깅용)
    """
    h, w = bg_img.shape[:2]
    # bbox를 살짝 흔들어 항상 같은 위치/크기로 들어가는 것을 방지
    jittered = adjust_bbox_randomly(bbox)
    x1, y1, x2, y2 = bbox_to_pixels(jittered, w, h)
    roi_w, roi_h = x2 - x1, y2 - y1
    if roi_w < 2 or roi_h < 2:
        return False, None

    leaf_resized = resize_leaf_keep_aspect_in_roi(leaf_bgra, roi_w, roi_h)
    if leaf_resized is None:
        return False, None

    # 합성 다양성을 위해 회전
    angle = random.uniform(-30.0, 30.0)
    M = cv2.getRotationMatrix2D((roi_w // 2, roi_h // 2), angle, 1.0)
    rotated = cv2.warpAffine(
        leaf_resized,
        M,
        (roi_w, roi_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0, 0),
    )

    alpha = rotated[:, :, 3]
    if int(alpha.max()) == 0:
        return False, None

    # 가장자리 테두리 아티팩트 완화를 위해 알파를 약하게 침식
    kernel_size = 3 if min(roi_w, roi_h) >= 10 else 1
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    alpha_eroded = cv2.erode(alpha, kernel, iterations=1)

    roi_bg = bg_img[y1:y2, x1:x2]
    leaf_rgb = rotated[:, :, :3]
    # 1) 배경과 밝기/톤 맞춤 2) 화질/열화 보정
    synced_rgb = sync_color_and_lighting(roi_bg, leaf_rgb, alpha_eroded)
    processed_rgb, processed_alpha = quality_match_and_degrade(
        roi_bg,
        synced_rgb,
        alpha_eroded,
        preset,
    )

    if int(processed_alpha.max()) == 0:
        return False, None

    blur_small = int(preset["blend_kernel_small"])
    blur_large = int(preset["blend_kernel_large"])
    # 알파 마스크를 블러해 경계가 자연스럽게 섞이도록 함
    blur_kernel = (blur_large, blur_large) if min(roi_w, roi_h) >= 10 else (blur_small, blur_small)
    mask = cv2.GaussianBlur(processed_alpha, blur_kernel, 0).astype(np.float32) / 255.0
    if float(mask.max()) <= 0.0:
        return False, None

    active = processed_alpha > 0
    if np.any(active):
        ys, xs = np.where(active)
        bbox_px = (
            int(x1 + xs.min()),
            int(y1 + ys.min()),
            int(x1 + xs.max() + 1),
            int(y1 + ys.max() + 1),
        )
    else:
        bbox_px = (int(x1), int(y1), int(x2), int(y2))

    mask_3c = mask[:, :, None]
    # alpha 블렌딩: bg*(1-a) + leaf*a
    blended = roi_bg.astype(np.float32) * (1.0 - mask_3c) + processed_rgb.astype(np.float32) * mask_3c
    bg_img[y1:y2, x1:x2] = np.clip(blended, 0, 255).astype(np.uint8)
    return True, bbox_px


def save_jpg(path: Path, image: np.ndarray) -> None:
    """폴더를 자동 생성하고 JPEG 품질 옵션으로 저장한다."""
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])


def save_bbox_jpg(path: Path, image: np.ndarray, bboxes: list[tuple[int, int, int, int]]) -> None:
    """합성 결과 위에 bbox를 그린 디버그 이미지를 저장한다."""
    vis = image.copy()
    for x1, y1, x2, y2 in bboxes:
        cv2.rectangle(
            vis,
            (int(x1), int(y1)),
            (max(int(x1), int(x2) - 1), max(int(y1), int(y2) - 1)),
            BBOX_COLOR,
            int(BBOX_THICKNESS),
        )
    save_jpg(path, vis)


def main() -> None:
    """
    전체 배치 실행 함수.
    - 배경/질병 데이터 로드
    - 배경 1장당 AUGS_PER_BACKGROUND개 결과 생성
    - 각 결과마다 MIN~MAX 개수의 bbox에 패치 합성
    """
    if RANDOM_SEED is not None:
        random.seed(RANDOM_SEED)
        np.random.seed(RANDOM_SEED)

    if not BACKGROUND_DIR.exists():
        raise FileNotFoundError(f"Background dir not found: {BACKGROUND_DIR}")
    if not DISEASE_RGBA_DIR.exists():
        raise FileNotFoundError(f"Disease RGBA dir not found: {DISEASE_RGBA_DIR}")

    background_pairs = collect_background_pairs(BACKGROUND_DIR)
    if not background_pairs:
        raise RuntimeError("No matched background (.jpg/.jpeg) + .json pairs found.")

    disease_paths = collect_disease_images(DISEASE_RGBA_DIR)
    if not disease_paths:
        raise RuntimeError("No disease images found.")
    preset = get_preset()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    bbox_output_dir = Path(f"{OUTPUT_DIR}_bbox")
    if SAVE_BBOX:
        bbox_output_dir.mkdir(parents=True, exist_ok=True)

    total_saved = 0
    for bg_path, json_path in background_pairs:
        bg = cv2.imread(str(bg_path), cv2.IMREAD_COLOR)
        if bg is None:
            print(f"[SKIP] Cannot read background: {bg_path}")
            continue

        bboxes = load_bboxes(json_path)
        if not bboxes:
            print(f"[SKIP] No valid bboxes: {json_path}")
            continue

        for aug_idx in range(1, AUGS_PER_BACKGROUND + 1):
            out_img = bg.copy()
            placed_bboxes: list[tuple[int, int, int, int]] = []
            # 한 이미지에 합성할 개수를 랜덤하게 정함
            place_count_target = random.randint(MIN_PLACEMENTS, MAX_PLACEMENTS)
            if len(bboxes) >= place_count_target:
                chosen_bboxes = random.sample(bboxes, place_count_target)
            else:
                # bbox 수가 부족하면 중복 허용 샘플링
                chosen_bboxes = random.choices(bboxes, k=place_count_target)

            placed = 0
            for bbox in chosen_bboxes:
                disease_path = random.choice(disease_paths)
                leaf_bgra = load_leaf_bgra(disease_path)
                if leaf_bgra is None:
                    continue
                ok, placed_bbox = composite_leaf(out_img, bbox, leaf_bgra, preset)
                if ok:
                    placed += 1
                    if placed_bbox is not None:
                        placed_bboxes.append(placed_bbox)

            out_name = f"{bg_path.stem}_aug{aug_idx:02d}_n{placed}.jpg"
            out_path = OUTPUT_DIR / out_name
            save_jpg(out_path, out_img)
            if SAVE_BBOX:
                bbox_out_path = bbox_output_dir / out_name
                save_bbox_jpg(bbox_out_path, out_img, placed_bboxes)
            total_saved += 1
            print(f"[OK] {bg_path.name} -> {out_name} (placed: {placed})")

    print(f"Done. Saved {total_saved} composited images to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
