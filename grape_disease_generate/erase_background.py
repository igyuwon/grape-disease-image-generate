from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms
from transformers import AutoModelForImageSegmentation

# Optional: AVIF/HEIF 디코더가 설치되어 있으면 자동 활성화
try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
except Exception:
    pass

# =========================
# 경로/옵션 설정
# =========================
INPUT_DIR = Path("/home/kevin/grape_disease_generate/original_data/disease/colomerus_vitis")
OUTPUT_DIR = Path("/home/kevin/grape_disease_generate/processed_data/no_background/colomerus_vitis_rgba")

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".webp", ".png", ".avif"}
RECURSIVE_SEARCH = False
OVERWRITE_EXISTING = True

MODEL_NAME = "ZhengPeng7/BiRefNet"


def collect_image_paths(input_dir: Path, recursive: bool) -> list[Path]:
    if recursive:
        candidates = input_dir.rglob("*")
    else:
        candidates = input_dir.iterdir()
    return sorted(
        p for p in candidates if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def get_output_path(target_dir: Path, stem: str) -> Path:
    base = target_dir / f"{stem}.png"
    if OVERWRITE_EXISTING or not base.exists():
        return base

    idx = 1
    while True:
        candidate = target_dir / f"{stem}_{idx}.png"
        if not candidate.exists():
            return candidate
        idx += 1


def make_output_stem(image_path: Path, input_dir: Path) -> str:
    relative = image_path.relative_to(input_dir)
    name_without_ext = "__".join(relative.with_suffix("").parts)
    ext_name = image_path.suffix.lower().lstrip(".")
    return f"{name_without_ext}__{ext_name}"


def remove_background_to_rgba(
    input_image: Image.Image,
    model: AutoModelForImageSegmentation,
    transform: transforms.Compose,
    device: str,
    model_dtype: torch.dtype,
) -> np.ndarray:
    rgb_image = input_image.convert("RGB")
    original_size = rgb_image.size  # (width, height)

    # 1) 전처리
    with torch.no_grad():
        input_tensor = transform(rgb_image).unsqueeze(0).to(
            device=device,
            dtype=model_dtype,
        )

        # 2) 추론
        preds = model(input_tensor)[-1].sigmoid().cpu()
        pred_mask = preds.squeeze()
        if pred_mask.ndim == 3:
            pred_mask = pred_mask[0]
        pred_mask = pred_mask.to(torch.float32).numpy()
        mask = cv2.resize(pred_mask, original_size, interpolation=cv2.INTER_LINEAR)

    # 3) 합성 (RGBA)
    mask = np.clip(mask, 0.0, 1.0)
    alpha = (mask * 255).astype(np.uint8)
    r, g, b = cv2.split(np.array(rgb_image))
    return cv2.merge([b, g, r, alpha])  # OpenCV는 BGR(A) 순서


def save_rgba(rgba_image: np.ndarray, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), rgba_image)


def main() -> None:
    if not INPUT_DIR.exists() or not INPUT_DIR.is_dir():
        raise FileNotFoundError(f"입력 폴더를 찾을 수 없습니다: {INPUT_DIR}")

    image_paths = collect_image_paths(INPUT_DIR, RECURSIVE_SEARCH)
    if not image_paths:
        print(f"처리할 이미지가 없습니다: {INPUT_DIR}")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForImageSegmentation.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
    ).to(device).eval()
    if device == "cpu":
        model = model.float()
    model_dtype = next(model.parameters()).dtype

    transform = transforms.Compose(
        [
            transforms.Resize((1024, 1024)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    processed = 0
    skipped = 0

    for image_path in image_paths:
        try:
            with Image.open(image_path) as input_image:
                rgba = remove_background_to_rgba(
                    input_image,
                    model,
                    transform,
                    device,
                    model_dtype,
                )
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            skipped += 1
            print(f"[SKIP] {image_path} ({exc})")
            continue

        output_stem = make_output_stem(image_path, INPUT_DIR)
        out_path = get_output_path(OUTPUT_DIR, output_stem)
        save_rgba(rgba, out_path)

        processed += 1
        print(f"[OK] {image_path.name} -> {out_path.name}")

    print(
        f"완료: 총 {len(image_paths)}개 중 {processed}개 처리, {skipped}개 스킵 "
        f"(저장 경로: {OUTPUT_DIR})"
    )


if __name__ == "__main__":
    main()
