#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

try:
    import torch
except Exception as e:
    raise RuntimeError("PyTorch가 필요합니다. torch 설치 후 다시 실행하세요.") from e

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


@dataclass
class Prediction:
    image_path: str
    label: str
    prompt: str
    score: float
    bbox_xyxy: List[float]
    area: int
    mask: Optional[np.ndarray]  # bool(H, W) or None


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def safe_stem(path: Path) -> str:
    return path.stem.replace(" ", "_")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SAM3 자동 라벨링 (YOLO bbox txt + 시각화 저장)")
    parser.add_argument("--input", type=str, required=True, help="입력 이미지 파일 또는 폴더")
    parser.add_argument("--output", type=str, default="./yolo_dataset", help="출력 폴더")

    parser.add_argument(
        "--prompt",
        action="append",
        default=[],
        help=(
            "라벨=프롬프트 형식. 여러 번 사용할 수 있습니다. "
            "예: --prompt erineum_mite='erineum mite damage on grape leaf'"
        ),
    )
    parser.add_argument(
        "--default-prompts",
        action="store_true",
        help="기본 프롬프트 묶음 추가",
    )

    parser.add_argument("--score-thr", type=float, default=0.3, help="confidence threshold")
    parser.add_argument("--min-area", type=int, default=300, help="최소 영역(pixel)")
    parser.add_argument(
        "--max-area-ratio",
        type=float,
        default=0.25,
        help="박스가 이미지 면적에서 차지하는 최대 비율 (0이면 비활성). "
        "예: 0.25면 이미지의 25%를 넘는 박스는 제외",
    )
    parser.add_argument("--dedup-iou", type=float, default=0.5, help="중복 제거 IoU")
    parser.add_argument(
        "--dedup-containment",
        type=float,
        default=0.85,
        help="작은 박스가 큰 박스에 이 비율 이상 포함되면 작은 쪽 제거 (0이면 비활성)",
    )
    parser.add_argument("--max-per-prompt", type=int, default=0, help="프롬프트당 최대 인스턴스 수. 0이면 제한 없음")
    parser.add_argument(
        "--bbox-source",
        type=str,
        default="auto",
        choices=["auto", "box", "mask"],
        help="YOLO 박스를 모델 boxes 결과로 쓸지(mask에서 계산할지) 선택",
    )

    parser.add_argument("--copy-images", action="store_true", help="YOLO images 폴더로 원본 이미지 복사")
    parser.add_argument("--save-dataset-yaml", action="store_true", help="copy-images 사용 시 dataset.yaml 생성")
    parser.add_argument("--vis-suffix", type=str, default="_vis.png", help="시각화 파일 suffix")
    parser.add_argument(
        "--skip-existing-txt",
        action="store_true",
        help="동일 stem의 labels/*.txt 가 이미 존재하면 해당 이미지를 건너뜀",
    )
    parser.add_argument(
        "--debug-print-scores",
        action="store_true",
        help="각 이미지/프롬프트별 top-5 score를 출력해서 threshold 튜닝에 도움",
    )

    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"], help="추론 디바이스")
    parser.add_argument("--checkpoint-path", type=str, default="/mnt/nas1/Datasets_modified/grape_image_generate/sam3/sam3/assets/sam3.pt", help="SAM3 checkpoint(.pt) 경로. 비우면 기본 로더 사용")
    parser.add_argument("--bpe-path", type=str, default="/mnt/nas1/Datasets_modified/grape_image_generate/sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz", help="SAM3 BPE vocab 파일 경로. 비우면 기본 로더 사용")

    return parser.parse_args()


def parse_prompt_entries(entries: Sequence[str], use_default_prompts: bool) -> List[Tuple[str, str]]:
    prompts: List[Tuple[str, str]] = []

    if use_default_prompts:
        prompts.extend(
            [
                # 전략 1: 잎 + 병변 조합으로 묘사
                ("Erineum_Mite", "grape leaf with small raised dots on surface"),
                ("Erineum_Mite", "grape leaf with tiny bumpy spots"),
                ("Erineum_Mite", "grape leaf with mite gall bumps"),

                # 전략 2: 질감 이상 강조
                ("Erineum_Mite", "rough textured area on smooth grape leaf"),
                ("Erineum_Mite", "grape leaf with uneven surface texture"),
            ]
        )

    for entry in entries:
        if "=" not in entry:
            raise ValueError(
                f"잘못된 --prompt 형식: {entry}\n"
                "반드시 라벨=프롬프트 형식이어야 합니다. 예: erineum_mite='erineum mite damage on grape leaf'"
            )
        label, prompt = entry.split("=", 1)
        label = label.strip()
        prompt = prompt.strip().strip('"').strip("'")
        if not label or not prompt:
            raise ValueError(f"빈 라벨 또는 프롬프트가 있습니다: {entry}")
        prompts.append((label, prompt))

    if not prompts:
        raise ValueError("최소 1개 이상의 --prompt 또는 --default-prompts 옵션이 필요합니다.")

    return prompts


def collect_images(input_path: Path) -> List[Path]:
    if input_path.is_file():
        if input_path.suffix.lower() not in IMAGE_EXTS:
            raise ValueError(f"지원하지 않는 이미지 확장자입니다: {input_path.suffix}")
        return [input_path]
    if input_path.is_dir():
        return [p for p in sorted(input_path.rglob("*")) if p.suffix.lower() in IMAGE_EXTS]
    raise FileNotFoundError(f"입력 경로를 찾을 수 없습니다: {input_path}")


def tensor_to_numpy(x):
    if isinstance(x, np.ndarray):
        return x
    if torch.is_tensor(x):
        if x.dtype in (torch.bfloat16, torch.float16):
            x = x.float()
        return x.detach().cpu().numpy()
    return np.asarray(x)


def normalize_masks(masks, image_h: int, image_w: int) -> np.ndarray:
    if masks is None:
        return np.zeros((0, image_h, image_w), dtype=bool)
    masks = tensor_to_numpy(masks)
    if masks.size == 0:
        return np.zeros((0, image_h, image_w), dtype=bool)
    if masks.ndim == 2:
        masks = masks[None, ...]
    elif masks.ndim == 4:
        if masks.shape[1] == 1:
            masks = masks[:, 0, :, :]
        elif masks.shape[-1] == 1:
            masks = masks[..., 0]
    elif masks.ndim != 3:
        raise ValueError(f"예상하지 못한 mask shape: {masks.shape}")
    return masks > 0


def normalize_boxes(boxes) -> np.ndarray:
    if boxes is None:
        return np.zeros((0, 4), dtype=np.float32)
    boxes = tensor_to_numpy(boxes)
    boxes = np.asarray(boxes, dtype=np.float32)
    if boxes.size == 0:
        return np.zeros((0, 4), dtype=np.float32)
    if boxes.ndim == 1:
        boxes = boxes[None, :]
    if boxes.shape[-1] != 4:
        raise ValueError(f"예상하지 못한 box shape: {boxes.shape}")
    return boxes


def normalize_scores(scores) -> np.ndarray:
    if scores is None:
        return np.zeros((0,), dtype=np.float32)
    scores = tensor_to_numpy(scores).astype(np.float32)
    if scores.size == 0:
        return np.zeros((0,), dtype=np.float32)
    if scores.ndim == 0:
        scores = scores[None]
    return scores.reshape(-1)


def bbox_from_mask(mask: np.ndarray) -> List[float]:
    ys, xs = np.where(mask)
    if len(xs) == 0 or len(ys) == 0:
        return [0.0, 0.0, 0.0, 0.0]
    return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]


def sanitize_xyxy(box: Sequence[float], image_w: int, image_h: int) -> List[float]:
    x1, y1, x2, y2 = [float(v) for v in box]
    x1 = min(max(0.0, x1), float(image_w))
    y1 = min(max(0.0, y1), float(image_h))
    x2 = min(max(0.0, x2), float(image_w))
    y2 = min(max(0.0, y2), float(image_h))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return [x1, y1, x2, y2]


def box_area(box: Sequence[float]) -> int:
    x1, y1, x2, y2 = [float(v) for v in box]
    return int(max(0.0, x2 - x1) * max(0.0, y2 - y1))


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    if inter == 0:
        return 0.0
    union = np.logical_or(a, b).sum()
    return float(inter) / float(union) if union > 0 else 0.0


def box_iou(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in box_a]
    bx1, by1, bx2, by2 = [float(v) for v in box_b]

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def box_containment(small: Sequence[float], large: Sequence[float]) -> float:
    sx1, sy1, sx2, sy2 = [float(v) for v in small]
    lx1, ly1, lx2, ly2 = [float(v) for v in large]

    inter_x1 = max(sx1, lx1)
    inter_y1 = max(sy1, ly1)
    inter_x2 = min(sx2, lx2)
    inter_y2 = min(sy2, ly2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h
    if inter <= 0.0:
        return 0.0

    area_small = max(0.0, sx2 - sx1) * max(0.0, sy2 - sy1)
    return inter / area_small if area_small > 0 else 0.0


def mask_containment(small: np.ndarray, large: np.ndarray) -> float:
    area_small = small.sum()
    if area_small == 0:
        return 0.0
    inter = np.logical_and(small, large).sum()
    return float(inter) / float(area_small)


def overlap_for_dedup(pred: Prediction, kept: Prediction) -> float:
    if pred.mask is not None and kept.mask is not None:
        return mask_iou(pred.mask, kept.mask)
    return box_iou(pred.bbox_xyxy, kept.bbox_xyxy)


def is_contained_in(pred: Prediction, kept: Prediction, threshold: float) -> bool:
    if threshold <= 0:
        return False
    pred_area = pred.mask.sum() if pred.mask is not None else box_area(pred.bbox_xyxy)
    kept_area = kept.mask.sum() if kept.mask is not None else box_area(kept.bbox_xyxy)
    if pred_area >= kept_area:
        return False
    if pred.mask is not None and kept.mask is not None:
        return mask_containment(pred.mask, kept.mask) >= threshold
    return box_containment(pred.bbox_xyxy, kept.bbox_xyxy) >= threshold


def xyxy_to_yolo(box_xyxy: Sequence[float], image_w: int, image_h: int) -> Tuple[float, float, float, float]:
    x1, y1, x2, y2 = sanitize_xyxy(box_xyxy, image_w=image_w, image_h=image_h)
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    xc = x1 + bw / 2.0
    yc = y1 + bh / 2.0
    return (
        xc / float(image_w),
        yc / float(image_h),
        bw / float(image_w),
        bh / float(image_h),
    )


def color_from_label(label: str) -> Tuple[int, int, int]:
    seed = sum(ord(c) for c in label)
    return (
        50 + (seed * 37) % 206,
        50 + (seed * 67) % 206,
        50 + (seed * 97) % 206,
    )


def draw_visualization(image_pil: Image.Image, preds: List[Prediction], label_to_class_id: Dict[str, int]) -> Image.Image:
    vis = image_pil.copy().convert("RGB")
    draw = ImageDraw.Draw(vis, "RGBA")
    font = ImageFont.load_default()

    for pred in preds:
        color = color_from_label(pred.label)
        x1, y1, x2, y2 = [int(round(v)) for v in pred.bbox_xyxy]
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)

        class_id = label_to_class_id[pred.label]
        text = f"{class_id}:{pred.label} {pred.score:.2f}"
        try:
            left, top, right, bottom = draw.textbbox((x1, y1), text, font=font)
            text_w = right - left
            text_h = bottom - top
        except Exception:
            text_w = int(len(text) * 7)
            text_h = 14

        text_x1 = x1
        text_y1 = max(0, y1 - text_h - 4)
        text_x2 = min(vis.width, text_x1 + text_w + 6)
        text_y2 = min(vis.height, text_y1 + text_h + 4)
        draw.rectangle([text_x1, text_y1, text_x2, text_y2], fill=(*color, 180))
        draw.text((text_x1 + 3, text_y1 + 2), text, fill=(255, 255, 255), font=font)

    return vis


def build_sam3_processor(device: str = "auto", checkpoint_path: str = "", bpe_path: str = ""):
    try:
        import sam3.model_builder as sam3_model_builder
        from sam3.model_builder import build_sam3_image_model
        from sam3.model.sam3_image_processor import Sam3Processor
    except Exception as e:
        raise ImportError(
            "sam3 패키지를 import할 수 없습니다.\n"
            "공식 repo를 clone 한 뒤 해당 폴더에서 `pip install -e .`로 설치했는지 확인하세요."
        ) from e

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    builder_file = getattr(sam3_model_builder, "__file__", None)
    asset_dir = None
    if builder_file:
        asset_dir = Path(builder_file).resolve().parent / "assets"

    resolved_bpe_path = bpe_path
    if not resolved_bpe_path and asset_dir is not None:
        candidate = asset_dir / "bpe_simple_vocab_16e6.txt.gz"
        if candidate.exists():
            resolved_bpe_path = str(candidate)

    resolved_checkpoint_path = checkpoint_path
    if not resolved_checkpoint_path and asset_dir is not None:
        candidate = asset_dir / "sam3.pt"
        if candidate.exists():
            resolved_checkpoint_path = str(candidate)

    kwargs = {"device": device}
    if resolved_checkpoint_path:
        kwargs["checkpoint_path"] = resolved_checkpoint_path
    if resolved_bpe_path:
        kwargs["bpe_path"] = resolved_bpe_path

    try:
        model = build_sam3_image_model(**kwargs)
    except TypeError:
        kwargs.pop("device", None)
        model = build_sam3_image_model(**kwargs)
    except Exception as e:
        extra = []
        if asset_dir is not None:
            extra.append(f"- 추정 assets 경로: {asset_dir}")
            extra.append(f"- 자동 추정 bpe_path: {resolved_bpe_path or '찾지 못함'}")
            extra.append(f"- 자동 추정 checkpoint_path: {resolved_checkpoint_path or '찾지 못함'}")
        raise RuntimeError(
            "SAM3 모델 로딩에 실패했습니다.\n"
            "1) Hugging Face access 승인\n"
            "2) `hf auth login` 완료\n"
            "3) 필요 시 --checkpoint-path 와 --bpe-path 직접 지정\n"
            + ("\n" + "\n".join(extra) if extra else "")
        ) from e

    return Sam3Processor(model)


def choose_bbox(
    bbox_source: str,
    idx: int,
    boxes: np.ndarray,
    masks: np.ndarray,
    image_w: int,
    image_h: int,
) -> Tuple[List[float], Optional[np.ndarray]]:
    mask = masks[idx].astype(bool) if idx < len(masks) else None
    box_from_model = boxes[idx].tolist() if idx < len(boxes) else None
    box_from_mask = bbox_from_mask(mask) if mask is not None else None

    chosen: Optional[List[float]] = None
    if bbox_source == "box":
        chosen = box_from_model if box_from_model is not None else box_from_mask
    elif bbox_source == "mask":
        chosen = box_from_mask if box_from_mask is not None else box_from_model
    else:
        chosen = box_from_model if box_from_model is not None and box_area(box_from_model) > 0 else box_from_mask

    if chosen is None:
        chosen = [0.0, 0.0, 0.0, 0.0]

    chosen = sanitize_xyxy(chosen, image_w=image_w, image_h=image_h)
    return chosen, mask


def run_sam3_on_image(
    processor,
    image_path: Path,
    prompts: List[Tuple[str, str]],
    score_thr: float,
    min_area: int,
    max_area_ratio: float,
    dedup_iou: float,
    dedup_containment: float,
    max_per_prompt: int = 0,
    bbox_source: str = "auto",
    debug_print_scores: bool = False,
) -> Tuple[Image.Image, List[Prediction]]:
    image_pil = Image.open(image_path).convert("RGB")
    image_h, image_w = image_pil.height, image_pil.width
    image_area = float(image_w * image_h)
    max_area_px = int(image_area * max_area_ratio) if max_area_ratio > 0 else 0

    device_type = "cuda" if torch.cuda.is_available() else "cpu"
    all_preds: List[Prediction] = []

    with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
        state = processor.set_image(image_pil)

        for label, prompt in prompts:
            output = processor.set_text_prompt(state=state, prompt=prompt)
            masks = normalize_masks(output.get("masks"), image_h=image_h, image_w=image_w)
            boxes = normalize_boxes(output.get("boxes"))
            scores = normalize_scores(output.get("scores"))

            candidate_count = max(len(scores), len(boxes), len(masks))

            if debug_print_scores:
                if len(scores) > 0:
                    top_scores = sorted(scores.tolist(), reverse=True)[:5]
                    print(f"  [{image_path.name}] '{prompt}' "
                          f"-> candidates={candidate_count}, top5={[f'{s:.3f}' for s in top_scores]}")
                else:
                    print(f"  [{image_path.name}] '{prompt}' -> candidates=0")

            if candidate_count == 0:
                continue

            order = np.argsort(-scores) if len(scores) > 0 else np.arange(candidate_count)
            kept_for_prompt = 0

            for idx in order:
                score = float(scores[idx]) if idx < len(scores) else 1.0
                if score < score_thr:
                    continue

                bbox_xyxy, mask = choose_bbox(
                    bbox_source=bbox_source,
                    idx=int(idx),
                    boxes=boxes,
                    masks=masks,
                    image_w=image_w,
                    image_h=image_h,
                )

                area = int(mask.sum()) if mask is not None else box_area(bbox_xyxy)
                if area < min_area:
                    continue
                if box_area(bbox_xyxy) <= 0:
                    continue

                if max_area_px > 0 and box_area(bbox_xyxy) > max_area_px:
                    continue

                all_preds.append(
                    Prediction(
                        image_path=str(image_path),
                        label=label,
                        prompt=prompt,
                        score=score,
                        bbox_xyxy=bbox_xyxy,
                        area=area,
                        mask=mask,
                    )
                )
                kept_for_prompt += 1
                if max_per_prompt > 0 and kept_for_prompt >= max_per_prompt:
                    break

    all_preds.sort(key=lambda p: p.score, reverse=True)
    deduped: List[Prediction] = []
    for pred in all_preds:
        if any(overlap_for_dedup(pred, kept) >= dedup_iou for kept in deduped):
            continue
        if dedup_containment > 0 and any(
            is_contained_in(pred, kept, dedup_containment) for kept in deduped
        ):
            continue
        deduped.append(pred)

    return image_pil, deduped


def save_yolo_label_txt(
    preds: List[Prediction],
    image_w: int,
    image_h: int,
    label_to_class_id: Dict[str, int],
    output_path: Path,
) -> int:
    lines: List[str] = []
    for pred in preds:
        class_id = label_to_class_id[pred.label]
        xc, yc, bw, bh = xyxy_to_yolo(pred.bbox_xyxy, image_w=image_w, image_h=image_h)
        if bw <= 0.0 or bh <= 0.0:
            continue
        lines.append(f"{class_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return len(lines)


def save_classes_txt(output_path: Path, class_names: List[str]) -> None:
    with open(output_path, "w", encoding="utf-8") as f:
        for name in class_names:
            f.write(f"{name}\n")


def save_dataset_yaml(output_path: Path, class_names: List[str]) -> None:
    lines = [
        f"path: {output_path.parent.resolve()}",
        "train: images",
        "val: images",
        f"nc: {len(class_names)}",
        "names:",
    ]
    for idx, name in enumerate(class_names):
        lines.append(f"  {idx}: {name}")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def copy_image(src: Path, dst: Path) -> None:
    ensure_dir(dst.parent)
    shutil.copy2(str(src), str(dst))


def main() -> None:
    args = parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output)
    labels_dir = output_dir / "labels"
    vis_dir = output_dir / "visualizations"
    images_dir = output_dir / "images"

    ensure_dir(output_dir)
    ensure_dir(labels_dir)
    ensure_dir(vis_dir)
    if args.copy_images:
        ensure_dir(images_dir)

    prompts = parse_prompt_entries(args.prompt, args.default_prompts)
    image_paths = collect_images(input_path)
    if not image_paths:
        raise RuntimeError(f"처리할 이미지가 없습니다: {input_path}")

    print("[INFO] prompts:")
    for label, prompt in prompts:
        print(f"  - {label} = {prompt}")
    print(f"[INFO] score-thr={args.score_thr}, min-area={args.min_area}, "
          f"max-area-ratio={args.max_area_ratio}, "
          f"dedup-iou={args.dedup_iou}, dedup-containment={args.dedup_containment}")

    print("[INFO] SAM3 로딩 중...")
    processor = build_sam3_processor(
        device=args.device,
        checkpoint_path=args.checkpoint_path,
        bpe_path=args.bpe_path,
    )

    unique_labels: List[str] = []
    for label, _ in prompts:
        if label not in unique_labels:
            unique_labels.append(label)
    label_to_class_id = {label: idx for idx, label in enumerate(unique_labels)}

    total_instances = 0
    total_label_lines = 0
    skipped_images = 0
    processed_images = 0

    for image_path in tqdm(image_paths, desc="processing"):
        stem = safe_stem(image_path)
        label_txt_path = labels_dir / f"{stem}.txt"

        if args.skip_existing_txt and label_txt_path.exists():
            skipped_images += 1
            continue

        image_pil, preds = run_sam3_on_image(
            processor=processor,
            image_path=image_path,
            prompts=prompts,
            score_thr=args.score_thr,
            min_area=args.min_area,
            max_area_ratio=args.max_area_ratio,
            dedup_iou=args.dedup_iou,
            dedup_containment=args.dedup_containment,
            max_per_prompt=args.max_per_prompt,
            bbox_source=args.bbox_source,
            debug_print_scores=args.debug_print_scores,
        )

        label_count = save_yolo_label_txt(
            preds=preds,
            image_w=image_pil.width,
            image_h=image_pil.height,
            label_to_class_id=label_to_class_id,
            output_path=label_txt_path,
        )

        vis_image = draw_visualization(
            image_pil=image_pil,
            preds=preds,
            label_to_class_id=label_to_class_id,
        )
        vis_image.save(vis_dir / f"{stem}{args.vis_suffix}")

        if args.copy_images:
            copy_image(image_path, images_dir / image_path.name)

        total_instances += len(preds)
        total_label_lines += label_count
        processed_images += 1

    save_classes_txt(output_dir / "classes.txt", unique_labels)

    if args.save_dataset_yaml:
        if args.copy_images:
            save_dataset_yaml(output_dir / "dataset.yaml", unique_labels)
        else:
            print("[WARN] --save-dataset-yaml 은 --copy-images 와 함께 쓰는 것을 권장합니다. 이번 실행에서는 dataset.yaml 생성을 건너뜁니다.")

    print("\n[완료]")
    print(f"- 전체 이미지 수: {len(image_paths)}")
    print(f"- 실제 처리 이미지 수: {processed_images}")
    if args.skip_existing_txt:
        print(f"- 스킵 이미지 수(txt 존재): {skipped_images}")
    print(f"- 예측 수: {total_instances}")
    print(f"- YOLO 라인 수: {total_label_lines}")
    print(f"- labels: {labels_dir.resolve()}")
    print(f"- visualizations: {vis_dir.resolve()}")
    print(f"- classes.txt: {(output_dir / 'classes.txt').resolve()}")
    if args.copy_images:
        print(f"- images: {images_dir.resolve()}")
    if args.save_dataset_yaml and args.copy_images:
        print(f"- dataset.yaml: {(output_dir / 'dataset.yaml').resolve()}")


if __name__ == "__main__":
    main()
