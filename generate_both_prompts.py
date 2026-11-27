from pathlib import Path
import csv
import os
import time

from google import genai
from google.genai import types
from io import BytesIO

from PIL import Image as PILImage

PROMPT_15_30 = """
Edit the provided image directly. This is an image editing / compositing task, not a new image generation task.

Apply early-stage gray mold (Botrytis cinerea) symptoms only onto already existing visible grape berries in the original image.

Do not create any new grape berries, new grape clusters, or new vine structures. Do not invent additional grapes in empty spaces. Do not replace the existing clusters with newly generated ones. Preserve the original number, position, size, shape, perspective, and arrangement of all visible grape clusters and berries exactly as they are.

Only modify a very limited subset of the already visible grape berries. Affect only about 2% to 3% of the visible grape berries in the image. Keep nearly all berries healthy and unchanged.

Treat infection strictly at the individual berry level. Apply symptoms only to selected existing single berries or a very small number of touching existing berries. Do not turn the whole cluster into a diseased mass.

The symptoms must appear directly on the surface of the existing grape berries. Every infected area must follow the curved skin of the berry and remain attached to the berry surface. The mold must look composited onto the visible berry skin, not like a newly generated round object.

Show biologically plausible early Botrytis infection: slight dulling of the berry skin, faint gray-brown to tan-gray discoloration, mild surface decay, and a very thin trace of soft gray fungal growth.

At this viewing distance, the symptom should read mainly as a tiny soft gray-brown matte infected patch on the berry surface. Keep the infected area small, irregular, and surface-attached. The patch shape should be softly uneven and partial, not a clean circle, not a flat disk, and not a pasted round sticker.

Do not create perfectly round mold spots, circular stickers, target shapes, floating blobs, or separate round mold objects. Do not create new grape-like spheres.

Because the berries are small in the image, do not render thick cotton-like fungus, long fibers, or fluffy woolly masses. The disease should appear as subtle dusty gray-brown surface growth integrated into the existing berry skin.

Use restrained low-saturation colors only: pale ash-gray, dusty gray, muted taupe-gray, faint gray-brown, and soft tan-brown. Avoid bright white, bright silver, blue-gray, neon tones, or high contrast.

Preserve all healthy berries, leaves, stems, tendrils, trellis wires, trunk, grass, soil, lighting, shadows, blur level, camera angle, composition, and background exactly as they are.

Output exactly 1 clean edited image with no annotations.
""".strip()

PROMPT_25_45 = """
Edit the provided image directly. This is an image editing / compositing task, not a new image generation task.

Apply late-stage gray mold (Botrytis cinerea) symptoms only onto already existing visible grape berries in the original image.

Do not create any new grape berries, new grape clusters, or new vine structures. Do not invent additional grapes in empty spaces. Do not replace or regenerate the existing grape clusters. Preserve the original number, position, size, shape, perspective, and arrangement of all visible grape clusters and berries exactly as they are.

Only modify a limited subset of the already visible grape berries. Affect only about 5% to 8% of the visible grape berries in the image. Keep the majority of berries healthy and unchanged.

Treat infection strictly at the individual berry level. Apply symptoms only to selected existing berries. A few adjacent existing berries may both be infected, but do not transform the whole cluster into a newly generated diseased bunch.

The symptoms must appear directly on the surface of existing grape berries and must follow the berry curvature. Every infected patch should read as a surface-attached mold-and-decay area on the original berry skin, not as a separate round object.

Show biologically plausible late-stage Botrytis infection: visible gray fungal growth on parts of selected berries, with some infected berries appearing duller, softened, slightly collapsed, or slightly shriveled. Add muted brown to brownish-purple decay beneath or around the mold, but keep the symptoms localized to the selected existing berries only.

The fungal growth must be patchy, irregular, soft, and attached to the berry surface. Do not make the mold appear as a clean circular disk, a pasted sticker, or a newly generated spherical object. Do not create extra grape-like shapes.

Use realistic low-saturation ash-gray, dusty gray, gray-brown, muted taupe-gray, and subtle brown decay tones. Avoid bright white mold, blue mold, neon colors, and high-contrast artificial patches.

Do not create exaggerated cotton-like masses or thick woolly fungus. Do not create floating fluffy blobs, repeated copy-paste patches, or broad artificial mold blankets.

Preserve all healthy berries, leaves, stems, tendrils, trellis wires, trunk, grass, soil, canopy structure, lighting, shadows, camera angle, composition, blur level, and background exactly as they are.

Output exactly 1 clean edited image with no annotations.
""".strip()

# 프롬프트 목록: 모든 이미지에 두 프롬프트 모두 적용
PROMPTS = [
    (PROMPT_15_30, "15_30"),
    (PROMPT_25_45, "25_45"),
]

INPUT_DIR = Path("/mnt/nas1/Datasets_modified/grape_image_generate/nanobanana/")
OUTPUT_DIR = Path("/mnt/nas1/Datasets_modified/grape_image_generate/john/")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "gemini-3.1-flash-image-preview"
MAX_IMAGES = None                # 전체 처리하려면 None, 일부만 테스트하려면 숫자
OVERWRITE = False                # 기존 결과 덮어쓰기 여부

MAX_RETRIES = 5
BASE_RETRY_WAIT_SEC = 3
SUCCESS_WAIT_SEC = 0.5
USE_IMAGE_CONFIG = False

ALLOWED_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])


def get_image_files(folder, limit=None):
    if not folder.exists():
        raise FileNotFoundError(f"입력 폴더가 없습니다: {folder}")

    files = [
        p for p in sorted(folder.iterdir())
        if p.is_file() and p.suffix.lower() in ALLOWED_EXTS
    ]
    return files if limit is None else files[:limit]


def make_output_filename(image_path, prompt_tag):
    """프롬프트 태그를 파일명에 포함하여 구분"""
    return f"{image_path.stem}_{prompt_tag}.jpg"


def extract_generated_image(response):
    for part in (getattr(response, "parts", None) or []):
        try:
            img = part.as_image()
        except Exception:
            img = None
        if img is not None:
            return img

    for candidate in (getattr(response, "candidates", None) or []):
        content = getattr(candidate, "content", None)
        for part in (getattr(content, "parts", None) or []):
            try:
                img = part.as_image()
            except Exception:
                img = None
            if img is not None:
                return img

    return None


def generate_one(image_path, prompt):
    with PILImage.open(image_path) as im:
        input_image = im.convert("RGB")

    config_kwargs = {
        "response_modalities": ["IMAGE"],
    }

    if USE_IMAGE_CONFIG:
        config_kwargs["image_config"] = types.ImageConfig(
            aspect_ratio="3:2",
            image_size="2K",
        )

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=[prompt, input_image],
        config=types.GenerateContentConfig(**config_kwargs),
    )

    generated_image = extract_generated_image(response)
    if generated_image is None:
        raise RuntimeError("응답에서 이미지가 생성되지 않았습니다.")

    return generated_image


def get_source_image_info(src_path):
    with PILImage.open(src_path) as src:
        return {
            "size": src.size,
            "exif": src.info.get("exif"),
            "icc_profile": src.info.get("icc_profile"),
            "dpi": src.info.get("dpi"),
        }


def to_pil_image(img_obj):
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


def save_as_jpg(img_obj, out_file, src_path):
    src_info = get_source_image_info(src_path)

    im = to_pil_image(img_obj).convert("RGB")
    resampling = getattr(PILImage, "Resampling", PILImage)

    if im.size != src_info["size"]:
        im = im.resize(src_info["size"], resampling.LANCZOS)

    save_kwargs = {
        "format": "JPEG",
        "quality": 100,
        "subsampling": 0,
        "optimize": False,
    }

    if src_info["exif"]:
        save_kwargs["exif"] = src_info["exif"]
    if src_info["icc_profile"]:
        save_kwargs["icc_profile"] = src_info["icc_profile"]
    if src_info["dpi"]:
        save_kwargs["dpi"] = src_info["dpi"]

    im.save(out_file, **save_kwargs)


def process_one(image_path, prompt, prompt_tag, task_idx, total_tasks):
    out_name = make_output_filename(image_path, prompt_tag)
    out_file = OUTPUT_DIR / out_name

    if out_file.exists() and not OVERWRITE:
        print(f"[{task_idx}/{total_tasks}] 건너뜀(이미 존재, prompt={prompt_tag}): {out_name}")
        return "skipped", prompt_tag, None

    last_error = None

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            result_img = generate_one(image_path, prompt)
            save_as_jpg(result_img, out_file, image_path)
            print(f"[{task_idx}/{total_tasks}] 저장 완료 (prompt={prompt_tag}): {out_name}")
            if SUCCESS_WAIT_SEC > 0:
                time.sleep(SUCCESS_WAIT_SEC)
            return "saved", prompt_tag, None

        except Exception as e:
            last_error = str(e)
            wait_sec = BASE_RETRY_WAIT_SEC * attempt
            print(f"[{task_idx}/{total_tasks}] 실패 {attempt}/{MAX_RETRIES} (prompt={prompt_tag}): {image_path.name} -> {e}")
            if attempt < MAX_RETRIES:
                time.sleep(wait_sec)

    return "failed", prompt_tag, last_error


def write_manifest(image_files):
    manifest_file = OUTPUT_DIR / "prompt_manifest.csv"
    with manifest_file.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["task_index", "filename", "prompt_tag", "output_filename"])

        task_idx = 0
        for image_path in image_files:
            for _, prompt_tag in PROMPTS:
                task_idx += 1
                out_name = make_output_filename(image_path, prompt_tag)
                writer.writerow([task_idx, image_path.name, prompt_tag, out_name])

    return manifest_file


def main():
    # image_files = get_image_files(INPUT_DIR, MAX_IMAGES)
    target = INPUT_DIR / "DJI_20250903073321_0001_3_3.jpg"
    image_files = [target]
    num_images = len(image_files)
    total_tasks = num_images * len(PROMPTS)

    if num_images == 0:
        print(f"처리할 이미지가 없습니다: {INPUT_DIR}")
        return

    manifest_file = write_manifest(image_files)

    print(f"입력 폴더: {INPUT_DIR}")
    print(f"저장 폴더: {OUTPUT_DIR}")
    print(f"입력 이미지: {num_images}장")
    print(f"프롬프트 수: {len(PROMPTS)}개 (15_30, 25_45)")
    print(f"총 생성 작업: {total_tasks}건 ({num_images}장 × {len(PROMPTS)}프롬프트)")
    print(f"manifest 저장: {manifest_file}")
    print(f"OVERWRITE={OVERWRITE}, USE_IMAGE_CONFIG={USE_IMAGE_CONFIG}")
    print()

    saved = 0
    skipped = 0
    failed = 0
    failed_items = []

    task_idx = 0
    for image_path in image_files:
        for prompt, prompt_tag in PROMPTS:
            task_idx += 1
            status, ptag, error_msg = process_one(
                image_path, prompt, prompt_tag, task_idx, total_tasks
            )
            if status == "saved":
                saved += 1
            elif status == "skipped":
                skipped += 1
            else:
                failed += 1
                failed_items.append((task_idx, image_path.name, ptag, error_msg))

    if failed_items:
        failed_csv = OUTPUT_DIR / "failed_items.csv"
        with failed_csv.open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["task_index", "filename", "prompt_tag", "error"])
            writer.writerows(failed_items)
        print(f"실패 목록 저장: {failed_csv}")

    print("\n=== 완료 ===")
    print(f"총 작업: {total_tasks}")
    print(f"성공: {saved}")
    print(f"건너뜀: {skipped}")
    print(f"실패: {failed}")


if __name__ == "__main__":
    main()
