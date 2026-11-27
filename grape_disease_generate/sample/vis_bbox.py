# visualize_bbox.py
import json
from pathlib import Path
from PIL import Image, ImageDraw

# 1) 경로 변수 지정
json_path = "/home/dennis/grape_disease_generate/original_data/background/DJI_20250820112225_0040_2_1.json"
image_path = "/home/dennis/grape_disease_generate/original_data/background/DJI_20250820112225_0040_2_1.jpg"

# 2) bbox 로드
with open(json_path, "r", encoding="utf-8") as f:
    data = json.load(f)

bboxes = data.get("bboxes", [])

# 3) 이미지 열기
img = Image.open(image_path).convert("RGB")
draw = ImageDraw.Draw(img)
w, h = img.size

# 4) bbox 그리기
line_width = max(2, min(w, h) // 300)

for box in bboxes:
    x1, y1, x2, y2 = box["x1"], box["y1"], box["x2"], box["y2"]

    # 0~1 정규화 좌표면 픽셀 좌표로 변환
    if max(x1, y1, x2, y2) <= 1.0:
        x1, y1, x2, y2 = x1 * w, y1 * h, x2 * w, y2 * h

    draw.rectangle([x1, y1, x2, y2], outline=(255, 0, 0), width=line_width)

# 5) 원본 이미지와 같은 경로에 저장
img_path = Path(image_path)
output_path = img_path.with_name(f"{img_path.stem}_bbox{img_path.suffix}")
img.save(output_path)

print(f"Saved: {output_path}")