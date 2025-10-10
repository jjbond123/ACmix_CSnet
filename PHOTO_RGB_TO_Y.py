import cv2
from pathlib import Path

# ===== 路径设置 =====
INPUT_DIR  = r'./BSD100'   # 原图所在文件夹
OUTPUT_DIR = r'./BSD100_Y'       # 仅 Y 通道 PNG 输出到这里

# 允许的图片后缀
EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}

Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

count = 0
for p in sorted(Path(INPUT_DIR).iterdir()):
    if p.is_file() and p.suffix.lower() in EXTS:
        img_bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if img_bgr is None:
            print(f'[跳过] 无法读取: {p}')
            continue

        # BGR -> YCrCb，然后取 Y 通道（索引 0）
        ycrcb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2YCrCb)
        Y = ycrcb[:, :, 0]  # uint8, 0..255

        # 保存为 PNG，文件名与原图同名（仅扩展名统一为 .png）
        out_path = Path(OUTPUT_DIR) / f'{p.stem}.png'
        cv2.imwrite(str(out_path), Y)
        count += 1

print(f'✅ 完成：共保存 {count} 张 Y 通道 PNG 到 {OUTPUT_DIR}')
