# pip install pillow
from PIL import Image, ImageDraw
from pathlib import Path

def zoom_panel_no_scale(
    img_path,
    out_path="panel.png",
    roi_rel=(0.0, 0.0, 0.15, 0.15),  # ROI 在原图中的相对位置与大小 (x_rel, y_rel, w_rel, h_rel)
    bottom_width_ratio=1.0,            # 底部放大图占原图宽度的比例 (<=1.0, 1.0 表示等宽)
    margin=12,                         # 原图与放大图之间的间距（像素）
    border_px=None,                    # 红线宽度（像素）；None 则用比例自动计算
    border_frac=0.006,                 # 红线宽度相对 min(W,H) 的比例（当 border_px=None 时生效）
    color=(220, 20, 20),               # 红线颜色
    bg=(255, 255, 255)                 # 画布背景色（白色）
):
    im = Image.open(img_path).convert("RGB")
    W, H = im.size

    # ---- 1) 由比例得到 ROI 的像素坐标（保持原图坐标系，不缩放原图） ----
    x_rel, y_rel, w_rel, h_rel = roi_rel
    rw = max(1, int(round(w_rel * W)))
    rh = max(1, int(round(h_rel * H)))
    rx0 = int(round(x_rel * W))
    ry0 = int(round(y_rel * H))
    rx1, ry1 = rx0 + rw, ry0 + rh
    # 避免越界
    rx0 = max(0, min(rx0, W - 1))
    ry0 = max(0, min(ry0, H - 1))
    rx1 = max(1, min(rx1, W))
    ry1 = max(1, min(ry1, H))
    # 再次保证宽高
    rw, rh = rx1 - rx0, ry1 - ry0

    # ---- 2) 底部放大图尺寸：等比缩放 ROI，默认铺满原图宽度的一部分 ----
    bw = int(round(W * bottom_width_ratio))
    bw = max(1, min(bw, W))
    bh = int(round(bw * rh / rw))  # 保持 ROI 长宽比不变（不形变）

    # ---- 3) 组合画布：上方贴原图（1:1），下方贴放大图 ----
    canvas = Image.new("RGB", (W, H + margin + bh), bg)
    canvas.paste(im, (0, 0))

    roi = im.crop((rx0, ry0, rx1, ry1))
    zoom = roi.resize((bw, bh), Image.Resampling.BICUBIC)
    xoff = (W - bw) // 2  # 居中放置
    canvas.paste(zoom, (xoff, H + margin))

    # ---- 4) 画红框：原图上的 ROI 框 + 底部放大图外框 ----
    draw = ImageDraw.Draw(canvas)
    border = border_px if border_px is not None else max(2, int(round(border_frac * min(W, H))))
    draw.rectangle([rx0, ry0, rx1-1, ry1-1], outline=color, width=border)               # 顶部红框（原图上）
    draw.rectangle([xoff, H + margin, xoff + bw - 1, H + margin + bh - 1], outline=color, width=border)  # 底部外框

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, dpi=(300, 300))
    print(f"Saved → {out_path}")

# ================= 使用示例 =================
# 不改变原图比例；红框大小/位置用“比例”控制
zoom_panel_no_scale(
    img_path=r"D:\SR_net\SR_L4\photo_butterfly\butterfly.png",         # ← 你的原图
    out_path=r"D:\SR_net\SR_L4\photo_butterfly\butterfly_annotated.png",
    roi_rel=(0.0, 0.0, 0.21, 0.28), # x、y、宽、 高 的比例（针对原图宽高）
    bottom_width_ratio=1.0,           # 放大图等宽原图；可设 0.9 等
    margin=0,
    border_px=None,                   # 也可写绝对像素，比如 4
    border_frac=0.005,                # 红线粗细随图尺寸自适应
)
