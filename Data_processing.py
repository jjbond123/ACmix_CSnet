import os
import random
from PIL import Image
import numpy as np

input_dir = 'div2k'          # 原始图像路径
crop_size_hr = 90                     # 高分辨率 patch 尺寸
total_patches = 40000                 # 总 patch 数
save_path = r'div2k.npz'

RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# --- 扫描图像 ---
image_files = [f for f in os.listdir(input_dir)
               if f.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp', '.tif', '.tiff'))]

areas = []
valid_images = []   # [(file_name, w, h)]
for file_name in image_files:
    img_path = os.path.join(input_dir, file_name)
    try:
        with Image.open(img_path).convert('RGB') as img:
            w, h = img.size
        if w >= crop_size_hr and h >= crop_size_hr:
            valid_images.append((file_name, w, h))
            areas.append(w * h)
    except Exception as e:
        print(f"[跳过] {file_name}: {e}")
        continue

if not valid_images:
    raise RuntimeError("没有找到有效尺寸的图像用于裁剪！")

# --- 根据面积分配 patch 数量（按小数部分分配剩余名额） ---
areas = np.array(areas, dtype=np.float64)
ratios = areas / areas.sum()
raw = ratios * total_patches
patches_per_image = np.floor(raw).astype(int)

diff = int(total_patches - patches_per_image.sum())
if diff > 0:
    frac = raw - patches_per_image
    order = np.argsort(-frac)  # 小数部分从大到小
    for idx in order[:diff]:
        patches_per_image[idx] += 1

# --- 开始裁剪 ---
hr_list = []

for (img_idx, (file_name, w, h)) in enumerate(valid_images):
    img_path = os.path.join(input_dir, file_name)
    with Image.open(img_path).convert('RGB') as img:
        y_img = img.convert('YCbCr').split()[0]  # Y 通道（PIL Image, 'L'）
        for _ in range(int(patches_per_image[img_idx])):
            left = random.randint(0, w - crop_size_hr)
            top  = random.randint(0, h - crop_size_hr)
            hr_patch = y_img.crop((left, top, left + crop_size_hr, top + crop_size_hr))
            # 转 float32 [0,1]，并加 channel 维度 -> (1, H, W)
            hr_np = np.expand_dims(np.array(hr_patch, dtype=np.float32) / 255.0, axis=0)
            hr_list.append(hr_np)

# --- 保存为 .npz ---
HR_array = np.stack(hr_list, axis=0)  # (N, 1, 80, 80)
os.makedirs(os.path.dirname(save_path), exist_ok=True)
np.savez_compressed(save_path, HR=HR_array)

print(HR_array.shape)
print(f"✅ 成功保存数据集到 {save_path}")


