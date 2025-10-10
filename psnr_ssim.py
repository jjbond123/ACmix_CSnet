import os, math
import numpy as np

# 可选：若你已有这些就删掉这两行
IMG_EXTS = {'.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff'}
def _read_gray01(path):
    """读入为 float64 的二维灰度数组，范围[0,1]。你已有的话可用你自己的实现。"""
    from PIL import Image
    return np.asarray(Image.open(path).convert('L'), dtype=np.float64) / 255.0


# ---------- 1) 单张灰度 SSIM（[0,1]） ----------
def _gaussian_kernel_1d(size=11, sigma=1.5):
    ax = np.arange(size) - size // 2
    k = np.exp(-(ax * ax) / (2.0 * sigma * sigma))
    k /= k.sum()
    return k.astype(np.float64)

def _separable_gaussian_filter(img, k1d):
    """纯 numpy 的可分离高斯滤波，反射填充。img 为 2D float64。"""
    p = len(k1d) // 2
    # 先水平方向
    hpad = np.pad(img, ((0, 0), (p, p)), mode='reflect')
    hconv = np.apply_along_axis(lambda m: np.convolve(m, k1d, mode='valid'), axis=1, arr=hpad)
    # 再垂直方向
    vpad = np.pad(hconv, ((p, p), (0, 0)), mode='reflect')
    vconv = np.apply_along_axis(lambda m: np.convolve(m, k1d, mode='valid'), axis=0, arr=vpad)
    return vconv

def _ssim_gray_np(x, y, data_range=1.0, win_size=11, sigma=1.5, K1=0.01, K2=0.03):
    x = x.astype(np.float64)
    y = y.astype(np.float64)
    k1d = _gaussian_kernel_1d(win_size, sigma)
    mu_x = _separable_gaussian_filter(x, k1d)
    mu_y = _separable_gaussian_filter(y, k1d)

    mu_x2  = mu_x * mu_x
    mu_y2  = mu_y * mu_y
    mu_xy  = mu_x * mu_y
    sigma_x2 = _separable_gaussian_filter(x * x, k1d) - mu_x2
    sigma_y2 = _separable_gaussian_filter(y * y, k1d) - mu_y2
    sigma_xy = _separable_gaussian_filter(x * y, k1d) - mu_xy

    # 数值稳定
    sigma_x2 = np.maximum(sigma_x2, 0.0)
    sigma_y2 = np.maximum(sigma_y2, 0.0)

    C1 = (K1 * data_range) ** 2
    C2 = (K2 * data_range) ** 2

    num = (2 * mu_xy + C1) * (2 * sigma_xy + C2)
    den = (mu_x2 + mu_y2 + C1) * (sigma_x2 + sigma_y2 + C2)
    ssim_map = num / den
    return float(ssim_map.mean())

def ssim_gray(ref, pred, data_range=1.0, win_size=11, sigma=1.5):
    """
    计算单张灰度图的 SSIM，输入为二维 np.ndarray 且范围[0,1]。
    若装了 scikit-image，会优先使用其实现。
    """
    try:
        # skimage >=0.19: 使用 channel_axis=None；开启高斯权重以对齐常见设置
        from skimage.metrics import structural_similarity as sk_ssim
        return float(sk_ssim(
            ref, pred,
            data_range=data_range,
            channel_axis=None,
            gaussian_weights=True,
            sigma=sigma,
            use_sample_covariance=False,
            win_size=win_size
        ))
    except Exception:
        return _ssim_gray_np(ref, pred, data_range=data_range, win_size=win_size, sigma=sigma)


# ---------- 2) 逐文件夹计算：同时输出 PSNR 与 SSIM ----------
def psnr_ssim_folder_gray(ref_dir: str, pred_dir: str):
    """
    两个文件夹逐张计算 PSNR 与 SSIM（灰度图），并打印每张与平均值。
    - 仅匹配同名文件；尺寸不一致会跳过。
    - 像素范围按 [0,1]；PSNR = 10*log10(1/MSE)。
    - SSIM 参数：win_size=11, sigma=1.5（高斯窗口），与常见论文设置一致。
    """
    ref_names = sorted(
        f for f in os.listdir(ref_dir)
        if os.path.splitext(f)[1].lower() in IMG_EXTS
    )

    psnrs, ssims = [], []
    for name in ref_names:
        ref_path  = os.path.join(ref_dir,  name)
        pred_path = os.path.join(pred_dir, name)
        if not os.path.exists(pred_path):
            print(f"跳过（预测缺失）：{name}")
            continue

        ref  = _read_gray01(ref_path)
        pred = _read_gray01(pred_path)
        if ref.shape != pred.shape:
            print(f"跳过（尺寸不一致）：{name}  ref{ref.shape} pred{pred.shape}")
            continue

        # PSNR
        mse = float(np.mean((ref - pred) ** 2, dtype=np.float64))
        psnr = float('inf') if mse == 0 else 10.0 * math.log10(1.0 / mse)

        # SSIM
        ssim = ssim_gray(ref, pred, data_range=1.0, win_size=11, sigma=1.5)

        print(f"{name}: PSNR={psnr:.6f} dB | SSIM={ssim:.6f}")
        psnrs.append(psnr)
        ssims.append(ssim)

    # 平均
    if psnrs:
        finite_psnr = [v for v in psnrs if np.isfinite(v)]
        if finite_psnr:
            print(f"\n平均 PSNR: {np.mean(finite_psnr):.6f} dB（共 {len(finite_psnr)} 张）")
        else:
            print("\n平均 PSNR: inf dB（所有图片完全一致）")
    else:
        print("没有成功计算任何图片的 PSNR。")

    if ssims:
        print(f"平均 SSIM: {np.mean(ssims):.6f}（共 {len(ssims)} 张）")
    else:
        print("没有成功计算任何图片的 SSIM。")
# 只算单张
# val = ssim_gray(img1_gray01, img2_gray01)

# 批量（推荐）
psnr_ssim_folder_gray(r"set14_Y", r"set14_Y_model_0.1")
