import numpy as np
import torch
from torch import nn
import torchvision.transforms as transforms
from torch.autograd import Variable
from torch import nn
import torch.nn.functional as F
import os, numpy as np, torch
from typing import Optional
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import Dataset
# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Dict


# ===================== 工具：padding到B的倍数 =====================
def pad_to_multiple(x: torch.Tensor, multiple: int) -> Tuple[torch.Tensor, Tuple[int,int,int,int]]:
    """
    将张量 (B,C,H,W) 以 reflect 方式 pad 到 H,W 都是 multiple 的倍数。
    返回 (x_pad, pads)，其中 pads = (left, right, top, bottom) 便于后续裁剪。
    """
    B, C, H, W = x.shape
    h_rem = H % multiple
    w_rem = W % multiple
    pad_h = (multiple - h_rem) % multiple
    pad_w = (multiple - w_rem) % multiple
    # 尽量对称
    top = pad_h // 2
    bottom = pad_h - top
    left = pad_w // 2
    right = pad_w - left
    if any([top, bottom, left, right]):
        x = F.pad(x, (left, right, top, bottom), mode='reflect')
    return x, (left, right, top, bottom)

def crop_from_pads(x: torch.Tensor, pads: Tuple[int,int,int,int]) -> torch.Tensor:
    """
    反向裁剪掉 pad_to_multiple 添加的边界。
    """
    left, right, top, bottom = pads
    if any([left, right, top, bottom]):
        _, _, H, W = x.shape
        x = x[:, :, top: H - bottom, left: W - right]
    return x


# ===================== 轻量注意力：ECA =====================
class ECA(nn.Module):
    def __init__(self, channels: int, k_size: int = 5):
        super().__init__()
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size-1)//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg(x)                                 # (B,C,1,1)
        y = self.conv(y.squeeze(-1).transpose(-1, -2))  # (B,1,C) -> 1D conv
        y = self.sigmoid(y.transpose(-1, -2).unsqueeze(-1))  # (B,C,1,1)
        return x * y


# ===================== ACmix：简化版（并联注意 + 卷积分支） =====================
class ACmixSimple(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, stride=1):
        super().__init__()
        pad = k // 2
        # conv path
        self.conv = nn.Conv2d(in_ch, out_ch, k, stride, pad, bias=True)
        # attn-like path（1x1生成权重 + depthwise 模拟局部注意）
        self.theta = nn.Conv2d(in_ch, out_ch, 1, 1, 0, bias=True)
        self.depth = nn.Conv2d(out_ch, out_ch, k, stride, pad, groups=out_ch, bias=True)
        self.alpha = nn.Parameter(torch.tensor(0.5))  # 融合比例
        self.act = nn.ReLU(inplace=True)

        nn.init.kaiming_normal_(self.conv.weight, nonlinearity='relu')
        nn.init.zeros_(self.conv.bias)
        nn.init.kaiming_normal_(self.theta.weight, nonlinearity='relu')
        nn.init.zeros_(self.theta.bias)
        nn.init.kaiming_normal_(self.depth.weight, nonlinearity='relu')
        nn.init.zeros_(self.depth.bias)

    def forward(self, x):
        c = self.act(self.conv(x))
        a = self.theta(x)
        a = self.act(self.depth(a))
        return self.alpha * a + (1 - self.alpha) * c





def _init_rate_half(t: torch.nn.Parameter):
    with torch.no_grad():
        t.fill_(0.5)
    return t

def _init_rate_0(t: torch.nn.Parameter):
    with torch.no_grad():
        t.zero_()
    return t

def _position(h: int, w: int, is_cuda: bool):
    ys = torch.linspace(-1.0, 1.0, steps=h)
    xs = torch.linspace(-1.0, 1.0, steps=w)
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')
    pe = torch.stack([grid_y, grid_x], dim=0).unsqueeze(0)  # (1,2,h,w)
    return pe.cuda() if is_cuda else pe

def _stride(x: torch.Tensor, s: int):
    if s == 1:
        return x
    return F.avg_pool2d(x, kernel_size=s, stride=s, padding=0)

class ACmixPaper(nn.Module):
    def __init__(self, in_planes, out_planes,
                 kernel_att=3, head=2, kernel_conv=3, stride=1, dilation=1):
        super().__init__()
        assert out_planes % head == 0, "out_planes 必须能被 head 整除"
        self.in_planes = in_planes
        self.out_planes = out_planes
        self.head = head
        self.kernel_att = kernel_att
        self.kernel_conv = kernel_conv
        self.stride = stride
        self.dilation = dilation

        self.rate1 = nn.Parameter(torch.Tensor(1))
        self.rate2 = nn.Parameter(torch.Tensor(1))
        self.head_dim = self.out_planes // self.head

        # q,k,v
        self.conv1 = nn.Conv2d(in_planes, out_planes, kernel_size=1, bias=True)
        self.conv2 = nn.Conv2d(in_planes, out_planes, kernel_size=1, bias=True)
        self.conv3 = nn.Conv2d(in_planes, out_planes, kernel_size=1, bias=True)
        # pos -> head_dim
        self.conv_p = nn.Conv2d(2, self.head_dim, kernel_size=1, bias=True)

        self.padding_att = (self.dilation * (self.kernel_att - 1) + 1) // 2
        self.pad_att = nn.ReflectionPad2d(self.padding_att)
        self.unfold = nn.Unfold(kernel_size=self.kernel_att, padding=0, stride=self.stride, dilation=self.dilation)
        self.softmax = nn.Softmax(dim=1)

        # 动态卷积
        self.fc = nn.Conv2d(3 * self.head, self.kernel_conv * self.kernel_conv, kernel_size=1, bias=False)
        pad_conv = (self.kernel_conv - 1) // 2
        self.dep_conv = nn.Conv2d(self.kernel_conv * self.kernel_conv * self.head_dim,
                                  out_planes,
                                  kernel_size=self.kernel_conv,
                                  bias=True,
                                  groups=self.head_dim,
                                  padding=pad_conv,
                                  stride=stride)

        self._reset_parameters()

    def _reset_parameters(self):
        _init_rate_half(self.rate1)
        _init_rate_half(self.rate2)

        # 初始化 depthwise 卷积为“选择性单位核”
        kernel = torch.zeros(self.kernel_conv * self.kernel_conv, self.kernel_conv, self.kernel_conv)
        for i in range(self.kernel_conv * self.kernel_conv):
            ky = i // self.kernel_conv
            kx = i % self.kernel_conv
            kernel[i, ky, kx] = 1.0
        kernel = kernel.squeeze(0).repeat(self.out_planes, 1, 1, 1)
        with torch.no_grad():
            self.dep_conv.weight.copy_(kernel)
            _init_rate_0(self.dep_conv.bias)

    def forward(self, x):
        q, k, v = self.conv1(x), self.conv2(x), self.conv3(x)
        scaling = float(self.head_dim) ** -0.5
        b, c, h, w = q.shape
        h_out, w_out = h // self.stride, w // self.stride

        pe2 = _position(h, w, x.is_cuda)           # (1,2,h,w)
        pe = self.conv_p(pe2)                      # (1,head_dim,h,w)

        q_att = (q.view(b * self.head, self.head_dim, h, w)) * scaling
        k_att =  k.view(b * self.head, self.head_dim, h, w)
        v_att =  v.view(b * self.head, self.head_dim, h, w)

        if self.stride > 1:
            q_att = _stride(q_att, self.stride)
            q_pe  = _stride(pe, self.stride)
        else:
            q_pe = pe

        unfold_k   = self.unfold(self.pad_att(k_att)).view(b * self.head, self.head_dim,
                                                           self.kernel_att * self.kernel_att, h_out, w_out)
        unfold_rpe = self.unfold(self.pad_att(pe)).view(1, self.head_dim,
                                                        self.kernel_att * self.kernel_att, h_out, w_out)

        att = (q_att.unsqueeze(2) * (unfold_k + q_pe.unsqueeze(2) - unfold_rpe)).sum(dim=1)
        att = self.softmax(att)

        out_att_nei = self.unfold(self.pad_att(v_att)).view(b * self.head, self.head_dim,
                                                            self.kernel_att * self.kernel_att, h_out, w_out)
        out_att = (att.unsqueeze(1) * out_att_nei).sum(dim=2).view(b, self.out_planes, h_out, w_out)

        # 动态卷积路径
        f_all = self.fc(torch.cat([
            q.view(b, self.head, self.head_dim, h * w),
            k.view(b, self.head, self.head_dim, h * w),
            v.view(b, self.head, self.head_dim, h * w)
        ], dim=1))
        f_conv = f_all.permute(0, 2, 1, 3).reshape(b, -1, h, w)
        out_conv = self.dep_conv(f_conv)

        return self.rate1 * out_att + self.rate2 * out_conv


# ===================== 残差块：ACmix + ECA =====================
class ResidualACmixBlock(nn.Module):
    def __init__(self, ch, k=3, res_scale=0.1, with_eca=True, acmix_impl: str = "paper"):
        """
        acmix_impl: "paper" 使用 ACmixPaper；"simple" 使用 ACmixSimple
        """
        super().__init__()
        if acmix_impl == "paper":
            self.acmix = ACmixPaper(ch, ch, kernel_att=k, head=2, kernel_conv=3, stride=1, dilation=1)
        elif acmix_impl == "simple":
            self.acmix = ACmixSimple(ch, ch, k=k, stride=1)
        else:
            raise ValueError("acmix_impl must be 'paper' or 'simple'")

        self.act   = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(ch, ch, 3, 1, 1, bias=True)
        self.eca   = ECA(ch) if with_eca else nn.Identity()
        self.res_scale = res_scale

        nn.init.kaiming_normal_(self.conv2.weight, nonlinearity='linear')
        nn.init.zeros_(self.conv2.bias)

    def forward(self, x):
        y = self.acmix(x)
        y = self.act(y)
        y = self.conv2(y)
        y = self.eca(y)
        return x + self.res_scale * y


# ===================== 采样层：块式测量（含 ±1 直通可选） =====================
class BlockSampling(nn.Module):
    """
    block_size = B, subrate=M/N, N=B*B, M=int(subrate*N)
    learnable=True  -> 可学习采样核
    learnable=False -> 固定 Phi 权重（weight.requires_grad=False）
    binarize=True   -> 训练时做 sign() 的直通估计器（近似 ±1 采样）
    """
    def __init__(self, block_size: int, subrate: float, learnable=True, binarize=False):
        super().__init__()
        N = block_size * block_size
        M = int(round(subrate * N))
        self.block = block_size
        self.M = M
        self.N = N
        self.learnable = learnable
        self.binarize = binarize

        self.weight = nn.Conv2d(1, M, kernel_size=block_size, stride=block_size, bias=False)
        nn.init.kaiming_normal_(self.weight.weight, nonlinearity='linear')
        if not learnable:
            for p in self.parameters():
                p.requires_grad = False

    @torch.no_grad()
    def load_phi(self, Phi: torch.Tensor):
        """
        Phi: (M, N) -> conv 权重: (M, 1, B, B)
        """
        M, N = Phi.shape
        assert M == self.M and N == self.N, f"Phi shape mismatch, expect ({self.M},{self.N})"
        B = self.block
        w = Phi.view(M, 1, B, B).contiguous()
        self.weight.weight.copy_(w)

    def phi(self, x):
        """
        正向测量算子 Φx；若 binarize=True 且可学习，则 forward 用 sign(w)（STE）。
        """
        if self.binarize and self.learnable and self.weight.weight.requires_grad:
            w = self.weight.weight
            w_bin = torch.sign(w)
            out = F.conv2d(x, w_bin, stride=self.block, padding=0)
            # 保持梯度：out + (conv(x,w)-out).detach()
            out = out + (F.conv2d(x, w, stride=self.block, padding=0) - out).detach()
            return out
        else:
            return self.weight(x)

    def phi_t(self, y):
        """
        伴随算子 Φ^T y，用 conv_transpose2d 实现。
        权重与 conv2d 相同的张量，可直接用 (M,1,B,B) 作为转置卷积核。
        """
        # 注意：若 forward 用了 binarize 的 w_bin，这里也用 binarized 权重以保持一致性更稳
        if self.binarize and self.learnable and self.weight.weight.requires_grad:
            w = torch.sign(self.weight.weight)
        else:
            w = self.weight.weight
        return F.conv_transpose2d(y, w, stride=self.block, padding=0)

    def forward(self, x):
        return self.phi(x)  # 兼容旧接口


# ===================== 初始化重构：像素重排逆映射 =====================
class InitRecon(nn.Module):
    """
    将 (B,M,h,w) -> (B, C0, H, W)
    先 1x1 Conv: M -> B*B，再 PixelShuffle(B) 还原到空间维，最后升维到 C0。
    """
    def __init__(self, block_size: int, meas_channels: int, out_ch0: int = 32):
        super().__init__()
        self.block = block_size
        self.to_patch = nn.Conv2d(meas_channels, block_size * block_size, 1, 1, 0, bias=True)
        self.ps = nn.PixelShuffle(block_size)  # -> (B,1,H,W)
        self.lift = nn.Conv2d(1, out_ch0, 3, 1, 1, bias=True)

        nn.init.kaiming_normal_(self.to_patch.weight, nonlinearity='linear')
        nn.init.zeros_(self.to_patch.bias)
        nn.init.kaiming_normal_(self.lift.weight, nonlinearity='relu')
        nn.init.zeros_(self.lift.bias)

    def forward(self, y):
        patch = self.to_patch(y)         # (B, B*B, h, w)
        x0 = self.ps(patch)              # (B, 1, H, W)
        feat0 = F.relu(self.lift(x0), inplace=True)  # (B, C0, H, W)
        return x0, feat0


class DataConsistency(nn.Module):
    """
    数据一致性(DC)层：x <- x - tau * Φ^T(Φx - y)

    参数：
      sampling        : BlockSampling 实例，提供 phi(x) 与 phi_t(y) 两个算子
      tau             : τ 的初始化（标量）
      learnable_tau   : True 则 τ 可学习；False 则固定
      tau_min         : softplus 后的最小偏移，保证数值>0
    """
    def __init__(self,
                 sampling: nn.Module,
                 tau: float = 0.5,
                 learnable_tau: bool = True,
                 tau_min: float = 1e-6):
        super().__init__()
        self.sampling = sampling
        self.learnable_tau = learnable_tau
        self.tau_min = float(tau_min)

        # 用 raw 参数 + softplus，确保有效 τ > 0
        if learnable_tau:
            self.tau_raw = nn.Parameter(torch.tensor(float(tau)))
        else:
            self.register_buffer("tau_raw", torch.tensor(float(tau)))

    @torch.no_grad()
    def set_tau(self, value: float):
        """直接设置 τ_raw（会影响下一次 forward 的有效 τ）。"""
        self.tau_raw.copy_(torch.tensor(float(value), device=self.tau_raw.device))

    def effective_tau(self) -> torch.Tensor:
        """返回正值 τ（softplus 变换后再加上微小偏移）。"""
        return F.softplus(self.tau_raw) + self.tau_min

    def forward(self, x: torch.Tensor, y_target: torch.Tensor) -> torch.Tensor:
        """
        x        : 当前图像估计 (B,1,H,W) 或 (B,C,H,W)
        y_target : 目标测量 (B,M,h,w)
        返回     : DC 更新后的 x
        """
        tau = self.effective_tau()                 # 标量张量
        y_pred = self.sampling.phi(x)              # Φx
        res = y_pred - y_target                    # 残差
        grad = self.sampling.phi_t(res)            # Φ^T(Φx - y)
        x_next = x - tau * grad
        return x_next

# ===================== 数据一致性层（DC）：x <- x - tau * Φ^T(Φx - y) =====================

# ===================== 改进 CSNet 主干（含可选 DC 交替） =====================
class ACmix_CSnet(nn.Module):
    """
    CSNetPlus（per-stage fuse / tail / reenc）
    - 残差基线使用 x0（避免平凡解）
    - DC 仅在“非最后一段”执行
    - 每段都有独立的 fuse、tail
    - reenc 也做成 per-stage（仅对前 stages-1 段有效）

    参数：
      block_size:   块大小 B（建议 20 或 16）
      subrate:      压缩率（如 0.25 / 0.5）
      feat:         主干通道数（64~128）
      stages:       主干段数
      blocks_per_stage: 每段的残差块个数
      learnable_phi: 是否可学习采样
      binarize_phi:  是否对采样核做 ±1 直通
      out_channels:  输出通道（Y=1 / RGB=3）
      res_scale:     残差缩放（0.05~0.2）
      with_dc:       是否在每段后做数据一致性（本实现：仅非最后一段）
      dc_tau:        DC 初始步长
      learnable_tau: τ 是否可学习
      acmix_impl:    "paper" 使用 ACmixPaper； "simple" 使用 ACmixSimple
    """
    def __init__(
        self,
        block_size: int = 20,
        subrate: float = 0.5,
        feat: int = 64,
        stages: int = 4,
        blocks_per_stage: int = 3,
        learnable_phi: bool = True,
        binarize_phi: bool = False,
        out_channels: int = 1,
        res_scale: float = 0.1,
        with_dc: bool = True,
        dc_tau: float = 0.5,
        learnable_tau: bool = True,
        acmix_impl: str = "paper",
    ):
        super().__init__()
        assert stages >= 1, "stages 必须 >= 1"
        self.block = block_size
        self.with_dc = with_dc
        self.stages_num = stages

        # 1) 采样（块式测量）
        self.sampling = BlockSampling(
            block_size, subrate,
            learnable=learnable_phi,
            binarize=binarize_phi
        )
        M = self.sampling.M  # 备用

        # 2) 初始重构（测量 -> x0 与 feat0）
        self.init_recon = InitRecon(block_size, M, out_ch0=feat)

        # 3) 主干各段（每段 = 多个 ResidualACmixBlock）
        self.stages = nn.ModuleList()
        for _ in range(stages):
            blocks = []
            for _ in range(blocks_per_stage):
                blocks.append(
                    ResidualACmixBlock(
                        feat, k=3, res_scale=res_scale, with_eca=True, acmix_impl=acmix_impl
                    )
                )
            self.stages.append(nn.Sequential(*blocks))

        # 3.1) 数据一致性层（仅为非最后一段创建 DC）
        if with_dc:
            self.dc_layers = nn.ModuleList([
                DataConsistency(self.sampling, tau=dc_tau, learnable_tau=learnable_tau)
                for _ in range(stages - 1)
            ])

        # 4) 每段独立的融合与输出（per-stage fuse/tail）
        self.fuse = nn.ModuleList([
            nn.Conv2d(feat, feat, kernel_size=3, stride=1, padding=1, bias=True)
            for _ in range(stages)
        ])
        self.tail = nn.ModuleList([
            nn.Conv2d(feat, out_channels, kernel_size=3, stride=1, padding=1, bias=True)
            for _ in range(stages)
        ])

        # 4.1) 每段独立的 reenc（仅前 stages-1 段有效，用于 DC 后回注入）
        if with_dc:
            self.reenc = nn.ModuleList([
                nn.Conv2d(out_channels, feat, kernel_size=3, stride=1, padding=1, bias=True)
                for _ in range(stages - 1)
            ])
            for m in self.reenc:
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                nn.init.zeros_(m.bias)
            # 可学习门控：控制回注入强度
            self.reenc_scale = nn.Parameter(torch.tensor(0.2))
        else:
            self.reenc = None
            self.reenc_scale = None

        # 初始化 per-stage fuse/tail
        for m in self.fuse:
            nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
            nn.init.zeros_(m.bias)
        for m in self.tail:
            nn.init.kaiming_normal_(m.weight, nonlinearity='linear')
            nn.init.zeros_(m.bias)

        # （可选）把采样核初始化为 ±1/√N 的 Bernoulli
        # import math
        # with torch.no_grad():
        #     w = torch.sign(torch.randn_like(self.sampling.weight.weight))
        #     w /= math.sqrt(self.block * self.block)  # N = B*B
        #     self.sampling.weight.weight.copy_(w)

    @torch.no_grad()
    def load_phi(self, Phi: torch.Tensor):
        """(M,N) -> conv 权重；用于固定/初始化 Φ"""
        self.sampling.load_phi(Phi)

    def forward(self, x: torch.Tensor, y_meas: Optional[torch.Tensor] = None):
        """
        x:      (B,1,H,W) 输入图像
        y_meas: (B,M,h,w) 外部给定的测量；若为 None，则内部用 Φ(x_pad) 生成
        返回：
          x_hat: (B,1,H,W) 最终重建（裁剪回原尺寸）
          aux:   辅助字典：y_pred / y_used / x0 / pads / x_hat_full
        """
        # 1) padding 到 block_size 的倍数（reflect）
        x_pad, pads = pad_to_multiple(x, self.block)

        # 2) 测量 y
        y = self.sampling(x_pad) if y_meas is None else y_meas

        # 3) 初始重构
        x0, feat = self.init_recon(y)  # x0, feat 和 x_pad 同尺寸

        # 4) 逐段恢复
        z = feat
        x_curr = x0
        for si, stage in enumerate(self.stages):
            # 4.1) 特征恢复
            z = stage(z)
            z = F.relu(self.fuse[si](z), inplace=True)

            # 4.2) 图像域增量（per-stage tail）
            out = self.tail[si](z)

            # 4.3) 用 x0 作为全局基线（避免平凡解）
            x_curr = x0 + out

            # 4.4) 数据一致性 + per-stage 回注入（仅非最后一段）
            if self.with_dc and si < (self.stages_num - 1):
                x_curr = self.dc_layers[si](x_curr, y)  # DC: x <- x - tau * Φ^T(Φx - y)
                # 回注入：图像 -> 特征，影响下一段
                z = z + self.reenc_scale * self.reenc[si](x_curr)

        # 5) 裁剪回原尺寸
        x_hat_full = x_curr
        x_hat = crop_from_pads(x_hat_full, pads)

        # 6) 辅助输出（供一致性损失与可视化）
        aux: Dict = {
            "y_pred": self.sampling(x_hat_full),  # Φ(x̂_full)
            "y_used": y,                          # 训练/验证时用到的 y
            "x0": x0,                             # 初始重构
            "pads": pads,                         # (l,r,t,b)
            "x_hat_full": x_hat_full              # 未裁剪的最终图
        }
        return x_hat, aux
class CSNetLoss(nn.Module):
    """
    L_total = L1(x_hat, x_gt) + lambda_c * L1( Φ(x_hat_full), y_used )
    其中 Φ(x_hat_full) 与 y_used 都从 aux 字典中拿：aux["y_pred"], aux["y_used"]
    可选：TV 正则/感知损失
    """
    def __init__(self, lambda_consistency: float = 0.1, tv_weight: float = 0.0):
        super().__init__()
        self.l1 = nn.L1Loss()
        self.l2 = nn.MSELoss(reduction='mean')
        self.lambda_c = lambda_consistency
        self.tv_w = tv_weight

    @staticmethod
    def _tv_loss(x):
        # 总变分（各向同性 TV，简单实现）
        dx = x[:, :, :, 1:] - x[:, :, :, :-1]
        dy = x[:, :, 1:, :] - x[:, :, :-1, :]
        return (dx.abs().mean() + dy.abs().mean())

    def forward(self, x_hat, x_gt, aux):
        rec = self.l2(x_hat, x_gt)
        cons = self.l1(aux["y_pred"], aux["y_used"])
        loss = rec + self.lambda_c * cons
        if self.tv_w > 0:
            loss = loss + self.tv_w * self._tv_loss(x_hat)
        return loss, {"L_rec": rec.detach(), "L_cons": cons.detach()}
class SRDatasetNPZ(Dataset):
    def __init__(self, npz_path, train=True, split_ratio=0.9):
        data = np.load(npz_path)
        hr_all = data['HR']  # (N,1,80,80)
        N = len(hr_all)
        split_idx = int(N * split_ratio)
        if train:

            self.hr = hr_all[:split_idx]
        else:
            self.hr = hr_all[split_idx:]

    def __len__(self):
        return len(self.hr)

    def __getitem__(self, idx):
        hr_tensor = torch.from_numpy(self.hr[idx]).float()
        return hr_tensor


def save_ckpt(path, model, optimizer, epoch, best_val_loss, train_losses, val_losses):
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "best_val_loss": best_val_loss,
        "train_losses": train_losses,
        "val_losses": val_losses
    }, path)

def load_ckpt(path, model, optimizer, device):
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    start_epoch = ckpt.get("epoch", -1) + 1
    best_val_loss = ckpt.get("best_val_loss", float('inf'))
    train_losses = ckpt.get("train_losses", [])
    val_losses = ckpt.get("val_losses", [])
    return start_epoch, best_val_loss, train_losses, val_losses


def train(blocksize, subrate,NPZ_PATH, resume=False):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_set = SRDatasetNPZ(NPZ_PATH, train=True, split_ratio=0.9)
    val_set = SRDatasetNPZ(NPZ_PATH, train=False, split_ratio=0.9)
    ckpt_path = fr'CS_ACmix_netdata_save/last_ckpt_{subrate:g}.pth'
    best_path_div2k = fr'CS_ACmix_netdata_save/best_model_div2k_{subrate:g}.pth'
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    train_loader  = DataLoader(train_set, batch_size=20, shuffle=True)
    val_loader = DataLoader(val_set,   batch_size=20, shuffle=False)
    model=ACmix_CSnet(
        block_size=blocksize,
        subrate=subrate,
        feat=96,
        stages=6,
        blocks_per_stage=3,
        learnable_phi=True,
        binarize_phi=False,  # 若要 ±1 采样，设 True
        out_channels=1,
        res_scale=0.1,
        with_dc=True,  # 开启数据一致性
        dc_tau=0.5,
        learnable_tau=True,
        acmix_impl="simple"  # "paper" 或 "simple"
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=2e-4,  # 学习率
        betas=(0.9, 0.99),  # 动量参数
        weight_decay=1e-3  # 权重衰减
    )

    criterion2 = nn.MSELoss()
    criterion = CSNetLoss(lambda_consistency=0.01, tv_weight=0.0).to(device)
    # --- 训练配置 ---
    num_epochs = 500
    best_val_loss = float('inf')
    train_losses, val_losses= [], []
    start_epoch = 0

    # --- 恢复训练 ---
    if resume and os.path.exists(ckpt_path):
        start_epoch, best_val_loss, train_losses, val_losses= load_ckpt(ckpt_path, model, optimizer, device)
        print(f"🔁 Resumed from epoch {start_epoch},best_val_loss_set14={best_val_loss_set14:.6f},best_val_loss_urban100={best_val_loss_urban100:.6f}")

    # --- 训练循环 ---
    try:
        for epoch in range(start_epoch, num_epochs):
            model.train()
            train_loss = 0.0
            for x_gt in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs} [Train]"):

                x_gt = x_gt.to(device, non_blocking=True)  # (B,1,H,W)

                # 关键：用当前 Φ 生成“目标测量”y，但不让梯度穿过去
                # 注意要与网络内部一致 -> 先 pad 到 block_size 的倍数
                x_pad, _ = pad_to_multiple(x_gt, model.block)
                with torch.no_grad():
                    y_meas = model.sampling.phi(x_pad)  # (B,M,H/B,W/B)

                    # 显式把 y 交给 forward：DC 和一致性都会用它
                x_hat, aux = model(x_gt, y_meas=y_meas)

                loss, parts = criterion(x_hat, x_gt, aux)  # L = L1(x_hat,x_gt) + λ*L1(Φ(x_hat_full), y_meas)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                train_loss+=criterion2(x_gt,x_hat).item()
                # hr = hr.to(device)
                # output = model(hr)
                # loss = criterion(output, hr)
                #
                # optimizer.zero_grad()
                # loss.backward()
                # optimizer.step()
                # train_loss += loss.item()

            avg_train_loss = train_loss / max(1, len(train_loader))
            train_losses.append(avg_train_loss)

            # 验证
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for  hr in tqdm(val_loader, desc=f"Epoch {epoch + 1}/{num_epochs} [Val set14]",leave=False):
                     hr = hr.to(device)
                     output,part222 = model(hr)
                     val_loss += criterion2(output, hr).item()
            avg_val_loss = val_loss / max(1, len(val_loader))
            val_losses.append(avg_val_loss)

            # print(f"✅ Epoch {epoch + 1} | Train Loss: {avg_train_loss:.6f} | Val Loss set14: {avg_val_loss_set14:.6f}")

            # 保存 best
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                torch.save(model.state_dict(), best_path_div2k)
                print(f"💾 Best model set14 saved at epoch {epoch + 1},best val set14: {best_val_loss_set14 }")

            save_ckpt(ckpt_path, model, optimizer, epoch, best_val_loss,train_losses, val_losses)

    except KeyboardInterrupt:
        # 中断也保存一次
        save_ckpt(ckpt_path, model, optimizer, epoch,best_val_loss, train_losses, val_losses)
        print("\n🛑 Interrupted. Last checkpoint saved.")
    plt.figure(figsize=(12, 5))

    # --- 子图1：原始 MSE Loss 曲线 ---
    plt.subplot(1, 2, 1)
    plt.plot(range(1, len(train_losses) + 1), train_losses, label='Train Loss')
    plt.plot(range(1, len(val_losses) + 1), val_losses, label='Val_set14 Loss', linestyle='--')

    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.title('Train vs Val Loss')
    plt.legend()
    plt.grid(True)

    # --- 子图2：PSNR 曲线 (10 * log10(1/x)) ---
    plt.subplot(1, 2, 2)
    # 计算 PSNR（避免除以0，用 np.clip 限制最小值）
    train_psnr = 10 * np.log10(1 / np.clip(train_losses, 1e-10, None))
    val_psnr = 10 * np.log10(1 / np.clip(val_losses, 1e-10, None))

    plt.plot(range(1, len(train_psnr) + 1), train_psnr, label='Train PSNR')
    plt.plot(range(1, len(val_psnr) + 1), val_psnr, label='Val_set14 PSNR', linestyle='--')

    plt.xlabel('Epoch')
    plt.ylabel('PSNR (dB)')
    plt.title('Train vs Val PSNR')
    plt.legend()
    plt.grid(True)



    # 调整布局并保存
    plt.tight_layout()
    plt.savefig(fr"CS_ACmix_netdata_save/loss_and_psnr_curves_{subrate:g}.png")
    plt.show()

    all_data = np.column_stack([
        range(1, len(train_losses) + 1),
        train_losses,
        val_losses,
        train_psnr,
        val_psnr
    ])

    # 保存到 NPY
    np.save(fr"CS_ACmix_netdata_save/loss_and_psnr_data_{subrate:g}.npy", all_data)
    print("数据已保存为 loss_psnr_data.npy")
if __name__ == "__main__":
    train(blocksize=30, subrate=0.1,NPZ_PATH=r'train_val_data/dataset_train_90_90_40000_DIV2K.npz', resume=True)




