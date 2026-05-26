import torch
import torch.nn as nn
import torch.nn.functional as F
from einops.einops import rearrange
from src.crft.utils.geometry import coords_grid
from torch.utils import checkpoint as cp

INF = 1e9

def mask_border(m, b: int, v):
    if b <= 0:
        return
    m[:, :b] = v
    m[:, :, :b] = v
    m[:, :, :, :b] = v
    m[:, :, :, :, :b] = v
    m[:, -b:] = v
    m[:, :, -b:] = v
    m[:, :, :, -b:] = v
    m[:, :, :, :, -b:] = v


def mask_border_flow(flow, b: int):
    if b <= 0:
        return flow
    flow[:, :, :b] = 0
    flow[:, :, -b:] = 0
    flow[:, :, :, :b] = 0
    flow[:, :, :, -b:] = 0
    return flow


def mask_border_with_padding(m, bd, v, p_m0, p_m1):
    if bd <= 0:
        return
    m[:, :bd] = v
    m[:, :, :bd] = v
    m[:, :, :, :bd] = v
    m[:, :, :, :, :bd] = v
    if p_m0.dim() == 2:
        h0s = torch.tensor([p_m0.sum(1).max(-1)[0].int()], device=p_m0.device)
        w0s = torch.tensor([p_m0.sum(-1).max(-1)[0].int()], device=p_m0.device)
        h1s = torch.tensor([p_m1.sum(1).max(-1)[0].int()], device=p_m1.device)
        w1s = torch.tensor([p_m1.sum(-1).max(-1)[0].int()], device=p_m1.device)
    else:
        h0s, w0s = p_m0.sum(1).max(-1)[0].int(), p_m0.sum(-1).max(-1)[0].int()
        h1s, w1s = p_m1.sum(1).max(-1)[0].int(), p_m1.sum(-1).max(-1)[0].int()
    for b_idx, (h0, w0, h1, w1) in enumerate(zip(h0s, w0s, h1s, w1s)):
        m[b_idx, h0 - bd:] = v
        m[b_idx, :, w0 - bd:] = v
        m[b_idx, :, :, h1 - bd:] = v
        m[b_idx, :, :, :, w1 - bd:] = v


def compute_max_candidates(p_m0, p_m1):
    h0s, w0s = p_m0.sum(1).max(-1)[0], p_m0.sum(-1).max(-1)[0]
    h1s, w1s = p_m1.sum(1).max(-1)[0], p_m1.sum(-1).max(-1)[0]
    max_cand = torch.sum(
        torch.min(torch.stack([h0s * w0s, h1s * w1s], -1), -1)[0])
    return max_cand


def checkpointed(module, *args):
    return module(*args)


class CoarseMatching(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        d_model = config['d_model']
        self.thr = config['thr']
        self.inference = config['inference']
        self.border_rm = config['border_rm']
        self.train_coarse_percent = config['train_coarse_percent']
        self.train_pad_num_gt_min = config['train_pad_num_gt_min']
        self.final_proj = nn.Linear(d_model, d_model, bias=True)
        self.temperature = config['dsmax_temperature']

        self.coarse_head = nn.Sequential(
            nn.Conv2d(d_model * 2, d_model, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(d_model, d_model // 2, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(d_model // 2, 3, 1),
        )
        nn.init.zeros_(self.coarse_head[-1].weight)
        nn.init.zeros_(self.coarse_head[-1].bias)

    def forward(self, feat_c0, feat_c1, data, mask_c0=None, mask_c1=None):
        feat_c0 = self.final_proj(feat_c0)
        feat_c1 = self.final_proj(feat_c1)

        B = feat_c0.shape[0]
        h0, w0 = data['hw0_c']
        h1, w1 = data['hw1_c']

        feat_c0, feat_c1 = map(lambda feat: feat / feat.shape[-1]**.5,
                               [feat_c0, feat_c1])

        feat_c0_2d = feat_c0.permute(0, 2, 1).reshape(B, -1, h0, w0)
        feat_c1_2d = feat_c1.permute(0, 2, 1).reshape(B, -1, h1, w1)

        # Base flow via coordinate expectation (baseline logic)
        base_flow, prob = global_correlation_softmax(feat_c0_2d, feat_c1_2d)

        # Match embedding from probability-weighted target features
        match_emb = torch.matmul(prob, feat_c1)  # [B, HW, C]

        # Residual prediction
        combined = torch.cat([feat_c0, match_emb], dim=-1)  # [B, HW, 2C]
        combined_2d = combined.permute(0, 2, 1).reshape(B, -1, h0, w0)
        residual = self.coarse_head(combined_2d)  # [B, 3, H, W]

        flow_c = base_flow + residual[:, :2]
        confidence_c = torch.sigmoid(residual[:, 2:3])

        flow_c = mask_border_flow(flow_c, self.border_rm)

        data['flow_c'] = flow_c
        data['confidence_c'] = confidence_c
        return


def upsample_flow(flow, target_size, scale_factor=None):
    if scale_factor is None:
        scale_factor = target_size[0] / flow.shape[2]
    flow_up = F.interpolate(flow, size=target_size,
                           mode='bilinear', align_corners=False)
    return flow_up * scale_factor


def global_correlation_softmax(feature0, feature1, pred_bidir_flow=False):
    b, c, h, w = feature0.shape
    feature0 = feature0.view(b, c, -1).permute(0, 2, 1)  # [B, H*W, C]
    feature1 = feature1.view(b, c, -1)  # [B, C, H*W]

    correlation = torch.matmul(feature0, feature1).view(b, h, w, h, w) / (c ** 0.5)

    init_grid = coords_grid(b, h, w).to(correlation.device)  # [B, 2, H, W]
    grid = init_grid.view(b, 2, -1).permute(0, 2, 1)  # [B, H*W, 2]

    correlation = correlation.view(b, h * w, h * w)

    if pred_bidir_flow:
        correlation = torch.cat((correlation, correlation.permute(0, 2, 1)), dim=0)
        init_grid = init_grid.repeat(2, 1, 1, 1)
        grid = grid.repeat(2, 1, 1)
        b = b * 2

    prob = F.softmax(correlation, dim=-1)  # [B, H*W, H*W]
    correspondence = torch.matmul(prob, grid.to(prob.dtype)).view(b, h, w, 2).permute(0, 3, 1, 2)

    flow = correspondence - init_grid

    return flow, prob
