import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


class ConvGRUCell(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super().__init__()
        self.convz = nn.Conv2d(hidden_dim + input_dim, hidden_dim, 3, padding=1)
        self.convr = nn.Conv2d(hidden_dim + input_dim, hidden_dim, 3, padding=1)
        self.convq = nn.Conv2d(hidden_dim + input_dim, hidden_dim, 3, padding=1)

    def forward(self, h, x):
        hx = torch.cat([h, x], dim=1)
        z = torch.sigmoid(self.convz(hx))
        r = torch.sigmoid(self.convr(hx))
        q = torch.tanh(self.convq(torch.cat([r * h, x], dim=1)))
        h = (1 - z) * h + z * q
        return h


class FlowHead(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(hidden_dim, hidden_dim // 2, 3, padding=1)
        self.conv2 = nn.Conv2d(hidden_dim // 2, 2, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, h):
        return self.conv2(self.relu(self.conv1(h)))


class CorrelationGRURefinement(nn.Module):
    def __init__(self, dim, hidden_dim=64, num_iterations=8, radius=2):
        super().__init__()
        self.num_iterations = num_iterations
        self.radius = radius
        self.hidden_dim = hidden_dim

        corr_channels = (2 * radius + 1) ** 2
        self.input_encoder = nn.Sequential(
            nn.Conv2d(corr_channels + 2 + 2, hidden_dim, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
        )

        self.context_encoder = nn.Sequential(
            nn.Conv2d(dim, hidden_dim, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
        )

        self.gru = ConvGRUCell(input_dim=hidden_dim, hidden_dim=hidden_dim)
        self.flow_head = FlowHead(hidden_dim)

        offsets = torch.arange(-radius, radius + 1, dtype=torch.float32)
        dx, dy = torch.meshgrid(offsets, offsets, indexing='xy')
        self.register_buffer('dx', dx.reshape(1, corr_channels, 1, 1))
        self.register_buffer('dy', dy.reshape(1, corr_channels, 1, 1))

    def soft_argmax_flow(self, corr):
        prob = F.softmax(corr, dim=1)
        expected_dx = (prob * self.dx).sum(dim=1, keepdim=True)
        expected_dy = (prob * self.dy).sum(dim=1, keepdim=True)
        return torch.cat([expected_dx, expected_dy], dim=1)

    def forward(self, feat0, feat1, flow_init):
        h = self.context_encoder(feat0)

        eps = 1e-6
        feat0_centered = (feat0 - feat0.mean(dim=1, keepdim=True)) / (feat0.std(dim=1, keepdim=True) + eps)
        feat1_centered = (feat1 - feat1.mean(dim=1, keepdim=True)) / (feat1.std(dim=1, keepdim=True) + eps)

        flow = flow_init
        iter_flows = []

        for _ in range(self.num_iterations):
            feat1_warped = self.warp_features(feat1_centered, flow)
            corr = self.compute_local_correlation(feat0_centered, feat1_warped)
            flow_hint = self.soft_argmax_flow(corr)

            gru_input = self.input_encoder(torch.cat([corr, flow, flow_hint], dim=1))
            h = self.gru(h, gru_input)
            delta_flow = self.flow_head(h)
            flow = flow + delta_flow
            iter_flows.append(flow)

        return flow, iter_flows

    def compute_local_correlation(self, feat0, feat1):
        B, C, H, W = feat0.shape
        r = self.radius
        feat1_padded = F.pad(feat1, [r] * 4, mode='constant', value=0)
        feat1_unfold = F.unfold(feat1_padded, kernel_size=2 * r + 1, padding=0)
        feat1_unfold = feat1_unfold.view(B, C, (2 * r + 1) ** 2, H, W)
        corr = (feat0.unsqueeze(2) * feat1_unfold).sum(dim=1) / (C ** 0.5)
        center_idx = (2 * r + 1) ** 2 // 2
        corr = corr - corr[:, center_idx:center_idx + 1, :, :]
        return corr

    def warp_features(self, feat, flow):
        B, C, H, W = feat.shape
        grid_y, grid_x = torch.meshgrid(
            torch.arange(H, device=feat.device, dtype=feat.dtype),
            torch.arange(W, device=feat.device, dtype=feat.dtype),
            indexing='ij')
        grid = torch.stack([grid_x, grid_y], dim=0).unsqueeze(0).expand(B, -1, -1, -1)
        warped_grid = grid + flow
        warped_grid[:, 0] = 2.0 * warped_grid[:, 0] / max(W - 1, 1) - 1.0
        warped_grid[:, 1] = 2.0 * warped_grid[:, 1] / max(H - 1, 1) - 1.0
        warped_grid = warped_grid.permute(0, 2, 3, 1)
        return F.grid_sample(feat, warped_grid, mode='bilinear',
                             padding_mode='zeros', align_corners=True)


class FineMatching(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        dim_f = config['resnet']['block_dims'][0]
        self.dim = dim_f

        self.num_iterations = config.get('fine', {}).get('num_iterations', 8)
        hidden_dim = config.get('fine', {}).get('gru_hidden_dim', 64)
        radius = config.get('fine', {}).get('corr_radius', 2)

        self.feat_proj = nn.Sequential(
            nn.Linear(dim_f, dim_f),
            nn.GELU(),
            nn.Linear(dim_f, dim_f)
        )

        self.corr_gru = CorrelationGRURefinement(
            dim=dim_f,
            hidden_dim=hidden_dim,
            num_iterations=self.num_iterations,
            radius=radius
        )

    def forward(self, feat_f0_unfold, feat_f1_unfold, data):
        feat_f0, feat_f1 = self._prepare_features(feat_f0_unfold, feat_f1_unfold)

        B, L, WW, C = feat_f0.shape
        W_w = int(WW ** 0.5)
        device = feat_f0.device

        hw_c = data.get('hw0_c', (8, 8))
        H_f, W_f = hw_c[0], hw_c[1]

        coarse_flow = data['flow_c'].to(device)
        coarse_flow_points = coarse_flow.permute(0, 2, 3, 1).reshape(B, L, 2)

        feat0_batch = feat_f0.view(B * L, WW, C).permute(0, 2, 1).view(B * L, C, W_w, W_w)
        feat1_batch = feat_f1.view(B * L, WW, C).permute(0, 2, 1).view(B * L, C, W_w, W_w)

        flow_init_batch = coarse_flow_points.view(B * L, 2).unsqueeze(-1).unsqueeze(-1)
        flow_init_batch = flow_init_batch.expand(-1, -1, W_w, W_w)

        final_flow, iter_flows = checkpoint(
            self.corr_gru, feat0_batch, feat1_batch, flow_init_batch,
            use_reentrant=False
        )

        center = W_w // 2
        center_flow = final_flow[:, :, center, center]
        flows = center_flow.view(B, L, 2)
        flow_field = flows.view(B, H_f, W_f, 2).permute(0, 3, 1, 2)

        iter_flow_fields = []
        for iter_flow in iter_flows:
            iter_center = iter_flow[:, :, center, center]
            iter_f = iter_center.view(B, L, 2).view(B, H_f, W_f, 2).permute(0, 3, 1, 2)
            iter_flow_fields.append(iter_f)

        flow_full = self._upsample_to_image_resolution(flow_field, data)
        iter_flow_full = []
        for itf in iter_flow_fields:
            iter_flow_full.append(self._upsample_to_image_resolution(itf, data))

        data.update({
            'flow_f': flow_field,
            'flow_f_full': flow_full,
            'iter_flow_f': iter_flow_full,
            'num_iterations': self.num_iterations
        })

    def _prepare_features(self, feat_f0_unfold, feat_f1_unfold):
        if len(feat_f0_unfold.shape) == 4:
            B, L, WW, C = feat_f0_unfold.shape
            feat_f0_flat = feat_f0_unfold.view(B, L * WW, C)
            feat_f1_flat = feat_f1_unfold.view(B, L * WW, C)
            feat_f0_proj = self.feat_proj(feat_f0_flat).view(B, L, WW, self.dim)
            feat_f1_proj = self.feat_proj(feat_f1_flat).view(B, L, WW, self.dim)
            return feat_f0_proj, feat_f1_proj
        elif len(feat_f0_unfold.shape) == 3:
            B, L, C = feat_f0_unfold.shape
            feat_f0_proj = self.feat_proj(feat_f0_unfold).view(B, 1, L, self.dim)
            feat_f1_proj = self.feat_proj(feat_f1_unfold).view(B, 1, L, self.dim)
            return feat_f0_proj, feat_f1_proj
        else:
            raise ValueError(f"Unsupported feature shape: {feat_f0_unfold.shape}")

    def _upsample_to_image_resolution(self, flow_field, data):
        hw_f = data.get('hw0_f', flow_field.shape[-2:])
        hw_i = data.get('hw0_i', (hw_f[0] * 8, hw_f[1] * 8))

        if hw_i[0] > hw_f[0]:
            scale_factor = hw_i[0] / hw_f[0]
            flow_full = F.interpolate(
                flow_field, size=(hw_i[0], hw_i[1]),
                mode='bilinear', align_corners=True
            )
            flow_full = flow_full * scale_factor
        else:
            flow_full = flow_field

        return flow_full
