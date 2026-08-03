import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class PolarTransform(nn.Module):
    def __init__(self, S=None, N_ang=None, epsilon=1e-8, power_law_forward=0.25, power_law_inverse=4.0):
        """
        Args:
            S (int, optional): Radial resolution.
            N_ang (int, optional): Angular resolution.
            epsilon (float): Small constant for stability.
            power_law_forward (float): Forward power-law exponent.
            power_law_inverse (float): Inverse power-law exponent.
        """
        super(PolarTransform, self).__init__()
        self.S = S
        self.N_ang = N_ang
        self.epsilon = epsilon
        self.power_law_forward = power_law_forward
        self.power_law_inverse = power_law_inverse

    def grid_c2p(self, B, H, W, device):
        if self.S is None: S = max(H, W) * 2
        else: S = self.S
        if self.N_ang is None: N_ang = max(H, W) * 8
        else: N_ang = self.N_ang

        Cx = W - 1
        Cy = H // 2
        R_max = math.sqrt((W - 1)**2 + (H / 2)**2)

        angle_range = torch.linspace(math.pi / 2, 3 * math.pi / 2, N_ang, device=device)
        s_range = torch.linspace(-1, 1, S, device=device)
        s_norm, theta = torch.meshgrid(s_range, angle_range, indexing='ij')

        r = (s_norm + 1) / 2 * R_max

        x_rel = r * torch.cos(theta)
        y_rel = r * torch.sin(theta)

        x_abs = x_rel + Cx
        y_abs = y_rel + Cy

        x_sample = (2 * x_abs) / (W - 1) - 1
        y_sample = (2 * y_abs) / (H - 1) - 1

        grid = torch.stack([x_sample, y_sample], dim=-1)
        grid = grid.unsqueeze(0).expand(B, -1, -1, -1)

        return grid, S, N_ang

    def grid_p2c(self, B, H, W, S, N_ang, device):
        Cx = W - 1
        Cy = H // 2
        R_max = math.sqrt((W - 1)**2 + (H / 2)**2)

        x_range = torch.linspace(-1, 1, W, device=device)
        y_range = torch.linspace(-1, 1, H, device=device)
        y_out, x_out = torch.meshgrid(y_range, x_range, indexing='ij')

        x_abs = (x_out + 1) * (W - 1) / 2
        y_abs = (y_out + 1) * (H - 1) / 2

        x_rel = x_abs - Cx
        y_rel = y_abs - Cy

        r = torch.sqrt(x_rel**2 + y_rel**2)
        theta = torch.atan2(y_rel, x_rel)
        theta[theta < 0] += 2 * math.pi

        mask_r = r < 1e-4
        theta[mask_r] = math.pi

        u_sample = (r / R_max) * 2 - 1
        v_sample = 2 * (theta - (math.pi / 2)) / math.pi - 1

        grid = torch.stack([v_sample, u_sample], dim=-1)
        grid = grid.unsqueeze(0).expand(B, -1, -1, -1)

        return grid

    def singular_correction(self, x_polar):
        row_0_mean = torch.mean(x_polar[:, :, 0, :], dim=-1, keepdim=True).unsqueeze(-1)
        row_0_fixed = row_0_mean.expand(-1, -1, 1, x_polar.shape[-1])
        x_polar_fixed = x_polar.clone()
        x_polar_fixed[:, :, 0, :] = row_0_fixed.squeeze(2)
        return x_polar_fixed

    def transform(self, x):
        """
        Cartesian to Polar (C2P) with V3: Power-Law & Bicubic
        """
        B, C, H, W = x.shape
        device = x.device

        # V3 Pre-processing: Power-Law
        sign = torch.sign(x)
        magnitude = x.abs() + self.epsilon
        feat = sign * magnitude.pow(self.power_law_forward)

        grid, S, N_ang = self.grid_c2p(B, H, W, device)

        # V3 Sampling: Bicubic
        out = F.grid_sample(feat, grid, mode='bicubic', padding_mode='zeros', align_corners=True)

        return out

    def inverse_transform(self, x_polar, output_size):
        """
        Polar to Cartesian (P2C) with V3: Inverse Power-Law & Bicubic
        """
        B, C, S, N_ang = x_polar.shape
        H, W = output_size
        # Force conversion to int to solve linspace TypeError
        H = int(H)
        W = int(W)
        device = x_polar.device

        x_polar_fixed = self.singular_correction(x_polar)

        grid = self.grid_p2c(B, H, W, S, N_ang, device)

        # V3 Sampling: Bicubic
        out_feat = F.grid_sample(x_polar_fixed, grid, mode='bicubic', padding_mode='zeros', align_corners=True)

        # V3 Post-processing: Inverse Power-Law
        sign = torch.sign(out_feat)
        magnitude = out_feat.abs()
        feat_restored = magnitude.pow(self.power_law_inverse)
        
        out = sign * (feat_restored - self.epsilon)

        return out

    def forward(self, x):
        return self.transform(x)
