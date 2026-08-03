import torch
import torch.nn as nn
import torch.nn.functional as F
from .Polar_Transform import PolarTransform

class PSA(nn.Module):
    def __init__(self, channels, S=64, N_ang=256, **polar_kwargs):
        """
        Personalized Self-Attention Module.

        Args:
            channels (int): Number of channels for the input features.
            S (int): Radial resolution for Polar Transform.
            N_ang (int): Angular resolution for Polar Transform.
            **polar_kwargs: Additional arguments for the PolarTransform module.
        """
        super(PSA, self).__init__()
        self.channels = channels

        # 1. Polar Projection
        # Instantiate the PolarTransform module, passing all relevant arguments
        self.polar_transform = PolarTransform(S=S, N_ang=N_ang, **polar_kwargs)

        # 3. Circular Convolution Gating
        # 3.2: Channel Reduction Conv (1x1)
        self.fusion_conv = nn.Conv2d(channels * 2, channels, kernel_size=1)

        # 3.4: 1x3 Depthwise Gating Conv
        # This convolution is applied after circular padding, so no padding here.
        self.gating_conv = nn.Conv2d(channels, channels, kernel_size=(1, 3), groups=channels)

    def forward(self, amp_high, amp_low):
        """
        Args:
            amp_high (torch.Tensor): High-frequency amplitude spectrum [B, C, H, W].
            amp_low (torch.Tensor): Low-frequency amplitude spectrum [B, C, H, W].

        Returns:
            torch.Tensor: Processed high-frequency amplitude spectrum [B, C, H, W].
        """
        # Store original input shape for inverse transform
        _, _, H, W = amp_high.shape

        # --- 1. Polar Projection ---
        P_H = self.polar_transform.transform(amp_high)
        P_L = self.polar_transform.transform(amp_low)

        # --- 2. Radial Matching ---
        # 2.1: Aggregation & Standardization
        # P_L -> sum over S -> normalize over A
        P_L_bar = torch.sum(P_L, dim=2) # [B, C, A]
        P_L_bar = F.normalize(P_L_bar, p=2, dim=-1) # dim=-1 is Angle dim

        # P_H -> normalize over A (last dim)
        P_H_bar = F.normalize(P_H, p=2, dim=-1) # [B, C, S, A]

        # 2.2: Structural Rearrangement
        # P_L_hat: [B, 1, C, A] for broadcasting over S
        P_L_hat = P_L_bar.unsqueeze(1)

        # P_H_hat: [B, S, C, A] for matching each radius ring
        P_H_hat = P_H_bar.permute(0, 2, 1, 3)

        # 2.3: Similarity Matrix
        # (B, S, C, A) @ (B, 1, A, C) -> (B, S, C, C)
        # We need to transpose the last two dims of P_L_hat for matmul
        M = torch.matmul(P_H_hat, P_L_hat.transpose(-2, -1))

        # 2.4: Guide Generation
        W_softmax = F.softmax(M, dim=-1) # Softmax over the C dimension of P_L

        # (B, S, C, C) @ (B, 1, C, A) -> (B, S, C, A)
        P_guide_hat = torch.matmul(W_softmax, P_L_hat)

        # Permute back to [B, C, S, A]
        P_guide = P_guide_hat.permute(0, 2, 1, 3)

        # --- 3. Circular Convolution Gating ---
        # 3.1: Feature Concatenation
        P_cat = torch.cat([P_H, P_guide], dim=1) # [B, 2C, S, A]

        # 3.2: Channel Reduction
        P_fused = self.fusion_conv(P_cat) # [B, C, S, A]

        # 3.3: Circular Padding
        # Pad last dimension (Angle) by 1 on each side
        P_pad = F.pad(P_fused, (1, 1, 0, 0), mode='circular')

        # 3.4: 1x3 Depthwise Gating Conv
        G_logit = self.gating_conv(P_pad)

        # 3.5: Gating Application
        Gate = torch.sigmoid(G_logit)
        P_out = P_H * 2 * Gate # Element-wise multiplication

        # --- 4. Inverse Transform ---
        A_out = self.polar_transform.inverse_transform(P_out, output_size=(H, W))

        return A_out
