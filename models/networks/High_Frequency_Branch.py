import torch
import torch.nn as nn
import yaml
import os
from ..modules.PSA import PSA
from utils.config_loader import load_config
import torch.utils.checkpoint as checkpoint

class LayerNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super(LayerNorm, self).__init__()
        self.norm = nn.LayerNorm(dim, eps=eps)

    def forward(self, x):
        # Support input format [B, C, H, W]
        x = x.permute(0, 2, 3, 1) # Change to [B, H, W, C] for nn.LayerNorm
        x = self.norm(x)
        x = x.permute(0, 3, 1, 2) # Revert to [B, C, H, W]
        return x

class FDF_Encoder(nn.Module):
    def __init__(self, in_channels=384, out_channels=64):
        super(FDF_Encoder, self).__init__()

        # Main path
        # 1. Conv 3x3 (384 -> 64) + SiLU
        # 2. Conv 3x3 (64 -> 64) + SiLU
        # 3. Conv 3x3 (64 -> 64) + SiLU
        self.main_path = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
            nn.SiLU(inplace=True)
        )

        # Residual path (Shortcut)
        # Conv 1x1 (384 -> 64)
        self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0)

    def forward(self, x_high):
        """
        Args:
            x_high: High-frequency features with shape [B, 384, H, W]
        Returns:
            out: Encoded features with shape [B, 64, H, W]
        """
        if x_high.dtype == torch.float64:
            x_high = x_high.float()
        main_out = self.main_path(x_high)
        shortcut_out = self.shortcut(x_high)

        return main_out + shortcut_out

class FFT(nn.Module):
    def __init__(self):
        super(FFT, self).__init__()

    def forward(self, x):
        """
        Args:
            x: Input features [B, C, H, W]
        Returns:
            amp: Amplitude spectrum [B, C, H, W] (Shifted, DC at center)
            pha: Phase spectrum [B, C, H, W]     (Shifted, DC at center)
        """
        xf = torch.fft.fft2(x, dim=(-2, -1))
        xf = torch.fft.fftshift(xf, dim=(-2, -1))

        amp = torch.abs(xf)
        pha = torch.angle(xf)

        del xf

        _, _, _, W = x.shape
        w_slice = W // 2 + 1

        amp_left = amp[:, :, :, :w_slice]
        pha_left = pha[:, :, :, :w_slice]

        return amp_left, pha_left

class IFFT(nn.Module):
    def __init__(self):
        super(IFFT, self).__init__()

    def forward(self, amp_left, pha_left, orig_width):
        """
        Args:
            amp_left: Processed left half of Amp spectrum [B, C, H, W//2 + 1]
            pha_left: Processed left half of Pha spectrum [B, C, H, W//2 + 1]
            orig_width: The original width (W) of the spatial features
        Returns:
            x: Reconstructed spatial features [B, C, H, W]
        """
        W = orig_width
        H = amp_left.shape[-2]

        if W % 2 == 0:
            amp_sliced = amp_left[:, :, :, 1:-1]
            pha_sliced = pha_left[:, :, :, 1:-1]
        else:
            amp_sliced = amp_left[:, :, :, :-1]
            pha_sliced = pha_left[:, :, :, :-1]

        amp_mirrored = torch.flip(amp_sliced, dims=[-1])
        pha_mirrored = -torch.flip(pha_sliced, dims=[-1])

        if H % 2 == 0:
            amp_mirrored = torch.cat([
                amp_mirrored[:, :, 0:1, :],
                torch.flip(amp_mirrored[:, :, 1:, :], dims=[-2])
            ], dim=-2)

            pha_mirrored = torch.cat([
                pha_mirrored[:, :, 0:1, :],
                torch.flip(pha_mirrored[:, :, 1:, :], dims=[-2])
            ], dim=-2)
        else:
            amp_mirrored = torch.flip(amp_mirrored, dims=[-2])
            pha_mirrored = torch.flip(pha_mirrored, dims=[-2])

        amp_full = torch.cat([amp_left, amp_mirrored], dim=-1)
        pha_full = torch.cat([pha_left, pha_mirrored], dim=-1)

        xf_shifted = torch.polar(abs=amp_full, angle=pha_full)
        xf_unshifted = torch.fft.ifftshift(xf_shifted, dim=(-2, -1))
        del xf_shifted

        x_complex = torch.fft.ifft2(xf_unshifted, dim=(-2, -1))
        del xf_unshifted

        x = torch.real(x_complex)
        del x_complex

        return x

class Phase_Path(nn.Module):
    def __init__(self, channels=64):
        super(Phase_Path, self).__init__()
        self.channels = channels

        # 1. Network to process concatenated sin/cos components
        self.phase_process_net = nn.Sequential(
            nn.Conv2d(channels * 2, channels * 2, kernel_size=1),
            nn.Tanh(),
            nn.Conv2d(channels * 2, channels * 2, kernel_size=1),
            nn.Tanh()
        )

        # 2. IFFT module
        self.ifft = IFFT()

        # 3. Main branch after subtraction (Depthwise Separable Conv)
        self.main_branch = nn.Sequential(
            # Depthwise Conv
            nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1, groups=channels),
            # Pointwise Conv
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.SiLU(inplace=True)
        )

        # 4. Residual branch after subtraction
        self.residual_branch = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, pha, amp, x_original):
        """
        Processes the phase spectrum and reconstructs spatial features.

        Args:
            pha: Phase spectrum [B, C, H, W]
            amp: Amplitude spectrum [B, C, H, W]
            x_original: Original spatial features before FFT [B, C, H, W]

        Returns:
            out: Processed spatial features [B, C, H, W]
        """
        # Phase processing
        cos_pha = torch.cos(pha)
        sin_pha = torch.sin(pha)
        ep = torch.cat([cos_pha, sin_pha], dim=1)
        processed_ep = self.phase_process_net(ep)
        y_new, x_new = torch.chunk(processed_ep, 2, dim=1)
        pha_out = torch.atan2(y_new, x_new)

        # IFFT with original amplitude and new phase
        x_recon = self.ifft(amp, pha_out, x_original.shape[3])

        x_sub = x_original - x_recon

        main_out = self.main_branch(x_sub)
        res_out = self.residual_branch(x_sub)

        main_out.add_(res_out)

        return main_out

class Amplitude_Path(nn.Module):
    def __init__(self, channels=64, num_heads=8, psa_kwargs={}, polar_kwargs={}):
        super().__init__()
        self.channels = channels
        self.num_heads = num_heads

        assert channels % num_heads == 0, f"Channels ({channels}) must be divisible by num_heads ({num_heads})"
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))

        # Pre-Normalization Layers
        self.norm_q = nn.LayerNorm(channels)
        self.norm_k = nn.LayerNorm(channels)
        self.norm_v = nn.LayerNorm(channels)

        self.psa1 = PSA(channels=self.channels, **psa_kwargs, **polar_kwargs)
        self.psa2 = PSA(channels=self.channels, **psa_kwargs, **polar_kwargs)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=1)
        self.ifft = IFFT()

    def forward(self, amp_high, pha_orig, amp_low, x_original):
        qsa_out = self.psa1(amp_high, amp_low)

        # Reshape for channel attention.
        B, C, H, W = amp_high.shape
        L = H * W

        query = self.norm_q(qsa_out.flatten(2).transpose(1, 2)).transpose(1, 2).view(B, self.num_heads, C // self.num_heads, L)
        key = self.norm_k(amp_high.flatten(2).transpose(1, 2)).transpose(1, 2).view(B, self.num_heads, C // self.num_heads, L)
        value = self.norm_v(amp_high.flatten(2).transpose(1, 2)).transpose(1, 2).view(B, self.num_heads, C // self.num_heads, L)

        query = torch.nn.functional.normalize(query, dim=-1)
        key = torch.nn.functional.normalize(key, dim=-1)

        attn = (query @ key.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)
        attn_output = attn @ value
        attn_output_img = attn_output.view(B, C, H, W)

        res1_out = amp_high + attn_output_img
        conv2_out = self.conv2(res1_out)
        psa2_out = self.psa2(conv2_out, amp_low)
        psa2_out.add_(res1_out)
        amp_final = torch.relu_(psa2_out)
        spatial_recon = self.ifft(amp_final, pha_orig, x_original.shape[3])
        final_output = x_original - spatial_recon

        return final_output


class FDF_Decoder(nn.Module):
    def __init__(self, channels=64):
        super(FDF_Decoder, self).__init__()
        self.fusion_conv = nn.Conv2d(channels * 2, channels, kernel_size=1)

    def forward(self, amp_out, phase_out, encoder_out):
        """
        Args:
            amp_out: Output from the amplitude branch [B, C, H, W]
            phase_out: Output from the phase branch [B, C, H, W]
            encoder_out: Encoder reference feature [B, C, H, W]

        Returns:
            Fused output [B, C, H, W]
        """
        fused = torch.cat([amp_out, phase_out], dim=1)
        fused = self.fusion_conv(fused)
        fused.add_(encoder_out)
        return fused


class FDF(nn.Module):
    def __init__(self, in_channels=384, channels=64, num_heads=8, config_path='config/High_Branch.yaml', S=None, N_ang=None):
        super(FDF, self).__init__()

        config = load_config(config_path)
        high_branch_config = config.get('High_Branch', {})
        psa_kwargs = high_branch_config.get('PSA', {})
        polar_kwargs = high_branch_config.get('Polar_Transform', {})

        if S is not None:
            psa_kwargs['S'] = S
        if N_ang is not None:
            psa_kwargs['N_ang'] = N_ang
        amp_path_kwargs = high_branch_config.get('Amplitude_Path', {})

        num_heads = amp_path_kwargs.get('num_heads', num_heads)

        self.encoder = FDF_Encoder(in_channels=in_channels, out_channels=channels)
        self.norm = LayerNorm(dim=channels)
        self.fft = FFT()

        self.phase_path = Phase_Path(channels=channels)
        self.amplitude_path = Amplitude_Path(channels=channels, num_heads=num_heads, psa_kwargs=psa_kwargs, polar_kwargs=polar_kwargs)
        self.decoder = FDF_Decoder(channels=channels)

    def forward(self, x_high, x_low):
        """
        Args:
            x_high: High-frequency features from RoUP [B, 384, H, W]
            x_low: Low-frequency features from Low_Frequency_Branch [B, 64, H, W]
        Returns:
            out: Fused features [B, 64, H, W]
        """
        if self.training and x_high.requires_grad:
            def fdf_core(xh, xl):
                xh_encoded = self.encoder(xh)
                xh_norm = self.norm(xh_encoded)
                amp_h, pha_h = self.fft(xh_norm)
                xl_norm = self.norm(xl)
                amp_l, _ = self.fft(xl_norm)
                amp_out = self.amplitude_path(amp_h, pha_h, amp_l, xh_norm)
                pha_out = self.phase_path(pha_h, amp_h, xh_norm)
                return self.decoder(amp_out, pha_out, xh_encoded)

            return checkpoint.checkpoint(fdf_core, x_high, x_low, use_reentrant=False)

        else:
            x_high_encoded = self.encoder(x_high)
            x_high_norm = self.norm(x_high_encoded)
            amp_high, pha_high = self.fft(x_high_norm)

            x_low_norm = self.norm(x_low)
            amp_low, _ = self.fft(x_low_norm)

            amp_path_output = self.amplitude_path(amp_high, pha_high, amp_low, x_high_norm)
            phase_path_output = self.phase_path(pha_high, amp_high, x_high_norm)

            return self.decoder(amp_path_output, phase_path_output, x_high_encoded)
