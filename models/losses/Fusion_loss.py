import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from pytorch_msssim import SSIM
import os
from utils.config_loader import load_config
import kornia.losses as K_losses
import torchvision

class VGGLoss(nn.Module):
    def __init__(self, device):
        super(VGGLoss, self).__init__()
        vgg = torchvision.models.vgg16(weights=torchvision.models.VGG16_Weights.DEFAULT).features.to(device).eval()
        for param in vgg.parameters():
            param.requires_grad = False
        # Select layers, e.g., relu1_2, relu2_2, relu3_3, relu4_3
        self.slices = nn.ModuleList([vgg[:4], vgg[4:9], vgg[9:16], vgg[16:23]])
        self.mse = nn.MSELoss()
        # ImageNet normalization
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device))

        # Weights for different layers to balance their contributions
        self.weights = [1.0 / 32, 1.0 / 16, 1.0 / 8, 1.0 / 4]

    def forward(self, fused, ir, vis):
        # replicate channels if needed
        if fused.shape[1] == 1:
            fused = fused.repeat(1, 3, 1, 1)
        if ir.shape[1] == 1:
            ir = ir.repeat(1, 3, 1, 1)
        if vis.shape[1] == 1:
            vis = vis.repeat(1, 3, 1, 1)

        fused = (fused - self.mean) / self.std
        ir = (ir - self.mean) / self.std
        vis = (vis - self.mean) / self.std

        loss = 0.0
        x_f, x_ir, x_vis = fused, ir, vis
        for slice_idx in range(len(self.slices)):
            x_f = self.slices[slice_idx](x_f)
            x_ir = self.slices[slice_idx](x_ir)
            x_vis = self.slices[slice_idx](x_vis)

            # max perceptual feature
            target = torch.max(x_ir, x_vis)
            loss += self.weights[slice_idx] * self.mse(x_f, target)
        return loss

class Sobel(nn.Module):
    """
    A non-trainable Sobel operator to calculate image gradients.
    """
    def __init__(self, device):
        super(Sobel, self).__init__()
        # Sobel kernels
        kernel_x = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).view(1, 1, 3, 3)
        kernel_y = torch.tensor([[-1., -2., -1.], [0., 0., 0.], [1., 2., 1.]]).view(1, 1, 3, 3)

        self.conv_x = nn.Conv2d(1, 1, kernel_size=3, stride=1, padding=1, bias=False)
        self.conv_y = nn.Conv2d(1, 1, kernel_size=3, stride=1, padding=1, bias=False)

        # Set fixed weights
        self.conv_x.weight.data = kernel_x.to(device)
        self.conv_y.weight.data = kernel_y.to(device)

        # Make layers non-trainable
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, x):
        """
        Calculates the gradient magnitude of an input image.
        |Gx| + |Gy|
        """
        # Assumes input is grayscale [B, 1, H, W]
        # If input is RGB, we can average channels first
        if x.shape[1] > 1:
            x = torch.mean(x, dim=1, keepdim=True)

        g_x = self.conv_x(x)
        g_y = self.conv_y(x)

        # Gradient magnitude
        grad_mag = torch.abs(g_x) + torch.abs(g_y)
        return grad_mag

class FusionLoss(nn.Module):
    """
    Implements a fusion loss composed of three parts:
    1. Max-Intensity Loss (L_int)
    2. Max-Gradient Loss (L_grad)
    3. Structural Similarity Loss (L_ssim)
    """
    def __init__(self, device, config_path='config/Loss.yaml'):
        super(FusionLoss, self).__init__()
        self.device = device

        # Load config
        full_config = load_config(config_path)
        self.cfg = full_config.get('Loss', {}).get('FusionLoss', {})

        # Defaults
        defaults = {
            'ssim_data_range': 1.0,
            'ssim_channel': 1,
            'ssim_window_size': 11,
            'ssim_w_ir': 0.5,
            'ssim_w_vis': 0.5
        }

        # If config load failed or keys missing, fill with defaults
        for k, v in defaults.items():
            if k not in self.cfg:
                self.cfg[k] = v

        # Initialize Sobel operator
        self.sobel = Sobel(device=self.device)

        # Initialize SSIM module
        self.ssim = SSIM(
            data_range=self.cfg['ssim_data_range'],
            size_average=True,
            channel=self.cfg['ssim_channel'],
            win_size=self.cfg['ssim_window_size']
        )
        self.ssim_channel = self.cfg['ssim_channel']

        # L1 loss for intensity and gradient
        self.l1_loss = nn.L1Loss()

        # TV loss for smoothness
        self.tv_loss = K_losses.TotalVariation()

        # VGG loss for perceptual similarity
        self.vgg_loss = VGGLoss(device=self.device)

    def forward(self, i_f, i_ir, i_vis):
        """
        Calculates the three components of the fusion loss.

        Args:
            i_f: The fused image.
            i_ir: The infrared source image.
            i_vis: The visible source image.

        Returns:
            A dictionary containing the three individual loss values.
        """
        # Convert fused image to grayscale if it's RGB, for intensity and SSIM loss
        i_f_gray = i_f
        if i_f.shape[1] == 3:
            # Using standard RGB to grayscale conversion weights
            rgb_weights = torch.tensor([0.299, 0.587, 0.114], device=i_f.device).view(1, 3, 1, 1)
            i_f_gray = torch.sum(i_f * rgb_weights, dim=1, keepdim=True)

        # --- 1. Intensity Loss (L_int) ---
        target_intensity = torch.max(i_ir, i_vis)
        l_int = self.l1_loss(i_f_gray, target_intensity)

        # --- 2. Gradient Loss (L_grad) ---
        # Get raw gradients (with sign/direction) from Sobel
        g_x_f = self.sobel.conv_x(i_f_gray)
        g_y_f = self.sobel.conv_y(i_f_gray)

        g_x_ir = self.sobel.conv_x(i_ir)
        g_y_ir = self.sobel.conv_y(i_ir)

        g_x_vis = self.sobel.conv_x(i_vis)
        g_y_vis = self.sobel.conv_y(i_vis)

        # Calculate gradient magnitudes for decision making
        mag_ir = torch.abs(g_x_ir) + torch.abs(g_y_ir)
        mag_vis = torch.abs(g_x_vis) + torch.abs(g_y_vis)

        # Create mask: 1 where IR has stronger gradient, 0 where VIS has stronger
        mask_ir = (mag_ir >= mag_vis).float()
        mask_vis = 1.0 - mask_ir

        # Construct target gradients preserving direction and sign of the winner
        target_g_x = mask_ir * g_x_ir + mask_vis * g_x_vis
        target_g_y = mask_ir * g_y_ir + mask_vis * g_y_vis

        # Compute L1 loss on both x and y components separately to enforce direction
        l_grad = self.l1_loss(g_x_f, target_g_x) + self.l1_loss(g_y_f, target_g_y)

        # --- 3. SSIM Loss (L_ssim) ---
        # Note: SSIM loss is 1 - SSIM.
        # Here we average the SSIM loss against both source images.
        # Force float32 for SSIM calculation to avoid NaN in AMP
        with torch.autocast(device_type=self.device.type, enabled=False):
            ssim_loss_ir = 1 - self.ssim(i_f_gray.float(), i_ir.float())
            ssim_loss_vis = 1 - self.ssim(i_f_gray.float(), i_vis.float())

            w_ir = self.cfg['ssim_w_ir']
            w_vis = self.cfg['ssim_w_vis']

            l_ssim = w_ir * ssim_loss_ir + w_vis * ssim_loss_vis

        # --- 4. TV Loss (L_tv) ---
        # Normalize TV loss by image size to make it invariant to resolution
        # and keep the loss magnitude manageable
        h, w = i_f_gray.shape[2], i_f_gray.shape[3]
        l_tv = self.tv_loss(i_f_gray).mean() / (h * w)

        # --- 5. VGG Perceptual Loss (L_vgg) ---
        with torch.autocast(device_type=self.device.type, enabled=False):
            l_vgg = self.vgg_loss(i_f_gray.float(), i_ir.float(), i_vis.float())

        return {
            'l_int': l_int,
            'l_grad': l_grad,
            'l_ssim': l_ssim,
            'l_tv': l_tv,
            'l_vgg': l_vgg
        }
