import torch
import torch.nn as nn
from pytorch_msssim import SSIM

from utils.config_loader import load_config


class L1_Loss(nn.Module):
    def __init__(self):
        super(L1_Loss, self).__init__()
        self.l1 = nn.L1Loss()

    def forward(self, pred, target):
        return self.l1(pred, target)


class SSIM_Loss(nn.Module):
    def __init__(self, data_range=1.0, channel=64):
        super(SSIM_Loss, self).__init__()
        self.ssim = SSIM(data_range=data_range, size_average=True, channel=channel)

    def forward(self, pred, target):
        return 1 - self.ssim(pred, target)


class RoUPDecompositionLoss(nn.Module):
    def __init__(self, config_path='config/Loss.yaml'):
        super().__init__()
        full_config = load_config(config_path)
        cfg = full_config.get('Loss', {}).get('RoUP_Loss', {}).get('DecompositionLoss', {})
        self.expected_num_directions = int(cfg.get('N_theta', 8))
        self.delta = float(cfg.get('delta', 1e-6))

    def calculate_cc(self, tensor_a: torch.Tensor, tensor_b: torch.Tensor) -> torch.Tensor:
        tensor_a_flat = tensor_a.reshape(tensor_a.shape[0], -1)
        tensor_b_flat = tensor_b.reshape(tensor_b.shape[0], -1)
        tensor_a_centered = tensor_a_flat - tensor_a_flat.mean(dim=1, keepdim=True)
        tensor_b_centered = tensor_b_flat - tensor_b_flat.mean(dim=1, keepdim=True)
        sigma_a = torch.sqrt((tensor_a_centered ** 2).sum(dim=1, keepdim=True) + self.delta)
        sigma_b = torch.sqrt((tensor_b_centered ** 2).sum(dim=1, keepdim=True) + self.delta)
        covariance = (tensor_a_centered * tensor_b_centered).sum(dim=1, keepdim=True)
        return (covariance / (sigma_a * sigma_b)).view(-1)

    def forward(
        self,
        low_dir_ir: torch.Tensor,
        low_dir_vis: torch.Tensor,
        high_ir: torch.Tensor,
        high_vis: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if low_dir_ir.shape != low_dir_vis.shape:
            raise ValueError('Directional low-frequency tensors must have the same shape.')

        num_directions = low_dir_ir.shape[-1]
        if self.expected_num_directions and num_directions != self.expected_num_directions:
            raise ValueError(
                f'Expected {self.expected_num_directions} directional subspaces, but received {num_directions}.'
            )

        low_loss_sum = torch.zeros(low_dir_ir.shape[0], device=low_dir_ir.device)
        for theta in range(num_directions):
            low_loss_sum += 1 - self.calculate_cc(low_dir_ir[..., theta], low_dir_vis[..., theta])
        low_loss = (low_loss_sum / num_directions).mean()
        high_loss = self.calculate_cc(high_ir, high_vis).pow(2).mean()
        return low_loss, high_loss


class RoUP_Loss(nn.Module):
    def __init__(self, data_range=255.0, config_path='config/Loss.yaml'):
        super(RoUP_Loss, self).__init__()
        full_config = load_config(config_path)
        ssim_config = full_config.get('Loss', {}).get('RoUP_Loss', {}).get('SSIM_Loss', {})

        self.l1_loss_fn = L1_Loss()
        self.ssim_loss_fn = SSIM_Loss(
            data_range=ssim_config.get('data_range', data_range),
            channel=ssim_config.get('channel', 64),
        )
        self.decomposition_loss_fn = RoUPDecompositionLoss(config_path)

    def forward(
        self,
        orig_ir: torch.Tensor,
        orig_vis: torch.Tensor,
        feat_high: torch.Tensor,
        feat_low: torch.Tensor,
        roup_model,
        low_dir_ir: torch.Tensor,
        low_dir_vis: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        high_ir, high_vis = torch.chunk(feat_high, 2, dim=1)
        low_ir, low_vis = torch.chunk(feat_low, 2, dim=1)

        rec_ir = roup_model.roup_ir.inverse(low_ir, high_ir)
        rec_vis = roup_model.roup_vis.inverse(low_vis, high_vis)

        with torch.autocast(device_type=rec_ir.device.type, enabled=False):
            rec_ir_float = rec_ir.float()
            orig_ir_float = orig_ir.float()
            rec_vis_float = rec_vis.float()
            orig_vis_float = orig_vis.float()

            rec_l1 = self.l1_loss_fn(rec_ir_float, orig_ir_float) + self.l1_loss_fn(rec_vis_float, orig_vis_float)
            rec_ssim = self.ssim_loss_fn(rec_ir_float, orig_ir_float) + self.ssim_loss_fn(rec_vis_float, orig_vis_float)
            low_loss, high_loss = self.decomposition_loss_fn(
                low_dir_ir.float(),
                low_dir_vis.float(),
                high_ir.float(),
                high_vis.float(),
            )

        return {
            'rec_l1': rec_l1,
            'rec_ssim': rec_ssim,
            'low_loss': low_loss,
            'high_loss': high_loss,
        }
