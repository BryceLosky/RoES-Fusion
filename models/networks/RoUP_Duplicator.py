import torch
import torch.nn as nn

from ..modules.RoUP import RoUP
from utils.config_loader import load_config


class RoUP_Duplicator(nn.Module):
    def __init__(self, config_path='config/RoUP.yaml', **roup_kwargs):
        super(RoUP_Duplicator, self).__init__()

        full_config = load_config(config_path)
        file_roup_params = full_config.get('RoUP', {}).get('RoUP_Module', {})
        roup_config = {
            'in_ch': 64,
            'pin_ch': 64,
            'uin_ch': 192,
        }
        roup_config.update(file_roup_params)
        roup_config.update(roup_kwargs)

        self.roup_ir = RoUP(**dict(roup_config))
        self.roup_vis = RoUP(**dict(roup_config))

    def forward(self, feat_ir: torch.Tensor, feat_vis: torch.Tensor):
        low_ir, high_ir = self.roup_ir(feat_ir)
        low_vis, high_vis = self.roup_vis(feat_vis)
        high_freq_out = torch.cat([high_ir, high_vis], dim=1)
        low_freq_out = torch.cat([low_ir, low_vis], dim=1)
        return high_freq_out, low_freq_out

    def forward_detailed(self, feat_ir: torch.Tensor, feat_vis: torch.Tensor):
        low_ir, high_ir, low_dir_ir = self.roup_ir.forward_detailed(feat_ir)
        low_vis, high_vis, low_dir_vis = self.roup_vis.forward_detailed(feat_vis)
        high_freq_out = torch.cat([high_ir, high_vis], dim=1)
        low_freq_out = torch.cat([low_ir, low_vis], dim=1)
        return high_freq_out, low_freq_out, low_dir_ir, low_dir_vis
