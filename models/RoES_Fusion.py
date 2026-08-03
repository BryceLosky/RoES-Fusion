import torch
import torch.nn as nn

from models.networks.High_Frequency_Branch import FDF as High_Frequency_Branch
from models.networks.Low_Frequency_Branch import Low_Frequency_Branch
from models.networks.RoUP_Duplicator import RoUP_Duplicator
from models.networks.RoES_Decoder import RoES_Decoder
from models.networks.RoES_Encoder import RoES_Encoder


class RoES_Fusion(nn.Module):
    def __init__(self, config_path='config/Encoder_and_Decoder.yaml', S=None, N_ang=None):
        super(RoES_Fusion, self).__init__()
        self.encoder = RoES_Encoder(config_path=config_path)
        self.roup = RoUP_Duplicator()
        self.lfb = Low_Frequency_Branch()
        self.hfb = High_Frequency_Branch(in_channels=384, channels=64, num_heads=8, S=S, N_ang=N_ang)
        self.decoder = RoES_Decoder(config_path=config_path, dim=64, out_channels=1)

    def ycbcr_to_rgb(self, y, cb, cr):
        cb_shifted = cb - 0.5
        cr_shifted = cr - 0.5

        r = y + 1.402 * cr_shifted
        g = y - 0.344136 * cb_shifted - 0.714136 * cr_shifted
        b = y + 1.772 * cb_shifted

        return torch.clamp(torch.cat([r, g, b], dim=1), 0.0, 1.0)

    def forward(self, ir, vis_y, vis_cb, vis_cr, return_details=True):
        feat_ir, feat_vis = self.encoder(ir, vis_y)

        if return_details:
            high_freq, low_freq, low_dir_ir, low_dir_vis = self.roup.forward_detailed(feat_ir, feat_vis)
        else:
            high_freq, low_freq = self.roup(feat_ir, feat_vis)
            low_dir_ir, low_dir_vis = None, None

        fused_low = self.lfb(low_freq)

        with torch.amp.autocast(device_type=ir.device.type, enabled=False):
            fused_high = self.hfb(high_freq.float().contiguous(), fused_low.float().contiguous())

        fused_y = self.decoder(fused_high, fused_low, vis_y)
        fused_rgb = self.ycbcr_to_rgb(fused_y, vis_cb, vis_cr)

        return fused_y, fused_rgb, feat_ir, feat_vis, high_freq, low_freq, low_dir_ir, low_dir_vis
