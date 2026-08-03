import torch
import torch.nn as nn
from ..modules.restormer import Restormer_Decoder
from utils.config_loader import load_config

class RoES_Decoder(nn.Module):
    def __init__(self, config_path='config/Encoder_and_Decoder.yaml',
                 dim=64,
                 out_channels=1,
                 num_blocks=4,
                 heads=8,
                 ffn_expansion_factor=2,
                 bias=False,
                 LayerNorm_type='WithBias'):
        """
        RoES decoder module.
        Fuses low-frequency and high-frequency features with a Restormer decoder.
        """
        super(RoES_Decoder, self).__init__()

        config = load_config(config_path)
        decoder_config = config.get('Encoder_and_Decoder', {}).get('RoES_Decoder', {})

        dim = decoder_config.get('dim', dim)
        num_blocks = decoder_config.get('num_blocks', num_blocks)
        heads = decoder_config.get('heads', heads)

        self.decoder = Restormer_Decoder(
            inp_channels=out_channels,
            out_channels=out_channels,
            dim=dim,
            num_blocks=num_blocks,
            heads=heads,
            ffn_expansion_factor=ffn_expansion_factor,
            bias=bias,
            LayerNorm_type=LayerNorm_type
        )

    def forward(self, feat_high, feat_low, base_residual):
        """
        Args:
            feat_high: High-frequency features [B, 64, H, W]
            feat_low: Low-frequency features [B, 64, H, W]
            base_residual: Residual guidance image [B, 1, H, W]

        Returns:
            fused_img: Final fused Y image [B, 1, H, W]
        """

        fused_img = self.decoder(
            base_feature=feat_low,
            detail_feature=feat_high,
            inp_img=base_residual
        )

        return fused_img
