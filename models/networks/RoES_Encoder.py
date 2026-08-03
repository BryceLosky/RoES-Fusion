import torch
import torch.nn as nn
import torch.utils.checkpoint as checkpoint
from ..modules.embedding import OverlapPatchEmbed
from ..modules.restormer import TransformerBlock
from ..modules.cross_attention import Cross_attention
from utils.config_loader import load_config

class RoES_Encoder(nn.Module):
    def __init__(self, config_path='config/Encoder_and_Decoder.yaml',
                 dim=64,
                 num_blocks=4,
                 heads=8,
                 ffn_expansion_factor=2,
                 bias=False,
                 LayerNorm_type='WithBias'):
        super(RoES_Encoder, self).__init__()

        # Load config
        config = load_config(config_path)
        encoder_config = config.get('Encoder_and_Decoder', {}).get('RoES_Encoder', {})

        dim = encoder_config.get('dim', dim)
        num_blocks = encoder_config.get('num_blocks', num_blocks)
        heads = encoder_config.get('heads', heads)
        LayerNorm_type = encoder_config.get('LayerNorm_type', LayerNorm_type)

        # Embedding layers for IR (1 channel) and VIS (1 channel, Y component)
        self.embed_ir = OverlapPatchEmbed(in_c=1, embed_dim=dim, bias=bias)
        self.embed_vis = OverlapPatchEmbed(in_c=1, embed_dim=dim, bias=bias)

        # Shared 4-layer Restormer encoder
        self.encoder = nn.Sequential(*[TransformerBlock(dim=dim, num_heads=heads, ffn_expansion_factor=ffn_expansion_factor,
                                                          bias=bias, LayerNorm_type=LayerNorm_type) for _ in range(num_blocks)])

        # Cross-attention module
        self.cross_attn = Cross_attention(in_channel=dim, n_head=1)

        # Fusion layer to combine outputs from cross-attention
        # self.fusion = nn.Conv2d(dim * 2, dim, kernel_size=1, bias=bias)

    def forward(self, ir_img, vis_img):
        # Ensure inputs are on the correct device
        device = ir_img.device
        vis_img = vis_img.to(device)

        # 1. Embed IR and VIS images to 64 channels
        feat_ir = self.embed_ir(ir_img)
        feat_vis = self.embed_vis(vis_img)

        # 2. Pass both through the shared Restormer encoder
        encoded_ir = self.encoder(feat_ir)
        encoded_vis = self.encoder(feat_vis)

        # 3. Apply cross-attention
        if self.training and encoded_ir.requires_grad:
            attn_ir, attn_vis = checkpoint.checkpoint(self.cross_attn, encoded_ir, encoded_vis, use_reentrant=False)
        else:
            attn_ir, attn_vis = self.cross_attn(encoded_ir, encoded_vis)

        # 4. Return the two feature maps separately
        return attn_ir, attn_vis
