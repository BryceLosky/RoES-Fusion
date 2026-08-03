import torch
import torch.nn as nn

class OverlapPatchEmbed(nn.Module):
    def __init__(self, in_c=3, embed_dim=64, bias=False):
        super(OverlapPatchEmbed, self).__init__()

        self.proj = nn.Conv2d(in_c, embed_dim, kernel_size=3,stride=1, padding=1, bias=bias)

    def forward(self, x):
        x = self.proj(x)
        return x
