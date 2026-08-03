import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class Cross_attention(nn.Module):
    def __init__(self, in_channel, n_head=1, norm_groups=16):
        super().__init__()
        self.n_head = n_head
        self.norm_A = nn.GroupNorm(norm_groups, in_channel)
        self.norm_B = nn.GroupNorm(norm_groups, in_channel)
        self.qkv_A = nn.Conv2d(in_channel, in_channel * 3, 1, bias=False)
        self.out_A = nn.Conv2d(in_channel, in_channel, 1)

        self.qkv_B = nn.Conv2d(in_channel, in_channel * 3, 1, bias=False)
        self.out_B = nn.Conv2d(in_channel, in_channel, 1)

    def forward(self, x_A, x_B):
        batch, channel, height, width = x_A.shape
        L = height * width

        n_head = self.n_head
        head_dim = channel // n_head

        x_A = self.norm_A(x_A)
        qkv_A = self.qkv_A(x_A).view(batch, n_head, head_dim * 3, L).transpose(-1, -2)
        query_A, key_A, value_A = [t.contiguous() for t in qkv_A.chunk(3, dim=-1)]

        x_B = self.norm_B(x_B)
        qkv_B = self.qkv_B(x_B).view(batch, n_head, head_dim * 3, L).transpose(-1, -2)
        query_B, key_B, value_B = [t.contiguous() for t in qkv_B.chunk(3, dim=-1)]

        # Out_A: Query from B, Key/Value from A
        # Out_B: Query from A, Key/Value from B
        from torch.nn.attention import SDPBackend, sdpa_kernel
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
            out_A = F.scaled_dot_product_attention(query_B, key_A, value_A, is_causal=False)
        out_A = out_A.transpose(-1, -2).reshape(batch, channel, height, width)
        out_A = self.out_A(out_A) + x_A

        # Out_B: Query from A, Key/Value from B
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
            out_B = F.scaled_dot_product_attention(query_A, key_B, value_B, is_causal=False)
        out_B = out_B.transpose(-1, -2).reshape(batch, channel, height, width)
        out_B = self.out_B(out_B) + x_B

        return out_A, out_B