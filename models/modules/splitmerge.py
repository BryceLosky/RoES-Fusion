import torch
from torch import nn
from torch.nn import functional as F
import pywt
import math

def dct_matrix(n):
    """DCT-II"""
    ret = torch.Tensor(n, n)

    for k in range(n):
        for i in range(n):
            f = math.sqrt(1. / (2. * n)) if k > 0 else math.sqrt(1. / (4. * n))
            ret[k, i] = f * math.cos(math.pi * k * (2. * i + 1.) / (2. * n))

    return 2. * ret

class DCTSplit(nn.Module):
    def __init__(self, in_channels, channel_multiplier, dilate, c_channels, stride=1):
        super(DCTSplit, self).__init__()

        self.in_channels = in_channels
        self.channel_multiplier = channel_multiplier
        self.dilate = dilate
        self.stride = stride
        self.c_channels = c_channels

        self.out_channels = in_channels * channel_multiplier

        kernel_size = int(self.out_channels ** 0.5)
        kernel_shape = ((self.out_channels, in_channels) + (kernel_size, kernel_size))
        kernel_transposed_shape = ((in_channels, self.out_channels) + (kernel_size, kernel_size))

        self.kernel_matrix = dct_matrix(self.out_channels).cuda()
        self.kernel_matrix_transposed = torch.flip(self.kernel_matrix, [1])
        self.kernel = self.kernel_matrix.reshape(kernel_shape)
        self.kernel_transposed = self.kernel_matrix_transposed.reshape(kernel_transposed_shape)

        self.psize = int(self.kernel.size(3) / 2) * self.dilate
        self.paddsz = math.floor(self.kernel.size(3) / 2) * self.dilate
        self.normalize = self.stride ** 2 / (self.channel_multiplier * self.in_channels)

    def forward(self, x):
        if self.kernel.size(3) % 2 == 0:
            x = F.pad(x, (self.psize - self.dilate, self.psize, self.psize - self.dilate, self.psize), mode='replicate')
        else:
            x = F.pad(x, (self.paddsz, self.paddsz, self.paddsz, self.paddsz), mode='replicate')

        # pylint: disable=E1102
        fx = F.conv2d(x, self.kernel, stride=self.stride, dilation=self.dilate) # type: ignore

        xc = fx[:, :self.c_channels, :, :].contiguous()
        xd = fx[:, self.c_channels:, :, :].contiguous()
        return xc, xd

    def inverse(self, xc, xd):
        x = torch.cat((xc, xd), 1)

        if self.stride == 2:
        # pylint: disable=E1102
            # Apply transposed convolution in order to invert the downsampling.
            x = F.conv_transpose2d(x, self.kernel, stride=self.stride, groups=self.in_channels) # type: ignore
        else:
            if self.kernel.size(3) % 2 == 0:
                x = F.pad(x, (self.psize, self.psize - self.dilate, self.psize, self.psize - self.dilate), mode='replicate')
            else:
                x = F.pad(x, (self.paddsz, self.paddsz, self.paddsz, self.paddsz), mode='replicate')
            # pylint: disable=E1102
        x = F.conv2d(x, self.kernel_transposed, stride=self.stride, dilation=self.dilate) # type: ignore

        x = x * self.normalize
        return x

    def get_kernel(self):
        return self.kernel_matrix

class waveletDecomp(nn.Module):
    def __init__(self, stride=2, c_channels=1):
        super(waveletDecomp, self).__init__()

        self.stride = stride
        self.c_channels = c_channels

        wavelet = pywt.Wavelet('haar') # pylint: disable=no-member # type: ignore
        dec_hi = torch.tensor(wavelet.dec_hi[::-1])
        dec_lo = torch.tensor(wavelet.dec_lo[::-1])

        self.register_buffer("filters_dec", torch.stack([dec_lo.unsqueeze(0) * dec_lo.unsqueeze(1),
                                        dec_lo.unsqueeze(0) * dec_hi.unsqueeze(1),
                                        dec_hi.unsqueeze(0) * dec_lo.unsqueeze(1),
                                        dec_hi.unsqueeze(0) * dec_hi.unsqueeze(1)], dim=0))
        self.filters_dec = self.filters_dec.unsqueeze(1)
        self.psize = int(self.filters_dec.size(3) / 2)

        rec_hi = torch.tensor(wavelet.rec_hi[::-1])
        rec_lo = torch.tensor(wavelet.rec_lo[::-1])
        self.register_buffer("filters_rec", torch.stack([rec_lo.unsqueeze(0) * rec_lo.unsqueeze(1),
                                        rec_lo.unsqueeze(0) * rec_hi.unsqueeze(1),
                                        rec_hi.unsqueeze(0) * rec_lo.unsqueeze(1),
                                        rec_hi.unsqueeze(0) * rec_hi.unsqueeze(1)], dim=0))
        self.filters_rec = self.filters_rec.unsqueeze(0)

        self.register_buffer("filters_rec_transposed", torch.flip(self.filters_rec.permute(1, 0, 2, 3), [2, 3]))

    def forward(self, x):
        if self.stride == 1:
            x = F.pad(x, (self.psize - 1, self.psize, self.psize - 1, self.psize), mode='replicate')

        # pylint: disable=E1102
        repeated_filters_dec = self.filters_dec.repeat(x.shape[1], 1, 1, 1)
        coeff = F.conv2d(x, repeated_filters_dec, stride=self.stride, bias=None, padding=0, groups=x.shape[1]) # type: ignore

        # Fix: Reshape and permute to group frequencies together across channels
        # Current coeff shape: [B, C_in * 4, H, W] (Order: C1_LL, C1_LH, C1_HL, C1_HH, C2_LL...)
        # Target shape: [B, 4 * C_in, H, W] (Order: C1_LL, C2_LL, C3_LL, C1_LH...)
        b, c_all, h, w = coeff.shape
        c_in = x.shape[1]
        # Reshape to [B, C_in, 4, H, W]
        coeff = coeff.view(b, c_in, 4, h, w)
        # Permute to [B, 4, C_in, H, W]
        coeff = coeff.permute(0, 2, 1, 3, 4).contiguous()
        # Flatten back to [B, 4 * C_in, H, W]
        out = coeff.view(b, c_all, h, w)

        out = out / 2
        xc = out[:, :self.c_channels, :, :].contiguous()
        xd = out[:, self.c_channels:, :, :].contiguous()
        return xc, xd

    def inverse(self, xc, xd):
        x = torch.cat((xc, xd), 1)
        if self.stride == 1:
            x = F.pad(x, (self.psize, self.psize - 1, self.psize, self.psize - 1), mode='replicate')

        # Inverse of the reshape/permute done in forward
        # Current x shape: [B, 4 * C_in, H, W] (Order: LLs, LHs, HLs, HHs)
        # Target for conv_transpose: [B, C_in * 4, H, W] (Order: C1_LL, C1_LH..., C2_LL...)
        b, c_all, h, w = x.shape
        # We need to know C_in. Typically c_all = 4 * C_in.
        c_in = c_all // 4
        # Reshape to [B, 4, C_in, H, W]
        x = x.view(b, 4, c_in, h, w)
        # Permute to [B, C_in, 4, H, W]
        x = x.permute(0, 2, 1, 3, 4).contiguous()
        # Flatten back to [B, C_in * 4, H, W]
        x = x.view(b, c_all, h, w)

        groups = x.shape[1] // 4
        if self.stride == 1:
        # pylint: disable=E1102
            repeated_filters = self.filters_rec.repeat(groups, 1, 1, 1)
            coeff = F.conv2d(x, repeated_filters, stride=self.stride, bias=None, padding=0, groups=groups) # type: ignore
        else:
        # pylint: disable=E1102
            repeated_filters = self.filters_rec_transposed.repeat(groups, 1, 1, 1)
            coeff = F.conv_transpose2d(x, repeated_filters, stride=self.stride,
                                                    bias=None, padding=0, groups=groups) # type: ignore
        out = coeff

        return (out * self.stride ** 2) / 2
