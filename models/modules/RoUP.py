import math

import torch
from torch import nn
import torch.utils.checkpoint as checkpoint

from models.modules.splitmerge import DCTSplit, waveletDecomp
from .f_conv import Fconv_PCA, Fconv_PCA_out


class StandardResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
        )
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.activation(x + self.block(x))


class StandardPredictorNet(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, f_ch: int, num_layers: int):
        super().__init__()
        layers: list[nn.Module] = [
            nn.Conv2d(in_ch, f_ch, kernel_size=3, padding=1, bias=False),
            nn.ReLU(inplace=True),
        ]
        for _ in range(int(num_layers)):
            layers.append(StandardResidualBlock(f_ch))
        layers.append(nn.Conv2d(f_ch, out_ch, kernel_size=3, padding=1, bias=False))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DirectionalResidualBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int, dilate: int):
        super().__init__()
        self.conv1 = Fconv_PCA(
            sizeP=kernel_size,
            inNum=channels,
            outNum=channels,
            padding=math.floor(kernel_size / 2) + dilate - 1,
            ifIni=False,
            bias=False,
            groups=1,
        )
        self.act1 = nn.ReLU(inplace=True)
        self.conv2 = Fconv_PCA(
            sizeP=kernel_size,
            inNum=channels,
            outNum=channels,
            padding=math.floor(kernel_size / 2) + dilate - 1,
            ifIni=False,
            bias=False,
            groups=1,
        )
        self.act2 = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act2(x + self.conv2(self.act1(self.conv1(x))))


class DirectionalUpdaterNet(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, f_ch: int, f_sz: int, num_layers: int, dilate: int):
        super().__init__()
        self.input_layer = nn.Sequential(
            Fconv_PCA(
                sizeP=f_sz,
                inNum=in_ch,
                outNum=f_ch,
                padding=math.floor(f_sz / 2) + dilate - 1,
                ifIni=True,
                bias=False,
            ),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.ModuleList(
            [DirectionalResidualBlock(f_ch, 2 * f_sz - 1, dilate) for _ in range(int(num_layers))]
        )
        self.output_layer = Fconv_PCA_out(
            sizeP=f_sz,
            inNum=f_ch,
            outNum=out_ch,
            padding=math.floor(f_sz / 2) + dilate - 1,
            bias=False,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.input_layer(x)
        for block in self.blocks:
            out = block(out)
        return self.output_layer(out)

    def forward_detailed(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        aggregated_output = self.forward(x)
        directional_output = self.output_layer.directional_features_buffer
        if directional_output is None:
            raise RuntimeError("Directional updater output is not available.")
        return aggregated_output, directional_output


class LiftingStep(nn.Module):
    def __init__(self, pin_ch: int, f_ch: int, uin_ch: int, f_sz: int, dilate: int, num_layers: int):
        super().__init__()
        self.predictor = StandardPredictorNet(pin_ch, uin_ch, f_ch, num_layers)
        self.updater = DirectionalUpdaterNet(uin_ch, pin_ch, f_ch, f_sz, num_layers, dilate)

    def forward(self, xc: torch.Tensor, xd: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        delta_high = self.predictor(xc)
        xd_new = xd - delta_high
        delta_low = self.updater(xd_new)
        xc_new = xc + delta_low
        return xc_new, xd_new

    def forward_detailed(self, xc: torch.Tensor, xd: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        delta_high = self.predictor(xc)
        xd_new = xd - delta_high
        delta_low, low_dir_pre_agg = self.updater.forward_detailed(xd_new)
        xc_new = xc + delta_low
        return xc_new, xd_new, low_dir_pre_agg

    def inverse(self, xc: torch.Tensor, xd: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        delta_low = self.updater(xd)
        xc_prev = xc - delta_low
        delta_high = self.predictor(xc_prev)
        xd_prev = xd + delta_high
        return xc_prev, xd_prev


class RoUP(nn.Module):
    def __init__(self, in_ch, pin_ch, f_ch, uin_ch, f_sz, dilate, num_layers, mode='wavelet', num_step=4):
        super().__init__()
        self.steps = nn.ModuleList(
            [LiftingStep(pin_ch, f_ch, uin_ch, f_sz, dilate, num_layers) for _ in range(num_step)]
        )
        if mode == 'dct':
            self.learnDownUp = DCTSplit(
                in_channels=in_ch,
                channel_multiplier=int((uin_ch + pin_ch) / in_ch),
                dilate=1,
                c_channels=pin_ch,
                stride=1,
            )
        elif mode == 'wavelet':
            self.learnDownUp = waveletDecomp(stride=1, c_channels=pin_ch)
        else:
            raise ValueError(f"Unsupported RoUP mode: {mode}")

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xc, xd = self.learnDownUp.forward(x)
        for step in self.steps:
            if self.training and x.requires_grad:
                xc, xd = checkpoint.checkpoint(step, xc, xd, use_reentrant=False)
            else:
                xc, xd = step(xc, xd)
        return xc, xd

    def forward_detailed(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        xc, xd = self.learnDownUp.forward(x)
        final_low_dir = None
        for step in self.steps:
            if self.training and x.requires_grad:
                xc, xd, final_low_dir = checkpoint.checkpoint(step.forward_detailed, xc, xd, use_reentrant=False)
            else:
                xc, xd, final_low_dir = step.forward_detailed(xc, xd)
        if final_low_dir is None:
            raise RuntimeError("RoUP did not produce directional low-frequency responses.")
        return xc, xd, final_low_dir

    def inverse(self, xc: torch.Tensor, xd: torch.Tensor) -> torch.Tensor:
        for step in reversed(self.steps):
            if self.training and (xc.requires_grad or xd.requires_grad):
                xc, xd = checkpoint.checkpoint(step.inverse, xc, xd, use_reentrant=False)
            else:
                xc, xd = step.inverse(xc, xd)
        return self.learnDownUp.inverse(xc, xd)
