# SRNet class adapted from DDELab/deepsteganalysis (models/srnet.py):
# Copyright (c) 2021 DDE Lab, Binghamton University, NY. All Rights Reserved.
# Distributed under the DDE Lab license; see LICENSE.
"""SRNet (Boroumand, Chen, Fridrich, IEEE TIFS 2019), used as a frozen feature extractor.

Same class, module names and parameter names as the DDE Lab implementation
(github.com/DDELab/deepsteganalysis, models/srnet.py), so its checkpoints load
directly. The timm helpers used there are replaced by the equivalent plain PyTorch
layers (3x3 / 1x1 convs without bias, AvgPool2d(3, stride=2, padding=1)), so timm
isn't required.

`features(x)` returns the 512-d global-average-pooled output of the last block,
i.e. the input of the final FC layer. This is the per-image feature f(Y) for the
pooler. SRNet must have been trained on the same kind of images as the bags: grayscale
(1 channel) or RGB (3 channels); the channel count is read from the checkpoint.
To use a different detector, give it a `features(x) -> (B, d)` method.
"""
import torch
from torch import nn


def _conv(cin, cout, k, stride=1):
    return nn.Conv2d(cin, cout, kernel_size=k, stride=stride, padding=k // 2, bias=False)


class SRNet_layer1(nn.Module):
    def __init__(self, in_channels, out_channels, activation=nn.ReLU(), norm_layer=nn.BatchNorm2d, norm_kwargs={}):
        super().__init__()
        self.activation = activation
        self.conv = _conv(in_channels, out_channels, 3)
        self.norm = norm_layer(out_channels, **norm_kwargs)

    def forward(self, x):
        return self.activation(self.norm(self.conv(x)))


class SRNet_layer2(nn.Module):
    def __init__(self, in_channels, out_channels, activation=nn.ReLU(), norm_layer=nn.BatchNorm2d, norm_kwargs={}):
        super().__init__()
        self.layer1 = SRNet_layer1(in_channels, out_channels, activation, norm_layer, norm_kwargs)
        self.conv = _conv(out_channels, out_channels, 3)
        self.norm = norm_layer(out_channels, **norm_kwargs)

    def forward(self, inputs):
        return self.norm(self.conv(self.layer1(inputs))) + inputs


class SRNet_layer3(nn.Module):
    def __init__(self, in_channels, out_channels, activation=nn.ReLU(), norm_layer=nn.BatchNorm2d, norm_kwargs={}):
        super().__init__()
        self.layer1 = SRNet_layer1(in_channels, out_channels, activation, norm_layer, norm_kwargs)
        self.conv = _conv(out_channels, out_channels, 3)
        self.pool = nn.AvgPool2d(kernel_size=3, stride=2, padding=1)
        self.norm = norm_layer(out_channels, **norm_kwargs)
        self.resconv = _conv(in_channels, out_channels, 1, stride=2)
        self.resnorm = norm_layer(out_channels, **norm_kwargs)

    def forward(self, inputs):
        x = self.pool(self.norm(self.conv(self.layer1(inputs))))
        return self.resnorm(self.resconv(inputs)) + x


class SRNet_layer4(nn.Module):
    def __init__(self, in_channels, out_channels, activation=nn.ReLU(), norm_layer=nn.BatchNorm2d, norm_kwargs={}):
        super().__init__()
        self.layer1 = SRNet_layer1(in_channels, out_channels, activation, norm_layer, norm_kwargs)
        self.conv = _conv(out_channels, out_channels, 3)
        self.norm = norm_layer(out_channels, **norm_kwargs)

    def forward(self, inputs):
        return self.norm(self.conv(self.layer1(inputs)))


class SRNet(nn.Module):
    feature_dim = 512

    def __init__(self, in_chans=1, num_classes=2, activation=nn.ReLU(), norm_layer=nn.BatchNorm2d,
                 norm_kwargs={}, **kwargs):
        super().__init__()
        self.in_chans = in_chans
        self.global_pooling = nn.AdaptiveAvgPool2d(1)
        specs = [(SRNet_layer1, [64, 16]), (SRNet_layer2, [16, 16, 16, 16, 16]),
                 (SRNet_layer3, [16, 64, 128, 256]), (SRNet_layer4, [512])]
        c = in_chans
        blocks = []
        for layer, outs in specs:
            block = []
            for o in outs:
                block.append(layer(c, o, activation=activation, norm_layer=norm_layer, norm_kwargs=norm_kwargs))
                c = o
            blocks.append(nn.Sequential(*block))
        self.block1, self.block2, self.block3, self.block4 = blocks
        self.fc = nn.Linear(c, num_classes, bias=True)

    def forward_features(self, x):
        return self.block4(self.block3(self.block2(self.block1(x))))

    def features(self, x):
        """(B, C, H, W) -> (B, 512) pooled features, the input of the FC layer.

        C must equal the channels SRNet was trained on (1 = grayscale, 3 = RGB)."""
        if x.shape[1] != self.in_chans:
            raise ValueError(f"SRNet was trained on {self.in_chans}-channel images but got "
                             f"{x.shape[1]}-channel input; train SRNet on the same kind of images as your bags")
        return self.global_pooling(self.forward_features(x)).flatten(1)

    def forward(self, x):
        return self.fc(self.features(x))


def load_srnet(path, device="cpu", key_map=None, strip_prefixes=("module.", "net.", "model.")):
    """Load trained SRNet weights, frozen and in eval mode.

    Accepts a plain state_dict or a Lightning checkpoint ({"state_dict": ...}) and strips
    common wrapper prefixes such as "net." used by the DDE Lab training code."""
    if not path:
        raise ValueError("load_srnet needs the path of trained SRNet weights")
    sd = torch.load(path, map_location="cpu", weights_only=False)
    sd = sd.get("state_dict", sd)
    clean = {}
    for k, v in sd.items():
        for p in strip_prefixes:
            if k.startswith(p):
                k = k[len(p):]
        if key_map:
            k = key_map(k)
        clean[k] = v
    first = clean.get("block1.0.conv.weight")
    net = SRNet(in_chans=first.shape[1] if first is not None else 1,
                num_classes=clean["fc.weight"].shape[0] if "fc.weight" in clean else 2)
    missing, unexpected = net.load_state_dict(clean, strict=False)
    if missing or unexpected:
        raise RuntimeError(
            f"SRNet weights in {path} don't match this implementation.\n"
            f"  missing: {missing[:8]}{' ...' if len(missing) > 8 else ''}\n"
            f"  unexpected: {unexpected[:8]}{' ...' if len(unexpected) > 8 else ''}\n"
            f"Pass key_map=... to load_srnet or plug in your own detector class.")
    for p in net.parameters():
        p.requires_grad_(False)
    return net.eval().to(device)
