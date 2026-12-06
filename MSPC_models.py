"""
MSPC (Multi-Scale Parallel Convolution) models.

Usage in config.py:
    config['model_type']   = 'SMP'
    config['model_to_load'] = 'densenet121*MSPC4UnetPlusPlus'
    config['decoder_attention'] = None   # or 'scse'

The encoder can be any SMP-compatible encoder (mobilenet_v2, resnet50, efficientnet-b4, …).
The MSPC block is inserted at the bottleneck (last encoder feature map) before decoding.

MSPC UNet++ ablation names:
    MSPC1UnetPlusPlus: one standard 3x3 branch (single-scale baseline)
    MSPC2UnetPlusPlus: standard 3x3 + depthwise-separable 5x5 and 7x7
    MSPC3UnetPlusPlus: standard 3x3 + dilated 3x3 branches (rates 3 and 5)
    MSPC4UnetPlusPlus: full MSPC (standard + depthwise-separable + dilated)
    MSPC5UnetPlusPlus: MSPC4 with dense 5x5/7x7 instead of depthwise-separable

MSPC4 is the proposed model. MSPC5 is intentionally more expensive and isolates
the efficiency/accuracy trade-off of the depthwise-separable branches.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import segmentation_models_pytorch as smp
import numpy as np


# ─────────────────────────────────────────────
# Squeeze-Excitation Block
# ─────────────────────────────────────────────
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, max(1, channels // reduction), bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(max(1, channels // reduction), channels, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        w = self.pool(x).view(b, c)
        w = self.fc(w).view(b, c, 1, 1)
        return x * w


# ─────────────────────────────────────────────
# MSPC Block (Multi-Scale Parallel Conv)
# Branch spec: (convolution kind, kernel size, dilation rate).
# ─────────────────────────────────────────────
def make_mspc_branch(kind, kernel_size, dilation, in_channels, branch_channels):
    """Build one spatial-size-preserving MSPC branch."""
    padding = dilation * (kernel_size - 1) // 2
    if kind == 'std':
        layers = [nn.Conv2d(in_channels, branch_channels, kernel_size,
                            padding=padding, dilation=dilation, bias=False)]
    elif kind == 'dw':
        layers = [
            nn.Conv2d(in_channels, in_channels, kernel_size, padding=padding,
                      dilation=dilation, groups=in_channels, bias=False),
            nn.Conv2d(in_channels, branch_channels, 1, bias=False),
        ]
    else:
        raise ValueError('Unknown MSPC branch kind: %s' % kind)
    return nn.Sequential(*layers, nn.BatchNorm2d(branch_channels), nn.ReLU(inplace=True))


# Compact, orthogonal variants for a reviewer-facing ablation table.
MSPC_VARIANTS = {
    'mspc1': [('std', 3, 1)],
    'mspc2': [('std', 3, 1), ('dw', 5, 1), ('dw', 7, 1)],
    'mspc3': [('std', 3, 1), ('std', 3, 3), ('std', 3, 5)],
    'mspc4': [('std', 3, 1), ('dw', 5, 1), ('dw', 7, 1),
              ('std', 3, 3), ('std', 3, 5)],
    'mspc5': [('std', 3, 1), ('std', 5, 1), ('std', 7, 1),
              ('std', 3, 3), ('std', 3, 5)],
}


class MSPCBlock(nn.Module):
    def __init__(self, in_channels, out_channels, variant='mspc4'):
        super().__init__()
        if variant not in MSPC_VARIANTS:
            raise ValueError('Unknown MSPC variant: %s. Available: %s' %
                             (variant, ', '.join(MSPC_VARIANTS)))
        self.variant = variant
        self.branch_specs = MSPC_VARIANTS[variant]
        # Keep every branch at the original full-MSPC width (e.g. 204 for a
        # 1024-channel bottleneck).  Thus an ablation removes a branch rather
        # than silently widening the remaining branches to compensate.
        branch_channels = max(1, out_channels // 5)
        self.branches = nn.ModuleList([
            make_mspc_branch(kind, kernel_size, dilation, in_channels, branch_channels)
            for kind, kernel_size, dilation in self.branch_specs
        ])

        self.fuse = nn.Sequential(
            nn.Conv2d(branch_channels * len(self.branch_specs), out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.se = SEBlock(out_channels)

        self.residual = (
            nn.Conv2d(in_channels, out_channels, 1, bias=False)
            if in_channels != out_channels else nn.Identity()
        )

    def forward(self, x):
        out = torch.cat([branch(x) for branch in self.branches], dim=1)
        out = self.fuse(out)
        out = self.se(out)
        return out + self.residual(x)


# ─────────────────────────────────────────────
# Base class: shared encoder + MSPC bottleneck logic
# ─────────────────────────────────────────────
class _MSPCBase(nn.Module):
    """Shared setup used by both MSPCUnet and MSPCUNetPlusPlus."""

    def _build(self, base_model, deep_supervision, num_classes, mspc_variant):
        self.deep_supervision = deep_supervision
        self.base = base_model

        bottleneck_ch = self.base.encoder.out_channels[-1]
        self.mspc = MSPCBlock(bottleneck_ch, bottleneck_ch, variant=mspc_variant)

    def _encode_decode(self, x):
        features = self.base.encoder(x)
        features[-1] = self.mspc(features[-1])
        # UnetPlusPlusDecoder.forward(features) takes a list (not *args);
        # UnetDecoder.forward(*features) takes unpacked args.
        # Try unpacked first; fall back to list for UnetPlusPlus.
        try:
            decoder_output = self.base.decoder(*features)
        except TypeError:
            decoder_output = self.base.decoder(features)
        main_out = self.base.segmentation_head(decoder_output)
        return main_out

    def forward(self, x):
        main_out = self._encode_decode(x)

        if self.training and self.deep_supervision:
            aux1 = F.interpolate(main_out, scale_factor=0.5,   mode='bilinear', align_corners=False)
            aux2 = F.interpolate(main_out, scale_factor=0.25,  mode='bilinear', align_corners=False)
            aux3 = F.interpolate(main_out, scale_factor=0.125, mode='bilinear', align_corners=False)
            return main_out, aux1, aux2, aux3

        return main_out


# ─────────────────────────────────────────────
# MSPCUnet  —  any encoder + MSPC bottleneck + UNet decoder
# ─────────────────────────────────────────────
class MSPCUnet(_MSPCBase):
    """
    Args match the SMP interface used in models.py:
        encoder_name, encoder_depth, encoder_weights,
        decoder_attention_type, in_channels, classes, activation,
        deep_supervision (optional, default False)
    """
    def __init__(
        self,
        encoder_name='mobilenet_v2',
        encoder_depth=5,
        encoder_weights='imagenet',
        decoder_attention_type=None,
        in_channels=3,
        classes=16,
        activation=None,
        deep_supervision=False,
        mspc_variant='mspc4',
    ):
        super().__init__()
        base = smp.Unet(
            encoder_name=encoder_name,
            encoder_depth=encoder_depth,
            encoder_weights=encoder_weights,
            decoder_attention_type=decoder_attention_type,
            in_channels=in_channels,
            classes=classes,
            activation=activation,
        )
        self._build(base, deep_supervision, classes, mspc_variant)


# ─────────────────────────────────────────────
# MSPCUNetPlusPlus  —  any encoder + MSPC bottleneck + UNet++ decoder
# ─────────────────────────────────────────────
class MSPCUNetPlusPlus(_MSPCBase):
    """
    Args match the SMP interface used in models.py:
        encoder_name, encoder_depth, encoder_weights,
        decoder_attention_type, in_channels, classes, activation,
        deep_supervision (optional, default False)
    """
    def __init__(
        self,
        encoder_name='mobilenet_v2',
        encoder_depth=5,
        encoder_weights='imagenet',
        decoder_attention_type=None,
        in_channels=3,
        classes=16,
        activation=None,
        deep_supervision=False,
        mspc_variant='mspc4',
    ):
        super().__init__()
        base = smp.UnetPlusPlus(
            encoder_name=encoder_name,
            encoder_depth=encoder_depth,
            encoder_weights=encoder_weights,
            decoder_attention_type=decoder_attention_type,
            in_channels=in_channels,
            classes=classes,
            activation=activation,
        )
        self._build(base, deep_supervision, classes, mspc_variant)


# Named entry points make every ablation selectable in config['model_to_load'].
# Example: densenet121*MSPC3UnetPlusPlus.
class MSPC1UnetPlusPlus(MSPCUNetPlusPlus):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, mspc_variant='mspc1', **kwargs)


class MSPC2UnetPlusPlus(MSPCUNetPlusPlus):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, mspc_variant='mspc2', **kwargs)


class MSPC3UnetPlusPlus(MSPCUNetPlusPlus):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, mspc_variant='mspc3', **kwargs)


class MSPC4UnetPlusPlus(MSPCUNetPlusPlus):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, mspc_variant='mspc4', **kwargs)


class MSPC5UnetPlusPlus(MSPCUNetPlusPlus):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, mspc_variant='mspc5', **kwargs)


# ─────────────────────────────────────────────
# Deep-Supervision Loss (used when deep_supervision=True)
# ─────────────────────────────────────────────
class DeepSupervisionLoss(nn.Module):
    def __init__(self, base_loss, weights=(1.0, 0.4, 0.2, 0.1)):
        super().__init__()
        self.base_loss = base_loss
        self.weights = weights

    def forward(self, outputs, target):
        if isinstance(outputs, (list, tuple)):
            total = 0
            for w, out in zip(self.weights, outputs):
                t = target
                if out.shape[-2:] != target.shape[-2:]:
                    t = F.interpolate(
                        target.float().unsqueeze(1),
                        size=out.shape[-2:],
                        mode='nearest'
                    ).squeeze(1).long()
                total += w * self.base_loss(out, t)
            return total
        return self.base_loss(outputs, target)


# ─────────────────────────────────────────────
# 3-Channel Multi-Window Preprocessing  (HU → 3-ch ImageNet-norm)
# ─────────────────────────────────────────────
def hu_window(slice_hu, center, width):
    low  = center - width / 2
    high = center + width / 2
    return np.clip((slice_hu.astype(np.float32) - low) / (high - low), 0, 1)


def multi_window_preprocess(slice_hu):
    """
    Input:  2-D numpy array of HU values (H, W)
    Output: (3, H, W) float32, ImageNet-normalised
    """
    ch1 = hu_window(slice_hu, center=-60,  width=400)   # soft tissue
    ch2 = hu_window(slice_hu, center=40,   width=400)   # organ parenchyma
    ch3 = hu_window(slice_hu, center=200,  width=700)   # vessel / bone
    img = np.stack([ch1, ch2, ch3], axis=0).astype(np.float32)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
    std  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
    return (img - mean) / std


# ─────────────────────────────────────────────
# Quick sanity check
# ─────────────────────────────────────────────
if __name__ == '__main__':
    for cls_name, cls in [('MSPCUnet', MSPCUnet), ('MSPCUNetPlusPlus', MSPCUNetPlusPlus)]:
        print(f'\n=== {cls_name} ===')
        model = cls(encoder_name='mobilenet_v2', classes=16, deep_supervision=True)
        model.train()
        x = torch.randn(2, 3, 256, 256)
        outs = model(x)
        print('Train outputs:')
        for i, o in enumerate(outs):
            print(f'  {i}: {o.shape}')
        model.eval()
        with torch.no_grad():
            out = model(x)
        print(f'Eval output: {out.shape}')
        total = sum(p.numel() for p in model.parameters()) / 1e6
        print(f'Params: {total:.2f}M')
