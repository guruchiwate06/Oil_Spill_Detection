"""
unet_model.py
-------------
U-Net architecture for binary oil-spill segmentation on SAR imagery.
Input: (B, 1, 256, 256)  ->  Output: (B, 1, 256, 256) raw logits
"""

import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """[Conv2d -> BatchNorm -> ReLU] x2, preserves spatial dims."""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNet(nn.Module):
    """
    4-stage U-Net with skip connections.
    Encoder:    256 -> 128 -> 64 -> 32 -> 16 (features: 32, 64, 128, 256)
    Bottleneck: 16x16 -> 512 channels
    Decoder:    mirrors encoder with skip connections
    Head:       1x1 conv -> raw logits (no sigmoid)
    """
    def __init__(self, in_channels: int = 1, out_channels: int = 1, features=(32, 64, 128, 256)):
        super().__init__()

        # Encoder
        self.enc1 = DoubleConv(in_channels, features[0])
        self.pool1 = nn.MaxPool2d(2, 2)
        self.enc2 = DoubleConv(features[0], features[1])
        self.pool2 = nn.MaxPool2d(2, 2)
        self.enc3 = DoubleConv(features[1], features[2])
        self.pool3 = nn.MaxPool2d(2, 2)
        self.enc4 = DoubleConv(features[2], features[3])
        self.pool4 = nn.MaxPool2d(2, 2)

        # Bottleneck
        self.bottleneck = DoubleConv(features[3], features[3] * 2)

        # Decoder
        self.upconv4 = nn.ConvTranspose2d(features[3] * 2, features[3], 2, 2)
        self.dec4    = DoubleConv(features[3] * 2, features[3])
        self.upconv3 = nn.ConvTranspose2d(features[3], features[2], 2, 2)
        self.dec3    = DoubleConv(features[2] * 2, features[2])
        self.upconv2 = nn.ConvTranspose2d(features[2], features[1], 2, 2)
        self.dec2    = DoubleConv(features[1] * 2, features[1])
        self.upconv1 = nn.ConvTranspose2d(features[1], features[0], 2, 2)
        self.dec1    = DoubleConv(features[0] * 2, features[0])

        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x);  p1 = self.pool1(e1)
        e2 = self.enc2(p1); p2 = self.pool2(e2)
        e3 = self.enc3(p2); p3 = self.pool3(e3)
        e4 = self.enc4(p3); p4 = self.pool4(e4)

        b = self.bottleneck(p4)

        d4 = self.dec4(torch.cat([self.upconv4(b),  e4], dim=1))
        d3 = self.dec3(torch.cat([self.upconv3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.upconv2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.upconv1(d2), e1], dim=1))

        return self.final_conv(d1)
