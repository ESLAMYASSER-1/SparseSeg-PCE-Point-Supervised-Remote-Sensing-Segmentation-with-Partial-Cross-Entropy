import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision.models import ResNet18_Weights, ResNet34_Weights
from typing import Optional


class DecoderBlock(nn.Module):
    """
    Standard U-Net decoder block:
    Bilinear upsampling followed by concatenation with skip-connection,
    followed by two 3x3 Conv-BatchNorm-ReLU layers.
    """

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels + skip_channels, out_channels, kernel_size=3, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, kernel_size=3, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor, skip: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Upsample by factor of 2
        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=True)
        if skip is not None:
            # Match spatial dimensions if any minor rounding discrepancy
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=True)
            x = torch.cat([x, skip], dim=1)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        return x


class ResNetUNet(nn.Module):
    """
    U-Net segmentation network with ImageNet pre-trained ResNet encoder.
    Fulfills the assignment requirement for transfer learning baseline.
    """

    def __init__(
        self,
        num_classes: int = 5,
        backbone: str = "resnet18",
        pretrained: bool = True,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.backbone_name = backbone.lower()

        # Load backbone
        if self.backbone_name == "resnet18":
            weights = ResNet18_Weights.DEFAULT if pretrained else None
            resnet = models.resnet18(weights=weights)
            encoder_channels = [64, 64, 128, 256, 512]
        elif self.backbone_name == "resnet34":
            weights = ResNet34_Weights.DEFAULT if pretrained else None
            resnet = models.resnet34(weights=weights)
            encoder_channels = [64, 64, 128, 256, 512]
        else:
            raise ValueError(f"Unsupported backbone '{backbone}'. Choose 'resnet18' or 'resnet34'.")

        # Encoder stages
        self.initial = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
        )  # 1/2 resolution, 64 channels
        self.maxpool = resnet.maxpool  # 1/4 resolution
        self.layer1 = resnet.layer1    # 1/4 resolution, 64 channels
        self.layer2 = resnet.layer2    # 1/8 resolution, 128 channels
        self.layer3 = resnet.layer3    # 1/16 resolution, 256 channels
        self.layer4 = resnet.layer4    # 1/32 resolution, 512 channels

        # Decoder stages (upsampling back to original resolution)
        # Stage 4: 512 -> 256
        self.dec4 = DecoderBlock(
            in_channels=encoder_channels[4],
            skip_channels=encoder_channels[3],
            out_channels=256,
        )
        # Stage 3: 256 -> 128
        self.dec3 = DecoderBlock(
            in_channels=256,
            skip_channels=encoder_channels[2],
            out_channels=128,
        )
        # Stage 2: 128 -> 64
        self.dec2 = DecoderBlock(
            in_channels=128,
            skip_channels=encoder_channels[1],
            out_channels=64,
        )
        # Stage 1: 64 -> 32
        self.dec1 = DecoderBlock(
            in_channels=64,
            skip_channels=encoder_channels[0],
            out_channels=32,
        )
        # Final upsample to full resolution
        self.final_upsample = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )

        # Output segmentation head
        self.classifier = nn.Conv2d(32, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[2:]

        # Encoder forward pass
        s0 = self.initial(x)       # [B, 64, H/2, W/2]
        x1 = self.maxpool(s0)      # [B, 64, H/4, W/4]
        s1 = self.layer1(x1)       # [B, 64, H/4, W/4]
        s2 = self.layer2(s1)       # [B, 128, H/8, W/8]
        s3 = self.layer3(s2)       # [B, 256, H/16, W/16]
        s4 = self.layer4(s3)       # [B, 512, H/32, W/32]

        # Decoder forward pass with skip connections
        d4 = self.dec4(s4, s3)     # [B, 256, H/16, W/16]
        d3 = self.dec3(d4, s2)     # [B, 128, H/8, W/8]
        d2 = self.dec2(d3, s1)     # [B, 64, H/4, W/4]
        d1 = self.dec1(d2, s0)     # [B, 32, H/2, W/2]

        out = self.final_upsample(d1)  # [B, 32, H, W]
        if out.shape[2:] != input_size:
            out = F.interpolate(out, size=input_size, mode="bilinear", align_corners=True)

        logits = self.classifier(out)  # [B, num_classes, H, W]
        return logits


def build_model(
    num_classes: int = 5,
    backbone: str = "resnet18",
    pretrained: bool = True,
) -> nn.Module:
    """Helper factory function to construct a remote sensing segmentation network."""
    return ResNetUNet(num_classes=num_classes, backbone=backbone, pretrained=pretrained)
