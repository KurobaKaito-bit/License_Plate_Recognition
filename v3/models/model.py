import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )

    def forward(self, x):
        return self.block(x)


class CustomCNN(nn.Module):
    def __init__(self):
        super().__init__()

        
        self.backbone = nn.Sequential(
            ConvBlock(3, 16),
            ConvBlock(16, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128)
        )

       
        self.detection_head = nn.Conv2d(
            in_channels=128,
            out_channels=5,
            kernel_size=1
        )

    def forward(self, x):
        features = self.backbone(x)

        predictions = self.detection_head(features)

        predictions = torch.sigmoid(predictions)

        predictions = predictions.permute(0, 2, 3, 1)

        return predictions


if __name__ == "__main__":
    model = CustomCNN()

    test_input = torch.randn(1, 3, 416, 416)

    output = model(test_input)

    print("Input shape:", test_input.shape)
    print("Output shape:", output.shape)
    print("So tham so:", sum(p.numel() for p in model.parameters()))

