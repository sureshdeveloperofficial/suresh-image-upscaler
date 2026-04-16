import torch
import torch.nn as nn
import numpy as np


class DenseResidualBlock(nn.Module):
    def __init__(self, channels: int, growth_channels: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, growth_channels, 3, 1, 1)
        self.conv2 = nn.Conv2d(channels + growth_channels, growth_channels, 3, 1, 1)
        self.conv3 = nn.Conv2d(channels + 2 * growth_channels, channels, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat([x, x1], 1)))
        x3 = self.conv3(torch.cat([x, x1, x2], 1))
        return x * 0.1 + x3


class ResidualInResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.blocks = nn.Sequential(
            DenseResidualBlock(channels),
            DenseResidualBlock(channels),
            DenseResidualBlock(channels),
        )
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.blocks(x) * 0.2


class UpsampleBlock(nn.Module):
    def __init__(self, channels: int, scale_factor: int = 2):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels * scale_factor * scale_factor, 3, 1, 1)
        self.pixel_shuffle = nn.PixelShuffle(scale_factor)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lrelu(self.pixel_shuffle(self.conv(x)))


class ESRGANGenerator(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        base_channels: int = 32,
        num_blocks: int = 4,
    ):
        super().__init__()
        self.conv_first = nn.Conv2d(in_channels, base_channels, 3, 1, 1)

        self.body = nn.Sequential(
            *[ResidualInResidualBlock(base_channels) for _ in range(num_blocks)]
        )

        self.conv_body = nn.Conv2d(base_channels, base_channels, 3, 1, 1)

        self.upsampler = nn.Sequential(
            UpsampleBlock(base_channels, 2),
            UpsampleBlock(base_channels, 2),
        )

        self.conv_last = nn.Conv2d(base_channels, out_channels, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.conv_first(x)
        body = self.conv_body(self.body(feat))
        feat = feat + body
        out = self.conv_last(self.upsampler(feat))
        return torch.sigmoid(out)


class ESRGANUpscaler:
    def __init__(self, scale_factor: int = 2):
        self.scale_factor = scale_factor
        self._model = None

    @property
    def name(self) -> str:
        return "ESRGAN"

    def _load_model(self) -> None:
        if self._model is None:
            self._model = ESRGANGenerator(
                in_channels=3,
                out_channels=3,
                base_channels=32,
                num_blocks=4,
            )
            self._model.eval()
            for param in self._model.parameters():
                param.requires_grad = False

    def upscale(self, image: np.ndarray) -> np.ndarray:
        self._load_model()

        orig_h, orig_w = image.shape[:2]
        new_h = orig_h * self.scale_factor
        new_w = orig_w * self.scale_factor

        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)

        if len(image.shape) == 2:
            image = np.stack([image, image, image], axis=-1)
        elif image.shape[2] == 4:
            image = image[:, :, :3]

        image = image.astype(np.float32) / 255.0

        h_padded = ((orig_h + 7) // 8) * 8
        w_padded = ((orig_w + 7) // 8) * 8
        if h_padded != orig_h or w_padded != orig_w:
            image_padded = np.zeros((h_padded, w_padded, 3), dtype=np.float32)
            image_padded[:orig_h, :orig_w] = image
        else:
            image_padded = image

        image_tensor = np.transpose(image_padded, (2, 0, 1))
        tensor = torch.from_numpy(image_tensor).unsqueeze(0).float()

        with torch.no_grad():
            output = self._model(tensor)

        output = output.squeeze(0)
        result = output.numpy()
        result = np.transpose(result, (1, 2, 0))

        result = result[:new_h, :new_w]
        result = (result * 255).astype(np.uint8)

        return result


def create_esrgan(scale_factor: int = 2) -> ESRGANUpscaler:
    return ESRGANUpscaler(scale_factor=scale_factor)
