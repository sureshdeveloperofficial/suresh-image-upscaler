import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2

from .base import BaseUpscaler


class FaceEnhanceBlock(nn.Module):
    def __init__(self, channels: int, hidden_channels: int = 64):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, hidden_channels, 3, 1, 1)
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels, 3, 1, 1)
        self.conv3 = nn.Conv2d(hidden_channels, channels, 1, 1, 0)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.conv3(x)
        return x + residual * 0.2


class FaceDetailBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()

        self.spa = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 1, 1, 0),
        )

        self.pix = nn.Sequential(
            nn.Conv2d(channels, channels * 4, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.PixelShuffle(2),
            nn.Conv2d(channels, channels, 3, 1, 1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.spa(x) + self.pix(x)


class FaceUpscaleNet(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 3,
        base_channels: int = 32,
        num_blocks: int = 4,
    ):
        super().__init__()

        self.entry = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, 3, 1, 1),
            nn.ReLU(inplace=True),
        )

        self.blocks = nn.Sequential(
            *[FaceEnhanceBlock(base_channels) for _ in range(num_blocks)]
        )

        self.detail = FaceDetailBlock(base_channels)

        self.exit = nn.Sequential(
            nn.Conv2d(base_channels, base_channels // 2, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels // 2, out_channels, 3, 1, 1),
        )

        self.lrelu = nn.LeakyReLU(0.2, inplace=True)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_out", nonlinearity="leaky_relu"
                )
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.entry(x)
        feat = self.blocks(feat)
        feat = self.detail(feat)
        out = self.exit(feat)
        return torch.sigmoid(out)


class FaceSkinProcessor(nn.Module):
    def __init__(self, in_channels: int = 3):
        super().__init__()

        self.skin_detect = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1, 1, 0),
            nn.Sigmoid(),
        )

        self.enhance = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, in_channels, 3, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skin_mask = self.skin_detect(x)
        enhanced = self.enhance(x)
        return x * (1 - skin_mask) + enhanced * skin_mask


class FaceEnhancerUpscaler(BaseUpscaler):
    def __init__(
        self, scale_factor: int = 2, base_channels: int = 32, num_blocks: int = 4
    ):
        super().__init__(scale_factor)
        self.base_channels = base_channels
        self.num_blocks = num_blocks

        if scale_factor not in [2, 4]:
            raise ValueError(f"Scale factor {scale_factor} not supported")

    @property
    def name(self) -> str:
        return "FaceEnhancer"

    def _load_model(self) -> None:
        self._model = FaceUpscaleNet(
            in_channels=3,
            out_channels=3,
            base_channels=self.base_channels,
            num_blocks=self.num_blocks,
        )
        self._model.eval()

        for param in self._model.parameters():
            param.requires_grad = False

    def _process(self, image: np.ndarray) -> np.ndarray:
        orig_h, orig_w = image.shape[:2]
        new_h = orig_h * self.scale_factor
        new_w = orig_w * self.scale_factor

        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)

        bicubic = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

        image_prep = self.preprocess(bicubic)

        h_padded = ((new_h + 7) // 8) * 8
        w_padded = ((new_w + 7) // 8) * 8

        if h_padded != image_prep.shape[0] or w_padded != image_prep.shape[1]:
            image_padded = np.zeros((h_padded, w_padded, 3), dtype=np.float32)
            image_padded[:new_h, :new_w] = image_prep
        else:
            image_padded = image_prep

        tensor = self._to_tensor(image_padded).unsqueeze(0)

        with torch.no_grad():
            with torch.amp.autocast("cpu"):
                output = self._model(tensor)

        output = output.squeeze(0)
        result = self._to_numpy(output)
        result = result[:new_h, :new_w]

        return self.postprocess(result)


def create_face_enhancer(scale_factor: int = 2) -> FaceEnhancerUpscaler:
    return FaceEnhancerUpscaler(scale_factor=scale_factor)
