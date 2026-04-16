import torch
import torch.nn as nn
import numpy as np


class SRCNN(nn.Module):
    def __init__(self, num_features: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(3, num_features, 5, padding=2)
        self.conv2 = nn.Conv2d(num_features, num_features, 3, padding=1)
        self.conv3 = nn.Conv2d(num_features, num_features, 3, padding=1)
        self.conv4 = nn.Conv2d(num_features, 3, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.relu(self.conv3(x))
        x = self.conv4(x)
        return torch.sigmoid(x)


class SRCNNUpscaler:
    def __init__(self, scale_factor: int = 2):
        self.scale_factor = scale_factor
        self._model = None

    @property
    def name(self) -> str:
        return "SRCNN"

    def _load_model(self) -> None:
        if self._model is None:
            self._model = SRCNN(num_features=32)
            self._model.eval()
            for param in self._model.parameters():
                param.requires_grad = False

    def upscale(self, image: np.ndarray) -> np.ndarray:
        self._load_model()

        import cv2

        orig_h, orig_w = image.shape[:2]
        new_h = orig_h * self.scale_factor
        new_w = orig_w * self.scale_factor

        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)

        if len(image.shape) == 2:
            image = np.stack([image, image, image], axis=-1)
        elif image.shape[2] == 4:
            image = image[:, :, :3]

        bicubic = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

        image_tensor = bicubic.astype(np.float32) / 255.0
        image_tensor = np.transpose(image_tensor, (2, 0, 1))
        tensor = torch.from_numpy(image_tensor).unsqueeze(0).float()

        with torch.no_grad():
            output = self._model(tensor)

        output = output.squeeze(0)
        result = output.numpy()
        result = np.transpose(result, (1, 2, 0))
        result = (result * 255).astype(np.uint8)

        return result


class FaceUpscaleNet(nn.Module):
    def __init__(self, base_channels: int = 32):
        super().__init__()

        self.entry = nn.Sequential(
            nn.Conv2d(3, base_channels, 3, 1, 1),
            nn.ReLU(inplace=True),
        )

        self.blocks = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(base_channels, base_channels, 3, 1, 1),
            nn.ReLU(inplace=True),
        )

        self.upsampler = nn.Sequential(
            nn.Conv2d(base_channels, base_channels * 4, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.PixelShuffle(2),
            nn.Conv2d(base_channels, base_channels * 4, 3, 1, 1),
            nn.ReLU(inplace=True),
            nn.PixelShuffle(2),
        )

        self.exit = nn.Sequential(
            nn.Conv2d(base_channels, 3, 3, 1, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.entry(x)
        feat = self.blocks(feat) + feat
        out = self.exit(self.upsampler(feat))
        return torch.sigmoid(out)


class FaceEnhancerUpscaler:
    def __init__(self, scale_factor: int = 2):
        self.scale_factor = scale_factor
        self._model = None

    @property
    def name(self) -> str:
        return "FaceEnhancer"

    def _load_model(self) -> None:
        if self._model is None:
            self._model = FaceUpscaleNet(base_channels=32)
            self._model.eval()
            for param in self._model.parameters():
                param.requires_grad = False

    def upscale(self, image: np.ndarray) -> np.ndarray:
        self._load_model()

        import cv2

        orig_h, orig_w = image.shape[:2]
        new_h = orig_h * self.scale_factor
        new_w = orig_w * self.scale_factor

        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)

        if len(image.shape) == 2:
            image = np.stack([image, image, image], axis=-1)
        elif image.shape[2] == 4:
            image = image[:, :, :3]

        bicubic = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)

        image_tensor = bicubic.astype(np.float32) / 255.0
        image_tensor = np.transpose(image_tensor, (2, 0, 1))
        tensor = torch.from_numpy(image_tensor).unsqueeze(0).float()

        with torch.no_grad():
            output = self._model(tensor)

        output = output.squeeze(0)
        result = output.numpy()
        result = np.transpose(result, (1, 2, 0))
        result = (result * 255).astype(np.uint8)

        return result
