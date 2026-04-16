import cv2
import numpy as np
from typing import Optional, Tuple
from dataclasses import dataclass


@dataclass
class PostProcessConfig:
    enable_sharpen: bool = True
    enable_denoise: bool = False
    sharpen_amount: float = 0.5
    denoise_strength: int = 10
    contrast_boost: float = 0.0
    brightness_boost: float = 0.0


class PostProcessor:
    def __init__(self, config: Optional[PostProcessConfig] = None):
        self.config = config or PostProcessConfig()

    def process(self, image: np.ndarray) -> np.ndarray:
        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)

        result = image.copy()

        if self.config.enable_sharpen and self.config.sharpen_amount > 0:
            result = self.sharpen(result, self.config.sharpen_amount)

        if self.config.enable_denoise and self.config.denoise_strength > 0:
            result = self.denoise(result, self.config.denoise_strength)

        if self.config.contrast_boost != 0:
            result = self.adjust_contrast(result, self.config.contrast_boost)

        if self.config.brightness_boost != 0:
            result = self.adjust_brightness(result, self.config.brightness_boost)

        return result

    def sharpen(self, image: np.ndarray, amount: float = 0.5) -> np.ndarray:
        kernel = (
            np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]], dtype=np.float32)
            * amount
            / 9
        )

        kernel[1, 1] = 1 + (9 - 1) * amount / 9

        sharpened = cv2.filter2D(image, -1, kernel)

        return np.clip(sharpened, 0, 255).astype(np.uint8)

    def denoise(self, image: np.ndarray, strength: int = 10) -> np.ndarray:
        if len(image.shape) == 3:
            denoised = cv2.fastNlMeansDenoisingColored(
                image, None, strength, strength, 7, 21
            )
        else:
            denoised = cv2.fastNlMeansDenoising(image, None, strength, 7, 21)
        return denoised

    def adjust_contrast(self, image: np.ndarray, factor: float) -> np.ndarray:
        if len(image.shape) == 3:
            lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
            l_channel = lab[:, :, 0]
            l_channel = np.clip(l_channel * (1 + factor), 0, 255).astype(np.uint8)
            lab[:, :, 0] = l_channel
            result = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
        else:
            result = np.clip(image * (1 + factor), 0, 255).astype(np.uint8)
        return result

    def adjust_brightness(self, image: np.ndarray, amount: int) -> np.ndarray:
        result = np.clip(image + amount, 0, 255).astype(np.uint8)
        return result

    def unsharp_mask(
        self,
        image: np.ndarray,
        radius: float = 2.0,
        amount: float = 0.5,
        threshold: int = 0,
    ) -> np.ndarray:
        blurred = cv2.GaussianBlur(image, (0, 0), radius)

        if threshold > 0:
            diff = np.abs(image.astype(np.int16) - blurred.astype(np.int16))
            mask = (diff > threshold).astype(np.float32)
        else:
            mask = 1.0

        result = (
            image.astype(np.float32)
            + (image.astype(np.float32) - blurred) * amount * mask
        )
        return np.clip(result, 0, 255).astype(np.uint8)

    def bilateral_filter(
        self,
        image: np.ndarray,
        d: int = 9,
        sigma_color: float = 75,
        sigma_space: float = 75,
    ) -> np.ndarray:
        if len(image.shape) == 3:
            result = cv2.bilateralFilter(image, d, sigma_color, sigma_space)
        else:
            result = cv2.bilateralFilter(image, d, sigma_color, sigma_space)
        return result

    def edge_preserve_denoise(self, image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 3:
            result = cv2.bilateralFilter(image, 9, 75, 75)
            result = cv2.bilateralFilter(result, 9, 75, 75)
        else:
            result = cv2.bilateralFilter(image, 9, 75, 75)
            result = cv2.bilateralFilter(result, 9, 75, 75)
        return result


def create_post_processor(
    sharpen: bool = True,
    denoise: bool = False,
    sharpen_amount: float = 0.5,
    denoise_strength: int = 10,
) -> PostProcessor:
    config = PostProcessConfig(
        enable_sharpen=sharpen,
        enable_denoise=denoise,
        sharpen_amount=sharpen_amount,
        denoise_strength=denoise_strength,
    )
    return PostProcessor(config)
