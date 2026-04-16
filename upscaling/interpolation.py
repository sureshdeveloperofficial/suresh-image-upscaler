import cv2
import numpy as np
from typing import Literal
from enum import Enum

from .base import BaseUpscaler


class InterpolationMethod(Enum):
    BICUBIC = "bicubic"
    LANCZOS = "lanczos"
    CUBIC = "cubic"


class EdgeEnhancer:
    @staticmethod
    def enhance_edges(image: np.ndarray, strength: float = 1.5) -> np.ndarray:
        if len(image.shape) == 3 and image.shape[2] == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        else:
            gray = image

        edges = cv2.Canny(gray, 50, 150)
        edges_colored = cv2.cvtColor(edges, cv2.COLOR_GRAY2RGB)

        kernel = (
            np.array(
                [
                    [-1, -1, -1, -1, -1],
                    [-1, 2, 2, 2, -1],
                    [-1, 2, 8, 2, -1],
                    [-1, 2, 2, 2, -1],
                    [-1, -1, -1, -1, -1],
                ]
            )
            / 8.0
        )

        sharpened = cv2.filter2D(image, -1, kernel)

        mask = (edges_colored > 0).astype(np.float32) * strength
        result = image * (1 - mask) + sharpened * mask
        result = np.clip(result, 0, 255).astype(np.uint8)

        return result

    @staticmethod
    def unsharp_mask(
        image: np.ndarray, radius: int = 2, amount: float = 0.5, threshold: int = 0
    ) -> np.ndarray:
        blurred = cv2.GaussianBlur(image, (0, 0), radius)

        if threshold > 0:
            low_contrast_mask = np.absolute(image - blurred) > threshold
        else:
            low_contrast_mask = np.ones_like(image, dtype=bool)

        sharpened = image + (image - blurred) * amount
        sharpened = np.clip(sharpened, 0, 255)

        result = np.where(low_contrast_mask, sharpened, image)
        return result.astype(np.uint8)

    @staticmethod
    def adaptive_sharpen(image: np.ndarray, sigma: float = 1.0) -> np.ndarray:
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

            edges = cv2.Canny(gray, 50, 150)
            edges_float = edges.astype(np.float32) / 255.0

            edges_blur = cv2.GaussianBlur(edges_float, (0, 0), sigma)
            edges_blur = cv2.resize(edges_blur, (image.shape[1], image.shape[0]))

            kernel_sharp = np.array(
                [[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32
            )

            result = np.zeros_like(image)
            for c in range(image.shape[2]):
                sharpened = cv2.filter2D(
                    image[:, :, c].astype(np.float32), -1, kernel_sharp
                )

                edge_factor = edges_blur[:, :, np.newaxis] * 0.3
                result[:, :, c] = (
                    image[:, :, c] * (1 - edge_factor) + sharpened * edge_factor
                )
        else:
            edges = cv2.Canny(gray, 50, 150)
            edges_float = edges.astype(np.float32) / 255.0
            edges_blur = cv2.GaussianBlur(edges_float, (0, 0), sigma)
            edges_blur = cv2.resize(edges_blur, (image.shape[1], image.shape[0]))

            kernel_sharp = np.array(
                [[0, -1, 0], [-1, 5, -1], [0, -1, 0]], dtype=np.float32
            )

            sharpened = cv2.filter2D(image.astype(np.float32), -1, kernel_sharp)
            edge_factor = edges_blur * 0.3
            result = image * (1 - edge_factor) + sharpened * edge_factor

        return np.clip(result, 0, 255).astype(np.uint8)


class InterpolationUpscaler(BaseUpscaler):
    def __init__(
        self,
        scale_factor: int = 2,
        method: Literal["bicubic", "lanczos", "cubic"] = "lanczos",
        enhance_edges: bool = True,
        sharpen: float = 0.3,
    ):
        super().__init__(scale_factor)
        self.method = method
        self.enhance_edges = enhance_edges
        self.sharpen = sharpen

        self._method_map = {
            "bicubic": cv2.INTER_CUBIC,
            "lanczos": cv2.INTER_LANCZOS4,
            "cubic": cv2.INTER_CUBIC,
        }

    @property
    def name(self) -> str:
        return f"Interpolation({self.method})"

    def _load_model(self) -> None:
        pass

    def _process(self, image: np.ndarray) -> np.ndarray:
        orig_h, orig_w = image.shape[:2]
        new_h = orig_h * self.scale_factor
        new_w = orig_w * self.scale_factor

        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)

        interp = self._method_map.get(self.method, cv2.INTER_LANCZOS4)
        upscaled = cv2.resize(image, (new_w, new_h), interpolation=interp)

        if self.enhance_edges:
            enhancer = EdgeEnhancer()
            upscaled = enhancer.enhance_edges(upscaled, strength=1.2)

        if self.sharpen > 0:
            enhancer = EdgeEnhancer()
            upscaled = enhancer.unsharp_mask(upscaled, radius=1, amount=self.sharpen)

        return upscaled


def create_interpolation(
    scale_factor: int = 2, method: str = "lanczos"
) -> InterpolationUpscaler:
    return InterpolationUpscaler(scale_factor=scale_factor, method=method)
