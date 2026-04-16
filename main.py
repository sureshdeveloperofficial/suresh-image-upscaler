import os
import time
from pathlib import Path
from typing import List, Dict, Optional, Union
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading
import cv2
import numpy as np
from tqdm import tqdm

from image_classifier import ImageClassifier, ImageType, ClassificationResult
from upscaling.esrgan import ESRGANUpscaler
from upscaling.interpolation import InterpolationUpscaler
from upscaling.srcnn import SRCNNUpscaler, FaceEnhancerUpscaler
from post_processing import PostProcessor, PostProcessConfig


class ImageSuperResolution:
    DEFAULT_ROUTING = {
        ImageType.PHOTO: "esrgan",
        ImageType.TEXT: "interpolation",
        ImageType.LOGO: "interpolation",
        ImageType.GRAPHICS: "interpolation",
        ImageType.FACE: "esrgan",
        ImageType.UNKNOWN: "interpolation",
    }

    def __init__(
        self,
        scale_factor: int = 2,
        routing: Optional[Dict[ImageType, str]] = None,
        post_processing: Optional[PostProcessor] = None,
    ):
        self.scale_factor = scale_factor
        self.routing = routing or self.DEFAULT_ROUTING
        self.post_processing = post_processing or PostProcessor(PostProcessConfig())

        self._classifier = ImageClassifier()
        self._upscalers: Dict[str, any] = {}
        self._lock = threading.Lock()

    def _init_upscalers(self) -> None:
        self._upscalers = {
            "esrgan": ESRGANUpscaler(scale_factor=self.scale_factor),
            "interpolation": InterpolationUpscaler(
                scale_factor=self.scale_factor,
                method="lanczos",
                enhance_edges=True,
                sharpen=0.3,
            ),
            "srcnn": SRCNNUpscaler(scale_factor=self.scale_factor),
            "face": FaceEnhancerUpscaler(scale_factor=self.scale_factor),
        }

    def _get_upscaler(self, name: str):
        if not self._upscalers:
            self._init_upscalers()
        if name not in self._upscalers:
            name = "interpolation"
        return self._upscalers[name]

    def classify(self, image: np.ndarray) -> ClassificationResult:
        return self._classifier.classify(image)

    def upscale(
        self, image_path: Union[str, np.ndarray], output_path: Optional[str] = None
    ) -> np.ndarray:
        if isinstance(image_path, str):
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Could not load image: {image_path}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image = image_path.copy()

        start_time = time.time()

        result = self._classify_and_upscale(image)

        if self.post_processing:
            result = self.post_processing.process(result)

        if output_path:
            output_bgr = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
            cv2.imwrite(output_path, output_bgr)

        elapsed = time.time() - start_time
        print(f"Upscaling completed in {elapsed:.2f}s")

        return result

    def _classify_and_upscale(self, image: np.ndarray) -> np.ndarray:
        classification = self.classify(image)

        upscaler_name = self.routing.get(classification.image_type, "interpolation")
        print(f"Detected: {classification.image_type.value}, Using: {upscaler_name}")

        upscaler = self._get_upscaler(upscaler_name)

        return upscaler.upscale(image)

    def batch_upscale(
        self,
        image_paths: List[str],
        output_dir: Optional[str] = None,
        max_workers: int = 2,
    ) -> List[str]:
        results = []

        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        def process_image(path: str) -> str:
            filename = Path(path).stem
            ext = Path(path).suffix
            output_path = (
                os.path.join(output_dir, f"{filename}_upscaled{ext}")
                if output_dir
                else None
            )
            self.upscale(path, output_path)
            return output_path or path

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(process_image, p): p for p in image_paths}

            for future in tqdm(
                as_completed(futures), total=len(futures), desc="Processing"
            ):
                result = future.result()
                results.append(result)

        return results

    def upscale_with_type(self, image: np.ndarray, image_type: ImageType) -> np.ndarray:
        upscaler_name = self.routing.get(image_type, "interpolation")
        upscaler = self._get_upscaler(upscaler_name)
        result = upscaler.upscale(image)

        if self.post_processing:
            result = self.post_processing.process(result)

        return result

    def get_available_types(self) -> List[ImageType]:
        return list(ImageType)

    def get_upscaler_names(self) -> List[str]:
        if not self._upscalers:
            self._init_upscalers()
        return list(self._upscalers.keys())

    def __repr__(self) -> str:
        return f"ImageSuperResolution(scale_factor={self.scale_factor})"


def create_isr(
    scale_factor: int = 2, enable_sharpen: bool = True, enable_denoise: bool = False
) -> ImageSuperResolution:
    post_config = PostProcessConfig(
        enable_sharpen=enable_sharpen, enable_denoise=enable_denoise, sharpen_amount=0.5
    )
    post_processor = PostProcessor(post_config)
    return ImageSuperResolution(
        scale_factor=scale_factor, post_processing=post_processor
    )


if __name__ == "__main__":
    isr = create_isr(scale_factor=2)
    print(f"ISR: {isr}")
    print(f"Upscalers: {isr.get_upscaler_names()}")
