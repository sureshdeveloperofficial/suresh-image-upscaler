import cv2
import numpy as np
from typing import Tuple, Dict, Literal
from enum import Enum
from dataclasses import dataclass


class ImageType(Enum):
    PHOTO = "photo"
    TEXT = "text"
    LOGO = "logo"
    GRAPHICS = "graphics"
    FACE = "face"
    UNKNOWN = "unknown"


@dataclass
class ClassificationResult:
    image_type: ImageType
    confidence: float
    scores: Dict[ImageType, float]
    features: Dict[str, float]


class ImageClassifier:
    SKIN_LOWER = np.array([0, 133, 77], dtype=np.uint8)
    SKIN_UPPER = np.array([255, 173, 127], dtype=np.uint8)

    EDGE_THRESHOLD_LOW = 50
    EDGE_THRESHOLD_HIGH = 150

    COLOR_VARIANCE_THRESHOLD = 1500
    UNIQUE_COLORS_THRESHOLD = 50

    def __init__(self, sample_size: int = 256):
        self.sample_size = sample_size

    def classify(self, image: np.ndarray) -> ClassificationResult:
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[2] == 4:
            image = image[:, :, :3]

        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)

        resized = cv2.resize(image, (self.sample_size, self.sample_size))
        gray = cv2.cvtColor(resized, cv2.COLOR_RGB2GRAY)

        scores = self._compute_scores(resized, gray)
        image_type = max(scores, key=scores.get)
        confidence = scores[image_type]

        features = self._extract_features(resized, gray)

        return ClassificationResult(
            image_type=image_type,
            confidence=confidence,
            scores=scores,
            features=features,
        )

    def _compute_scores(
        self, image: np.ndarray, gray: np.ndarray
    ) -> Dict[ImageType, float]:
        scores = {t: 0.0 for t in ImageType}

        features = self._extract_features(image, gray)

        edge_density = features["edge_density"]
        unique_colors = features["unique_colors"]
        color_variance = features["color_variance"]
        gradient_smoothness = features["gradient_smoothness"]
        skin_ratio = features["skin_ratio"]
        saturation = features["saturation"]
        red_blue_ratio = features["red_blue_ratio"]

        if edge_density > 0.15:
            if unique_colors < 100:
                scores[ImageType.LOGO] = 0.6
                scores[ImageType.TEXT] = 0.6
            else:
                scores[ImageType.TEXT] = 0.7

        if unique_colors > 200 and color_variance > 2000:
            scores[ImageType.PHOTO] = 0.8

        if saturation > 0.5 and unique_colors < 150:
            scores[ImageType.GRAPHICS] = 0.7

        if skin_ratio > 0.05:
            scores[ImageType.FACE] = 0.9

        if gradient_smoothness > 0.8 and color_variance > 2500:
            scores[ImageType.PHOTO] = 0.8

        scores[ImageType.PHOTO] += gradient_smoothness * 0.3
        scores[ImageType.PHOTO] += min(color_variance / 5000, 1.0) * 0.2

        scores[ImageType.GRAPHICS] += saturation * 0.5

        if edge_density < 0.05 and gradient_smoothness > 0.7:
            scores[ImageType.PHOTO] += 0.3

        for t in scores:
            scores[t] = max(0.0, min(1.0, scores[t]))

        return scores

    def _extract_features(
        self, image: np.ndarray, gray: np.ndarray
    ) -> Dict[str, float]:
        edges = cv2.Canny(gray, self.EDGE_THRESHOLD_LOW, self.EDGE_THRESHOLD_HIGH)
        edge_density = np.sum(edges > 0) / edges.size

        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        saturation = np.mean(hsv[:, :, 1]) / 255.0

        unique_colors = len(np.unique(image.reshape(-1, 3), axis=0))

        color_variance = np.var(image)

        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient = np.sqrt(sobelx**2 + sobely**2)
        gradient_smoothness = 1.0 - min(np.mean(gradient) / 255.0, 1.0)

        skin_mask = cv2.inRange(image, self.SKIN_LOWER, self.SKIN_UPPER)
        skin_ratio = np.sum(skin_mask > 0) / skin_mask.size

        if len(image.shape) == 3 and image.shape[2] >= 3:
            red_mean = np.mean(image[:, :, 0])
            blue_mean = np.mean(image[:, :, 2])
            red_blue_ratio = red_mean / (blue_mean + 1)
        else:
            red_blue_ratio = 1.0

        return {
            "edge_density": edge_density,
            "unique_colors": unique_colors,
            "color_variance": color_variance,
            "gradient_smoothness": gradient_smoothness,
            "skin_ratio": skin_ratio,
            "saturation": saturation,
            "red_blue_ratio": red_blue_ratio,
        }

    def detect_face_regions(self, image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[2] == 4:
            image = image[:, :, :3]

        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)

        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )

        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

        faces = face_cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30)
        )

        return faces

    def detect_text_regions(self, image: np.ndarray) -> np.ndarray:
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[2] == 4:
            image = image[:, :, :3]

        if image.dtype != np.uint8:
            image = (image * 255).astype(np.uint8)

        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 1))
        vertical_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 25))

        horiz_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, horizontal_kernel)
        vert_lines = cv2.morphologyEx(binary, cv2.MORPH_OPEN, vertical_kernel)

        text_regions = horiz_lines + vert_lines

        contours, _ = cv2.findContours(
            text_regions, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        return contours


def create_classifier(sample_size: int = 256) -> ImageClassifier:
    return ImageClassifier(sample_size=sample_size)
