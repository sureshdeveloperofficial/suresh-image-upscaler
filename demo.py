import os
import sys
import argparse
import time
from pathlib import Path

from typing import Tuple

import cv2
import numpy as np

from main import ImageSuperResolution, create_isr
from image_classifier import ImageType


def create_test_image(
    image_type: ImageType, size: Tuple[int, int] = (128, 128)
) -> np.ndarray:
    height, width = size

    if image_type == ImageType.PHOTO:
        gradient = np.linspace(0, 255, width, dtype=np.uint8)
        image = np.tile(gradient, (height, 1))
        image = cv2.GaussianBlur(image, (5, 5), 1)
        noise = np.random.randint(-20, 20, (height, width), dtype=np.int16)
        image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

    elif image_type == ImageType.TEXT:
        image = np.ones((height, width, 3), dtype=np.uint8) * 255
        font = cv2.FONT_HERSHEY_SIMPLEX
        text = "ABC"
        text_size = cv2.getTextSize(text, font, 1, 2)[0]
        x = (width - text_size[0]) // 2
        y = (height + text_size[1]) // 2
        cv2.putText(image, text, (x, y), font, 1, (0, 0, 0), 2, cv2.LINE_AA)

    elif image_type == ImageType.LOGO:
        image = np.ones((height, width, 3), dtype=np.uint8) * 255
        cv2.rectangle(image, (20, 20), (width - 20, height - 20), (0, 0, 255), -1)
        cv2.circle(image, (width // 2, height // 2), 20, (255, 255, 0), -1)

    elif image_type == ImageType.GRAPHICS:
        colors = [
            (255, 0, 0),  # Blue
            (0, 255, 0),  # Green
            (0, 0, 255),  # Red
            (255, 255, 0),  # Cyan
        ]
        image = np.zeros((height, width, 3), dtype=np.uint8)
        block_w = width // len(colors)
        for i, color in enumerate(colors):
            image[:, i * block_w : (i + 1) * block_w] = color

    elif image_type == ImageType.FACE:
        image = np.ones((height, width, 3), dtype=np.uint8) * 200
        skin = np.array([210, 180, 160], dtype=np.uint8)
        cv2.ellipse(
            image, (width // 2, height // 2), (30, 40), 0, 0, 360, skin.tolist(), -1
        )
        cv2.circle(image, (width // 2 - 10, height // 2 - 15), 3, (50, 50, 50), -1)
        cv2.circle(image, (width // 2 + 10, height // 2 - 15), 3, (50, 50, 50), -1)

    else:
        image = np.random.randint(0, 255, (height, width, 3), dtype=np.uint8)

    return image


def demo_classification(isr: ImageSuperResolution):
    print("\n=== Image Classification Demo ===\n")

    for img_type in ImageType:
        if img_type == ImageType.UNKNOWN:
            continue

        test_image = create_test_image(img_type, (256, 256))

        result = isr.classify(test_image)

        print(
            f"{img_type.value:10} -> {result.image_type.value} (conf: {result.confidence:.2f})"
        )
        print(
            f"  Features: edge={result.features['edge_density']:.3f}, "
            + f"colors={result.features['unique_colors']}, "
            + f"skin={result.features['skin_ratio']:.3f}"
        )


def demo_upscaling(isr: ImageSuperResolution, scale_factor: int = 2):
    print(f"\n=== Upscaling Demo (scale={scale_factor}) ===\n")

    test_types = [ImageType.PHOTO, ImageType.TEXT, ImageType.GRAPHICS, ImageType.FACE]

    for img_type in test_types:
        test_image = create_test_image(img_type, (128, 128))

        start = time.time()
        result = isr.upscale_with_type(test_image, img_type)
        elapsed = time.time() - start

        expected_size = (128 * scale_factor, 128 * scale_factor)

        print(
            f"{img_type.value:10}: {test_image.shape} -> {result.shape} "
            + f"(expected: {expected_size}) in {elapsed:.3f}s"
        )


def demo_routing(isr: ImageSuperResolution):
    print("\n=== Routing Configuration ===\n")

    for img_type, upscaler in isr.routing.items():
        print(f"  {img_type.value:10} -> {upscaler}")


def run_cli(args):
    isr = create_isr(scale_factor=args.scale)

    if args.demo:
        demo_classification(isr)
        demo_routing(isr)
        demo_upscaling(isr, args.scale)
        return

    if args.input:
        if args.output:
            result = isr.upscale(args.input, args.output)
            print(f"Upscaled: {args.input} -> {args.output}")
        else:
            result = isr.upscale(args.input)
            cv2.imwrite("output.jpg", cv2.cvtColor(result, cv2.COLOR_RGB2BGR))
            print(f"Upscaled saved to output.jpg")
    else:
        print("Usage: python demo.py --input <image> [--output <output>]")
        print("       python demo.py --demo")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Image Super Resolution Demo")
    parser.add_argument("--input", "-i", help="Input image path")
    parser.add_argument("--output", "-o", help="Output image path")
    parser.add_argument(
        "--scale", "-s", type=int, default=2, help="Scale factor (default: 2)"
    )
    parser.add_argument("--demo", "-d", action="store_true", help="Run demo")

    args = parser.parse_args()
    run_cli(args)
