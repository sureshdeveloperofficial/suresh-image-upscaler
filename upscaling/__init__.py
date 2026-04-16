from .esrgan import ESRGANUpscaler, create_esrgan
from .interpolation import InterpolationUpscaler
from .srcnn import SRCNNUpscaler, FaceEnhancerUpscaler

__all__ = [
    "ESRGANUpscaler",
    "InterpolationUpscaler",
    "SRCNNUpscaler",
    "FaceEnhancerUpscaler",
    "create_esrgan",
]
