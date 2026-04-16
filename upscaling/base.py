from abc import ABC, abstractmethod
from typing import Optional
import numpy as np


class BaseUpscaler(ABC):
    def __init__(self, scale_factor: int = 2):
        self.scale_factor = scale_factor
        self._model = None
        self._model_loaded = False

    @abstractmethod
    def _load_model(self) -> None:
        pass

    @abstractmethod
    def _process(self, image: np.ndarray) -> np.ndarray:
        pass

    def upscale(self, image: np.ndarray) -> np.ndarray:
        if not self._model_loaded:
            self._load_model()
            self._model_loaded = True
        return self._process(image)

    @property
    @abstractmethod
    def name(self) -> str:
        pass

    def preprocess(self, image: np.ndarray) -> np.ndarray:
        if image.dtype != np.float32:
            image = image.astype(np.float32) / 255.0
        if len(image.shape) == 2:
            image = np.expand_dims(image, axis=-1)
        elif image.shape[2] == 4:
            image = image[:, :, :3]
        return image

    def postprocess(self, image: np.ndarray) -> np.ndarray:
        if image.max() <= 1.0:
            image = (image * 255).astype(np.uint8)
        else:
            image = np.clip(image, 0, 255).astype(np.uint8)
        return image

    def _to_tensor(self, image: np.ndarray) -> "torch.Tensor":
        import torch

        if len(image.shape) == 3:
            image = np.transpose(image, (2, 0, 1))
        else:
            image = np.expand_dims(image, 0)
        return torch.from_numpy(image).float()

    def _to_numpy(self, tensor: "torch.Tensor") -> np.ndarray:
        import torch

        if torch.is_tensor(tensor):
            tensor = tensor.detach().cpu()
        arr = tensor.numpy()
        if len(arr.shape) == 4:
            arr = np.transpose(arr, (0, 2, 3, 1))
        elif len(arr.shape) == 3:
            arr = np.transpose(arr, (1, 2, 0))
        return arr

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(scale_factor={self.scale_factor})"
