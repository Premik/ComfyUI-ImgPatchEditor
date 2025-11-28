from PIL import Image
from dataclasses import dataclass


@dataclass
class EditorCtx:
    original_img: Image.Image
    edited_img: Image.Image
    detection_alg: str
    region_size: int
    stride: int
    allow_rescale: bool
    min_area_size: int
    sensibility: float
    blur_radius: float
    mask_expansion: int
    edit_max_alpha: float

    def threshold(self, alg: "DiffAlgorithm") -> int:
        return alg.get_threshold(self.sensibility)
