import torch
import numpy as np
from PIL import Image
from typing import Tuple, List, Dict, Any
from .img_patch_editor import PatchDetector, PatchMerger


class ImgPatchNode:
    @classmethod
    def INPUT_TYPES(cls) -> Dict[str, Any]:
        return {
            "required": {
                "image_1": ("IMAGE",),
                "image_2": ("IMAGE",),
                "region_size": ("INT", {"default": 8, "min": 1, "max": 128}),
                "min_area_size": ("INT", {"default": 4, "min": 0, "max": 128}),
                "threshold": ("INT", {"default": 10, "min": 0, "max": 255}),
                "blur_radius": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 100.0, "step": 0.1}),
            },
        }

    RETURN_TYPES = ("IMAGE", "MASK")
    FUNCTION = "process"
    CATEGORY = "ImgPatch"

    def process(
        self, image_1: torch.Tensor, image_2: torch.Tensor, region_size: int, min_area_size: int, threshold: int, blur_radius: float
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        batch_size = image_1.shape[0]
        img2_batch_size = image_2.shape[0]

        out_images: List[torch.Tensor] = []
        out_masks: List[torch.Tensor] = []

        for i in range(batch_size):
            # Handle broadcasting for image_2
            idx2 = i % img2_batch_size

            t1 = image_1[i]
            t2 = image_2[idx2]

            pil_1 = self._tensor_to_pil(t1)
            pil_2 = self._tensor_to_pil(t2)

            detector = PatchDetector(img_1=pil_1, img_2=pil_2, region_size=region_size)
            merger = PatchMerger(detector=detector, min_area_size=min_area_size, threshold=threshold, blur_radius=blur_radius)

            merged_pil = merger.merged_image
            mask_pil = merger.final_mask

            out_images.append(self._pil_to_tensor(merged_pil))
            out_masks.append(self._mask_to_tensor(mask_pil))

        return (torch.cat(out_images, dim=0), torch.cat(out_masks, dim=0))

    def _tensor_to_pil(self, tensor: torch.Tensor) -> Image.Image:
        # tensor is [H, W, C]
        return Image.fromarray(np.clip(255.0 * tensor.cpu().numpy(), 0, 255).astype(np.uint8))

    def _pil_to_tensor(self, image: Image.Image) -> torch.Tensor:
        # image is PIL
        return torch.from_numpy(np.array(image).astype(np.float32) / 255.0).unsqueeze(0)

    def _mask_to_tensor(self, image: Image.Image) -> torch.Tensor:
        # image is PIL (L) -> Tensor [1, H, W]
        return torch.from_numpy(np.array(image).astype(np.float32) / 255.0).unsqueeze(0)
