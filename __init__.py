from .nodes import ImgPatchNode

NODE_CLASS_MAPPINGS = {"ImgPatchNode": ImgPatchNode}

NODE_DISPLAY_NAME_MAPPINGS = {"ImgPatchNode": "Image Patch Editor"}

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
