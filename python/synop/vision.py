"""SynOP Layer 3 (`synop-vision`): Detection Ops, VisionTransforms & timm/torchvision Blocks."""

from synop._core import vision as _vision

roi_align_2d = _vision.roi_align_2d
grid_sample_2d = _vision.grid_sample_2d
box_iou_matrix = _vision.box_iou_matrix
nms_2d = _vision.nms_2d
giou_loss_boxes = _vision.giou_loss_boxes
window_partition_2d = _vision.window_partition_2d
window_reverse_2d = _vision.window_reverse_2d
cyclic_shift_2d = _vision.cyclic_shift_2d
flip_nchw_tensor = _vision.flip_nchw_tensor
normalize_nchw_tensor = _vision.normalize_nchw_tensor
box_iou_matrix_tensor = _vision.box_iou_matrix_tensor
cyclic_shift_2d_tensor = _vision.cyclic_shift_2d_tensor
VisionTransforms = _vision.VisionTransforms
VisionPipeline = _vision.VisionPipeline
LayerScale2d = _vision.LayerScale2d
SqueezeExcite2d = _vision.SqueezeExcite2d
MbConvBlock = _vision.MbConvBlock
ConvNeXtBlock = _vision.ConvNeXtBlock
SwinTransformerBlock = _vision.SwinTransformerBlock
PatchEmbed2d = _vision.PatchEmbed2d
VitVisionBlock = _vision.VitVisionBlock
FeaturePyramidNetwork = _vision.FeaturePyramidNetwork

__all__ = [
    "roi_align_2d",
    "grid_sample_2d",
    "box_iou_matrix",
    "nms_2d",
    "giou_loss_boxes",
    "window_partition_2d",
    "window_reverse_2d",
    "cyclic_shift_2d",
    "flip_nchw_tensor",
    "normalize_nchw_tensor",
    "box_iou_matrix_tensor",
    "cyclic_shift_2d_tensor",
    "VisionTransforms",
    "VisionPipeline",
    "LayerScale2d",
    "SqueezeExcite2d",
    "MbConvBlock",
    "ConvNeXtBlock",
    "SwinTransformerBlock",
    "PatchEmbed2d",
    "VitVisionBlock",
    "FeaturePyramidNetwork",
]
