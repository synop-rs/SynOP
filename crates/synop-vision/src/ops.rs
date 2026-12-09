//! Vision Spatial, Detection & Window Ops (`synop-vision::ops`).

pub use synop_compute::domains::vision::{
    box_iou_matrix, box_iou_matrix_tensor, cyclic_shift_2d, cyclic_shift_2d_tensor,
    flip_nchw_tensor, giou_loss_boxes, grid_sample_2d, nms_2d, normalize_nchw_tensor, roi_align_2d,
    window_partition_2d, window_partition_2d_tensor, window_reverse_2d, window_reverse_2d_tensor,
    GridPaddingMode,
};
pub use synop_compute::vision_ext_ops::*;
