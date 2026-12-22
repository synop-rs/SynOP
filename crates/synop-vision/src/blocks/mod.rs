//! `timm` & `torchvision` Vision Building Blocks (`synop-vision::blocks`).

#![allow(unused_imports)]

mod conv;
mod transformer;

pub use conv::{ConvNeXtBlock, FeaturePyramidNetwork, LayerScale2d, MbConvBlock, SqueezeExcite2d};
pub use transformer::{PatchEmbed2d, SwinTransformerBlock, VitVisionBlock};
