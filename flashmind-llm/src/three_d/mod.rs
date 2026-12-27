//! Text and image to 3D generation through Meshy and Tripo.

mod client;

pub use client::{
    AnimationTarget, MeshyError, MeshyTaskOutput, MeshyV2Task, Motion, MotionMode, MotionRequest,
    RigInput, ThreeDClient, ThreeDImage, ThreeDInput, ThreeDOutput, ThreeDProvider, ThreeDRequest,
};
