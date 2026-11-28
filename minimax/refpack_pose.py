"""Turn a motion clip into a stick-figure pose video with the DWPose node of comfyui_controlnet_aux.

The pose keeps the movement and drops the filmed person and the room. MiniMax H3 follows such a clip better than real
footage, and its pose ControlNet reads the same video.
"""

from typing import Any

POSE_NODE = "DWPreprocessor"
BBOX_DETECTOR = "yolox_l.onnx"
POSE_ESTIMATOR = "dw-ll_ucoco_384_bs5.torchscript.pt"
# A frame with nothing brighter than this holds no figure.
BLANK_LEVEL = 0.05


def pose_frames(frames: Any, resolution: int, name: str) -> Any:
    """``[N, H, W, 3]`` video frames as body and hand skeletons on black, one for each frame given."""
    import nodes

    node = nodes.NODE_CLASS_MAPPINGS.get(POSE_NODE)
    if node is None:
        raise RuntimeError(
            "Converting a video to a pose needs the comfyui_controlnet_aux custom nodes (DWPose). Install them and "
            "restart ComfyUI, or switch the conversion off.")
    result = node().estimate_pose(
        image=frames, detect_body="enable", detect_hand="enable", detect_face="disable", resolution=resolution,
        bbox_detector=BBOX_DETECTOR, pose_estimator=POSE_ESTIMATOR, scale_stick_for_xinsr_cn="disable",
    )
    poses = result["result"][0]
    found = int((poses.flatten(1).amax(dim=1) > BLANK_LEVEL).sum())
    if not found:
        raise ValueError(f"No person was found in {name}, so there is no pose to save. Switch the conversion off.")
    if found < poses.shape[0]:
        print(f"[VRGDG RefPack] No person in {poses.shape[0] - found} of {poses.shape[0]} frames of {name}.")
    return poses
