"""Inspect a SOMA BVH clip on CPU (no TensorRT): shapes, skeleton, parents."""
import sys
from pathlib import Path

import numpy as np
import warp as wp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
wp.config.quiet = True
wp.set_device("cpu")

from motionbricks.io.bvh import load_bvh  # noqa: E402

clip = load_bvh(ROOT / "assets/motions/soma/locomotion/bs_1d_linear/Neutral_walk_forward_002__A057.bvh")
sk = clip.skeleton
poses = clip.poses.numpy()
print("frames", clip.num_frames, "rate", clip.sample_rate, "joints", sk.num_joints)
print("poses array", poses.shape, poses.dtype)
print("joint names", [sk.joint_name(i) for i in range(sk.num_joints)][:12], "...")
print("parents", [sk.joint_parent(i) for i in range(sk.num_joints)])
print("root frame0", poses[0, 0])
print("child frame0", poses[0, 1])
print("heading joints", sk.joint_index("RightLeg"), sk.joint_index("LeftLeg"))
