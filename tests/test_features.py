"""Tests for wrist-relative scale-normalized hand kinematics & temporal velocity."""

import numpy as np

from taktvision.perception.features import (
    FEATURE_DIM,
    POSE_DIM,
    HandKinematicsEncoder,
    encode_hand_pose,
    resample_sequence,
)


def _sample_hand(offset=(0.2, 0.3, 0.0), scale=1.0):
    lms = []
    for i in range(21):
        x = offset[0] + (i * 0.01) * scale
        y = offset[1] - ((i % 5) * 0.02 + (0.05 if i == 9 else 0.0)) * scale
        z = offset[2] - (i * 0.002) * scale
        lms.append([x, y, z])
    return {"hand_index": 0, "landmarks": lms}


def test_pose_is_translation_and_scale_invariant():
    pose_a, present_a = encode_hand_pose([_sample_hand(offset=(0.1, 0.2, 0.0), scale=1.0)])
    pose_b, present_b = encode_hand_pose([_sample_hand(offset=(0.65, 0.72, -0.3), scale=2.4)])

    assert present_a == [True, False]
    assert present_b == [True, False]
    assert pose_a.shape == (POSE_DIM,)
    np.testing.assert_allclose(pose_a, pose_b, atol=1e-5)


def test_kinematics_encoder_computes_velocity_and_resets():
    enc = HandKinematicsEncoder()
    h1 = _sample_hand(offset=(0.2, 0.3, 0.0), scale=1.0)
    h2 = _sample_hand(offset=(0.2, 0.3, 0.0), scale=1.0)
    h2["landmarks"][8][0] += 0.05  # move index fingertip

    f1 = enc.encode([h1])
    assert f1.shape == (FEATURE_DIM,)
    assert np.allclose(f1[POSE_DIM:], 0.0)

    f2 = enc.encode([h2])
    assert np.linalg.norm(f2[POSE_DIM:]) > 0.0

    enc.reset()
    f3 = enc.encode([h2])
    assert np.allclose(f3[POSE_DIM:], 0.0)


def test_resample_sequence_changes_length_cleanly():
    seq = np.arange(64 * 4, dtype=np.float32).reshape(64, 4)
    out = resample_sequence(seq, 48)
    assert out.shape == (48, 4)
    np.testing.assert_array_equal(out[0], seq[0])
    np.testing.assert_array_equal(out[-1], seq[-1])
