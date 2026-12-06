from unittest.mock import patch

import numpy as np
import pytest

from driver import Drive
from participants import road_geometry as road
from participants import vision_resnet_policy as resnet
from participants.road_geometry_train import fit_head, geometry_label, replay_perturbations
from simulation.grand_prix.policy import CarState, Observation, RaceSituation
from simulation.grand_prix.race import TrackGeometry


def test_pursuit_corrects_offset_and_follows_heading_and_curvature():
    straight = [0.0] * road.CURVATURE_SEGMENTS
    left_bend = [0.2] * road.CURVATURE_SEGMENTS
    assert road.pursuit_steering(0, 0, straight, 4) == 0
    assert road.pursuit_steering(0.3, 0, straight, 4) < 0
    assert road.pursuit_steering(0, 0.2, straight, 4) > 0
    left = road.pursuit_steering(0, 0, left_bend, 4)
    assert left == pytest.approx(np.arctan(road.WHEELBASE_M * 0.2))
    assert road.pursuit_steering(0, 0, [-bend for bend in left_bend], 4) == -left
    assert abs(road.pursuit_steering(0.3, 0, straight, 8)) < abs(road.pursuit_steering(0.3, 0, straight, 2))


def test_preview_brakes_for_near_bends_and_short_free_road():
    far_bend = [0, 0, 0, 0, 0, 0.6]
    near_bend = far_bend[::-1]
    def limit(bend, distance):
        return road.preview_speed(bend, distance, 5, 3, 5)
    assert limit(near_bend, 12) < limit(far_bend, 12)
    assert limit([0] * 6, 2) < limit([0] * 6, 12)


def test_pose_replay_and_labels_on_a_left_turn():
    angles = np.linspace(0, 2 * np.pi, 200, endpoint=False)
    geometry = TrackGeometry(30 * np.cos(angles), 30 * np.sin(angles), np.ones(200), np.ones(200))
    poses = list(replay_perturbations(geometry, 123, 5, 3))
    assert poses == list(replay_perturbations(geometry, 123, 5, 3))
    assert len(poses) == 5
    for x, y, yaw, speed in poses:
        offset, heading, *bend, free = geometry_label(geometry, x, y, yaw)
        assert abs(offset) <= 0.68 + 1e-6
        assert abs(heading) <= 0.32
        assert min(bend) > 0
        assert 0 < free <= road.FREE_DISTANCE_M
        assert 0.5 <= speed < 5.4


def test_fitted_head_predicts_geometry_in_unscaled_feature_space():
    rng = np.random.default_rng(123)
    features = rng.normal(2, 3, (30, 4))
    labels = features @ rng.normal(size=(4, road.OUTPUTS)) + 2
    weight, bias = fit_head(features, labels, 1e-6)
    np.testing.assert_allclose(features @ weight + bias, labels, atol=1e-4)


def test_worker_uses_geometry_steering_offline_and_still_pits_on_lap_two(tmp_path):
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    geometry_bias = np.array([0.3, 0, *([0] * road.CURVATURE_SEGMENTS), 12], dtype=np.float32)
    layers = {name: np.zeros(shape, dtype=np.float32) for name, shape in resnet.weight_shapes().items()}
    layers["head.4.bias"][:] = (0.75, 0.5)
    np.savez(tmp_path / resnet.CHECKPOINT, format=resnet.FORMAT, speed_cap=8.0, **layers)
    candidate = Drive()
    with pytest.raises(FileNotFoundError, match=road.CHECKPOINT):
        candidate.load(tmp_path)
    np.savez(tmp_path / road.CHECKPOINT, format=road.FORMAT, bias=geometry_bias,
             weight=np.zeros((resnet.FEATURES - 2, road.OUTPUTS), dtype=np.float32))
    candidate.load(tmp_path)
    race = RaceSituation(position=1, lap=2, total_laps=10, gap_ahead_m=None, gap_behind_m=None,
                         grip_fraction=1.0, pit_window_open=True, pit_status="none", pit_requested=False,
                         mandatory_stop_served=False)
    with patch("numpy.load", side_effect=AssertionError("drive must not load weights")):
        action = candidate.drive(Observation(frame, 4.0, 0, "race", situation=race, car_state=CarState()))
    assert action.steering_rad < 0  # The original ResNet steering output is positive.
    assert action.pit_request


def test_legacy_preview_cannot_raise_solo_command_above_geometry_braking_limit():
    policy = resnet.Driver(resnet.TUNED_CONTROLLER, use_geometry_head=True)
    policy.speed_cap = resnet.SPEED_SCALE
    policy.weights = {}
    policy.inference = resnet._Inference()
    policy.controller = resnet.Controller(policy.controller_config)
    policy.geometry_head = lambda features: [0.0, 0.0, *([0.0] * road.CURVATURE_SEGMENTS), 0.0]
    observation = Observation(np.zeros((240, 320, 3), dtype=np.uint8), 4.0, 0, "practice")
    with (patch.object(policy.inference, "predict", return_value=(0.0, 1.0)),
          patch.object(resnet, "_preview_speed", side_effect=[8.0, 2.0]) as legacy_preview):
        assert policy.drive(observation).target_speed_mps == pytest.approx(3.8)
        assert policy.drive(observation).target_speed_mps < 3.8
    assert legacy_preview.call_count == 2
