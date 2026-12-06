import numpy as np
import pytest

from participants.fast_student_lighting import CHECKPOINT, SpeedFit, lighting_variant, refit


def test_lighting_variant_is_repeatable_and_preserves_frame_format():
    frame = np.tile(np.arange(256, dtype=np.uint8)[None, :, None], (4, 1, 3))
    variant = lighting_variant(frame, np.random.default_rng(7))
    np.testing.assert_array_equal(variant, lighting_variant(frame, np.random.default_rng(7)))
    assert variant.shape == frame.shape
    assert variant.dtype == frame.dtype
    assert np.all(np.diff(variant.astype(np.float64), axis=1) >= 0)
    assert not np.array_equal(variant, frame)


def test_speed_fit_can_preserve_clean_speed_while_correcting_paired_variant():
    fit = SpeedFit(size=2)
    clean = np.array([1.0, 0.0])
    variant = np.array([1.0, 1.0])
    fit.add(clean, residual=0.0, weight=2.0)
    fit.add(variant, residual=-0.25)
    delta = fit.correction(ridge=0.001)
    assert abs(clean @ delta[:-1] + delta[-1]) < 0.001
    assert abs(variant @ delta[:-1] + delta[-1] + 0.25) < 0.001


@pytest.mark.parametrize("hard_link", [False, True])
def test_refit_rejects_checkpoint_as_output(tmp_path, hard_link):
    checkpoint = tmp_path / CHECKPOINT
    checkpoint.write_bytes(b"original checkpoint")
    output_dir = tmp_path / "out" if hard_link else tmp_path
    if hard_link:
        output_dir.mkdir()
        (output_dir / CHECKPOINT).hardlink_to(checkpoint)

    with pytest.raises(ValueError, match="output must not overwrite the original checkpoint"):
        refit(checkpoint, [], output_dir, variants=1, seed=0, ridge=0.001)
    assert checkpoint.read_bytes() == b"original checkpoint"
