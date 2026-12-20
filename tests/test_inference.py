"""CPU-only checks for the stable mock inference interface."""

from __future__ import annotations

import contextlib
import io
import json
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

from inference import translate
from inference.__main__ import main as cli_main
from inference.errors import InferenceInputError
from inference.fixture import generate_fixture
from inference.media import _fit_rgb, _rotation_turns, _sample_indices, _upright, prepare_clip
from inference.types import TranslateOptions


class _TempDirTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def fixture(self, name: str = "sample.mp4", **kwargs: int) -> Path:
        return generate_fixture(self.root / name, **kwargs)

    def corrupt(self, name: str = "corrupt.mp4") -> Path:
        path = self.root / name
        path.write_bytes(b"not a video")
        return path


class EndToEndTests(_TempDirTestCase):
    """Uses generated MP4 fixtures, so these need PyAV with an MPEG-4 encoder."""

    def test_valid_clip_returns_labeled_mock_result(self) -> None:
        result = translate([self.fixture()])[0]
        self.assertTrue(result.ok)
        self.assertEqual(result.backend, "mock")
        self.assertEqual(result.text, "[MOCK] 12 of 12 frames sampled")
        self.assertEqual(result.media.source_frames, 12)
        self.assertEqual(result.media.rotation_degrees, 0)
        self.assertEqual((result.media.prepared_width, result.media.prepared_height), (224, 224))
        self.assertEqual(result.media.frame_indices[0], 0)
        self.assertEqual(result.media.frame_indices[-1], 11)
        self.assertNotIn(str(self.root), json.dumps(result.as_dict()))

    def test_empty_and_corrupt_files_are_safe_errors(self) -> None:
        empty = self.root / "empty.mp4"
        empty.touch()
        results = translate([empty, self.corrupt()])
        self.assertEqual([result.error.code for result in results], ["empty_input", "corrupt_video"])
        self.assertTrue(all(result.text is None for result in results))
        self.assertTrue(all(not result.error.retryable for result in results))

    def test_missing_file_is_reported_without_path(self) -> None:
        missing = self.root / "nowhere.mp4"
        result = translate([missing])[0]
        self.assertEqual(result.error.code, "input_not_found")
        self.assertNotIn(str(self.root), json.dumps(result.as_dict()))

    def test_mixed_batch_preserves_order_and_continues_after_error(self) -> None:
        valid = self.fixture("valid.mp4", frames=11)
        results = translate([self.corrupt("bad.mp4"), valid])
        self.assertEqual([result.input_index for result in results], [0, 1])
        self.assertEqual(results[0].error.code, "corrupt_video")
        self.assertEqual(results[1].text, "[MOCK] 10 of 11 frames sampled")

    def test_aspect_ratio_and_odd_frame_sampling(self) -> None:
        portrait_path = self.fixture("portrait.mp4", width=180, height=320, frames=5)
        portrait = translate([portrait_path])[0]
        landscape = translate([self.fixture("landscape.mp4", width=320, height=180, frames=7)])[0]
        self.assertEqual(portrait.media.sampled_frames, 4)
        self.assertEqual(landscape.media.sampled_frames, 6)
        self.assertEqual(portrait.media.source_width, 180)
        self.assertEqual(landscape.media.source_height, 180)
        self.assertEqual(portrait.media.frame_indices[0], 0)
        self.assertEqual(landscape.media.frame_indices[-1], 6)
        prepared = prepare_clip(portrait_path, TranslateOptions())
        self.assertEqual(prepared.frames.shape, (4, 224, 224, 3))
        self.assertEqual(prepared.frames.dtype, np.uint8)
        self.assertTrue((prepared.frames[0, 112, 0] == 127).all())

    def test_limits_are_enforced_before_backend(self) -> None:
        clip = self.fixture(frames=12)  # 10 fps, so 1.1 s from first to last frame
        too_many, too_long, too_big = translate(
            [clip], options={"max_decoded_frames": 5}
        ) + translate([clip], options={"max_duration_seconds": 0.5}) + translate(
            [clip], options={"max_input_bytes": 10}
        )
        self.assertEqual(too_many.error.code, "too_many_frames")
        self.assertEqual(too_long.error.code, "input_too_long")
        self.assertEqual(too_big.error.code, "input_too_large")

    def test_unknown_backend_never_falls_back_to_mock(self) -> None:
        result = translate([self.fixture()], backend="future-model")[0]
        self.assertEqual(result.error.code, "backend_unavailable")
        self.assertIsNone(result.text)

    def test_failing_backend_is_reported_not_replaced_by_mock(self) -> None:
        class Broken:
            name = "broken"

            def translate(self, clip, options):
                raise RuntimeError("boom")

        result = translate([self.fixture()], backend=Broken())[0]
        self.assertEqual(result.backend, "broken")
        self.assertEqual(result.error.code, "backend_failed")
        self.assertTrue(result.error.retryable)
        self.assertIsNone(result.text)

    def test_phone_portrait_rotation_metadata_is_applied(self) -> None:
        # Write the 90-degree clockwise display matrix phones use into the MP4 track
        # header. It maps stored (x, y) to displayed (height - y, x).
        clip = self.fixture(frames=4)
        data = bytearray(clip.read_bytes())
        header = data.index(b"tkhd") + 4
        matrix = header + (52 if data[header] == 1 else 40)
        one = 1 << 16
        data[matrix : matrix + 36] = struct.pack(">9i", 0, one, 0, -one, 0, 0, 180 * one, 0, 1 << 30)
        clip.write_bytes(data)

        prepared = prepare_clip(clip, TranslateOptions())
        self.assertEqual((prepared.metadata.source_width, prepared.metadata.source_height), (180, 320))
        self.assertEqual(prepared.metadata.rotation_degrees, 270)
        # The shape starts at the stored bottom-left, which is displayed at the top-left.
        # 180x320 scales to 126x224, so the picture starts at column 49.
        first = prepared.frames[0].astype(int)
        self.assertGreater(first[12, 61, 2], 200)
        self.assertLess(first[12, 163, 2], 80)
        self.assertLess(first[211, 61, 2], 80)

    def test_cli_exit_status_and_json(self) -> None:
        good = str(self.fixture())
        for argv, expected_status, expected_codes in (
            ([good], 0, [None]),
            ([good, str(self.corrupt())], 1, [None, "corrupt_video"]),
        ):
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                status = cli_main(["--backend", "mock", *argv])
            payload = json.loads(output.getvalue())
            self.assertEqual(status, expected_status)
            self.assertEqual([item["error"] and item["error"]["code"] for item in payload], expected_codes)


class MediaContractTests(unittest.TestCase):
    """Pure-array checks of the V2 parity contract. No video codec needed."""

    def test_variable_timestamp_selection_uses_nearest_full_timeline_frames(self) -> None:
        self.assertEqual(_sample_indices([0.0, 0.04, 0.30, 1.0, 1.01]), [0, 2, 3, 4])

    def test_still_image_uses_a_repeated_pair(self) -> None:
        self.assertEqual(_sample_indices([0.0]), [0, 0])

    def test_sampling_caps_at_32_frames(self) -> None:
        indices = _sample_indices([i / 30 for i in range(300)])
        self.assertEqual(len(indices), 32)
        self.assertEqual((indices[0], indices[-1]), (0, 299))

    def test_fit_matches_training_inter_area_letterbox(self) -> None:
        rng = np.random.default_rng(0)
        rgb = rng.integers(0, 256, size=(180, 320, 3), dtype=np.uint8)
        fitted = _fit_rgb(rgb)
        self.assertEqual(fitted.shape, (224, 224, 3))
        # 320x180 scales to 224x126, centered with 49 rows of padding above.
        expected = cv2.resize(rgb, (224, 126), interpolation=cv2.INTER_AREA)
        np.testing.assert_array_equal(fitted[49:175], expected)
        self.assertTrue((fitted[:49] == 127).all())
        self.assertTrue((fitted[175:] == 127).all())

    def test_rotation_metadata_maps_to_upright_quarter_turns(self) -> None:
        frame = lambda angle: SimpleNamespace(rotation=angle)  # noqa: E731
        self.assertEqual(_rotation_turns(SimpleNamespace()), 0)
        self.assertEqual(_rotation_turns(frame(None)), 0)
        self.assertEqual(_rotation_turns(frame(0)), 0)
        self.assertEqual(_rotation_turns(frame(-90)), 3)  # typical phone portrait
        self.assertEqual(_rotation_turns(frame(90)), 1)
        self.assertEqual(_rotation_turns(frame(180)), 2)
        with self.assertRaises(InferenceInputError):
            _rotation_turns(frame(45))

    def test_upright_rotates_stored_landscape_into_portrait(self) -> None:
        stored = np.zeros((180, 320, 3), dtype=np.uint8)
        stored[0, 0] = 255  # top-left marker
        upright = _upright(stored, 3)  # 90 degrees clockwise
        self.assertEqual(upright.shape, (320, 180, 3))
        self.assertEqual(upright[0, -1, 0], 255)  # marker moves to top-right
        self.assertTrue(upright.flags["C_CONTIGUOUS"])

    def test_unexpected_media_failure_is_not_labeled_as_backend(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            clip = Path(folder) / "clip.mp4"
            clip.write_bytes(b"x")
            with mock.patch("inference.media._timeline", side_effect=KeyError("surprise")):
                result = translate([clip])[0]
        self.assertEqual(result.error.code, "media_processing_failed")
        self.assertFalse(result.error.retryable)


class OptionsTests(unittest.TestCase):
    def test_unknown_and_invalid_options_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            TranslateOptions.from_value({"temperature": 0.7})
        with self.assertRaises(ValueError):
            TranslateOptions.from_value({"max_decoded_frames": 0})
        with self.assertRaises(ValueError):
            TranslateOptions(max_duration_seconds=-1)

    def test_single_path_is_rejected(self) -> None:
        with self.assertRaises(TypeError):
            translate("clip.mp4")


if __name__ == "__main__":
    unittest.main()
