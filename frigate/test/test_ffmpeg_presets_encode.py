"""Tests for parse_preset_hardware_acceleration_encode and encode presets."""

import unittest

from frigate.ffmpeg_presets import (
    PRESETS_HW_ACCEL_ENCODE_BIRDSEYE,
    PRESETS_HW_ACCEL_ENCODE_PREVIEW,
    EncodeTypeEnum,
    parse_preset_hardware_acceleration_encode,
)


class TestEncodePresetsExist(unittest.TestCase):
    def test_preview_has_nvidia_preset(self):
        assert "preset-nvidia" in PRESETS_HW_ACCEL_ENCODE_PREVIEW

    def test_preview_has_vaapi_preset(self):
        assert "preset-vaapi" in PRESETS_HW_ACCEL_ENCODE_PREVIEW

    def test_preview_has_qsv_preset(self):
        assert "preset-intel-qsv-h264" in PRESETS_HW_ACCEL_ENCODE_PREVIEW

    def test_preview_has_rkmpp_preset(self):
        assert "preset-rkmpp" in PRESETS_HW_ACCEL_ENCODE_PREVIEW

    def test_preview_has_amf_preset(self):
        assert "preset-amd-amf" in PRESETS_HW_ACCEL_ENCODE_PREVIEW

    def test_preview_has_default_preset(self):
        assert "default" in PRESETS_HW_ACCEL_ENCODE_PREVIEW


class TestPreviewEncodePresets(unittest.TestCase):
    def setUp(self):
        self.ffmpeg_path = "/usr/bin/ffmpeg"
        self.input = "-f concat -y -protocol_whitelist pipe,file -safe 0 -threads 1 -i /dev/stdin"
        self.output = "-threads 1 -g 40 -bf 0 -b:v 9216 -fps_mode vfr -movflags +faststart -pix_fmt yuv420p /tmp/test.mp4"

    def test_preview_default_uses_libx264(self):
        result = parse_preset_hardware_acceleration_encode(
            self.ffmpeg_path,
            "default",
            input=self.input,
            output=self.output,
            type=EncodeTypeEnum.preview,
        )
        assert "libx264" in result

    def test_preview_nvidia_uses_nvenc(self):
        result = parse_preset_hardware_acceleration_encode(
            self.ffmpeg_path,
            "preset-nvidia",
            input=self.input,
            output=self.output,
            type=EncodeTypeEnum.preview,
        )
        assert "h264_nvenc" in result
        assert "libx264" not in result

    def test_preview_unknown_preset_falls_back_to_default(self):
        result = parse_preset_hardware_acceleration_encode(
            self.ffmpeg_path,
            "preset-nonexistent",
            input=self.input,
            output=self.output,
            type=EncodeTypeEnum.preview,
        )
        assert "libx264" in result

    def test_preview_none_arg_falls_back_to_default(self):
        result = parse_preset_hardware_acceleration_encode(
            self.ffmpeg_path,
            None,
            input=self.input,
            output=self.output,
            type=EncodeTypeEnum.preview,
        )
        assert "libx264" in result

    def test_preview_nvidia_preset_contains_nvenc_flags(self):
        nvidia_preset = PRESETS_HW_ACCEL_ENCODE_PREVIEW["preset-nvidia"]
        assert "h264_nvenc" in nvidia_preset

    def test_preview_vaapi_preset_contains_vaapi_flags(self):
        vaapi_preset = PRESETS_HW_ACCEL_ENCODE_PREVIEW["preset-vaapi"]
        assert "h264_vaapi" in vaapi_preset

    def test_preview_qsv_preset_contains_qsv_flags(self):
        qsv_preset = PRESETS_HW_ACCEL_ENCODE_PREVIEW["preset-intel-qsv-h264"]
        assert "h264_qsv" in qsv_preset

    def test_preview_nvidia_matches_birdseye_pattern(self):
        """Preview NVIDIA preset should follow same pattern as birdseye."""
        preview_nvidia = PRESETS_HW_ACCEL_ENCODE_PREVIEW["preset-nvidia"]
        birdseye_nvidia = PRESETS_HW_ACCEL_ENCODE_BIRDSEYE["preset-nvidia"]
        assert preview_nvidia.count("{") == birdseye_nvidia.count("{")
        assert "h264_nvenc" in preview_nvidia
        assert "h264_nvenc" in birdseye_nvidia


class TestOutdatedComment(unittest.TestCase):
    def test_comment_is_updated(self):
        """The file should not contain the outdated CPU-only comment."""
        with open("frigate/ffmpeg_presets.py") as f:
            content = f.read()
        assert "only done on CPU" not in content
        assert "encoding of previews" not in content
