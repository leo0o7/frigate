"""Tests for parse_preset_hardware_acceleration_encode and encode presets."""

import queue
import threading
import unittest
from typing import Any
from unittest.mock import patch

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

    @patch("frigate.util.nvenc_session.acquire_nvenc_session", return_value=True)
    def test_preview_nvidia_uses_nvenc(self, _mock_acquire):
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


class TestBirdseyeEncodePresets(unittest.TestCase):
    def setUp(self):
        self.ffmpeg_path = "/usr/bin/ffmpeg"
        self.input = (
            "-threads 1 -f rawvideo -pix_fmt yuv420p -video_size 1280x720 -i pipe:"
        )
        self.output = "-threads 1 -f mpegts -s 1280x720 pipe:"

    def test_birdseye_default_uses_libx264(self):
        result = parse_preset_hardware_acceleration_encode(
            self.ffmpeg_path,
            "default",
            input=self.input,
            output=self.output,
            type=EncodeTypeEnum.birdseye,
        )
        assert "libx264" in result

    @patch("frigate.util.nvenc_session.acquire_nvenc_session", return_value=True)
    def test_birdseye_nvidia_uses_nvenc(self, _mock_acquire):
        result = parse_preset_hardware_acceleration_encode(
            self.ffmpeg_path,
            "preset-nvidia",
            input=self.input,
            output=self.output,
            type=EncodeTypeEnum.birdseye,
        )
        assert "h264_nvenc" in result
        assert "libx264" not in result

    def test_birdseye_empty_hwaccel_falls_back(self):
        result = parse_preset_hardware_acceleration_encode(
            self.ffmpeg_path,
            "",
            input=self.input,
            output=self.output,
            type=EncodeTypeEnum.birdseye,
        )
        assert "libx264" in result

    def test_birdseye_unknown_preset_falls_back_to_default(self):
        result = parse_preset_hardware_acceleration_encode(
            self.ffmpeg_path,
            "preset-nonexistent",
            input=self.input,
            output=self.output,
            type=EncodeTypeEnum.birdseye,
        )
        assert "libx264" in result

    def test_birdseye_nvidia_preset_from_dict(self):
        """Verify the NVENC preset string contains expected codec."""
        nvidia_preset = PRESETS_HW_ACCEL_ENCODE_BIRDSEYE["preset-nvidia"]
        assert "h264_nvenc" in nvidia_preset

    @patch("frigate.util.nvenc_session.acquire_nvenc_session", return_value=True)
    def test_birdseye_ffmpeg_converter_uses_encode_config(self, _mock_acquire):
        """Test that FFMpegConverter builds correct command with encode config."""
        from frigate.config.camera.encode import EncodeHardwareConfig

        encode_config = EncodeHardwareConfig(hwaccel_args="preset-nvidia", gpu=0)
        result = parse_preset_hardware_acceleration_encode(
            self.ffmpeg_path,
            encode_config.hwaccel_args,
            input=self.input,
            output=self.output,
            type=EncodeTypeEnum.birdseye,
            gpu=encode_config.gpu,
        )
        assert "h264_nvenc" in result
        assert "mpeg1video" not in result

    def test_birdseye_encode_config_with_empty_hwaccel_falls_to_default(self):
        """Empty hwaccel_args in encode config falls through to default preset."""
        from frigate.config.camera.encode import EncodeHardwareConfig

        encode_config = EncodeHardwareConfig(hwaccel_args="")
        result = parse_preset_hardware_acceleration_encode(
            self.ffmpeg_path,
            encode_config.hwaccel_args,
            input=self.input,
            output=self.output,
            type=EncodeTypeEnum.birdseye,
            gpu=encode_config.gpu,
        )
        assert "libx264" in result

    def test_birdseye_encode_config_none_hwaccel_falls_to_default(self):
        """None hwaccel_args in encode config falls through to default preset."""
        result = parse_preset_hardware_acceleration_encode(
            self.ffmpeg_path,
            None,
            input=self.input,
            output=self.output,
            type=EncodeTypeEnum.birdseye,
        )
        assert "libx264" in result


class TestOutdatedComment(unittest.TestCase):
    def test_comment_is_updated(self):
        """The file should not contain the outdated CPU-only comment."""
        with open("frigate/ffmpeg_presets.py") as f:
            content = f.read()
        assert "only done on CPU" not in content
        assert "encoding of previews" not in content


class TestNvencSessionFallback(unittest.TestCase):
    """Tests that NVENC session exhaustion causes CPU fallback."""

    def setUp(self):
        self.ffmpeg_path = "/usr/bin/ffmpeg"
        self.input = (
            "-threads 1 -f rawvideo -pix_fmt yuv420p -video_size 1280x720 -i pipe:"
        )
        self.output = "-threads 1 -f mpegts -s 1280x720 pipe:"

    @patch("frigate.util.nvenc_session.acquire_nvenc_session", return_value=False)
    def test_falls_back_when_nvenc_session_exhausted(self, _mock_acquire):
        """When NVENC session limit is reached, fall back to default CPU preset."""
        result = parse_preset_hardware_acceleration_encode(
            self.ffmpeg_path,
            "preset-nvidia",
            input=self.input,
            output=self.output,
            type=EncodeTypeEnum.birdseye,
        )
        assert "libx264" in result
        assert "nvenc" not in result
        _mock_acquire.assert_called_once()

    @patch("frigate.util.nvenc_session.acquire_nvenc_session", return_value=False)
    def test_falls_back_on_preview_when_exhausted(self, _mock_acquire):
        """Preview NVENC also falls back to CPU when sessions exhausted."""
        result = parse_preset_hardware_acceleration_encode(
            self.ffmpeg_path,
            "preset-nvidia",
            input="-f concat -i /dev/stdin",
            output="-threads 1 -b:v 9216 /tmp/test.mp4",
            type=EncodeTypeEnum.preview,
        )
        assert "libx264" in result
        assert "nvenc" not in result

    @patch("frigate.util.nvenc_session.acquire_nvenc_session", return_value=False)
    def test_falls_back_on_timelapse_when_exhausted(self, _mock_acquire):
        """Timelapse NVENC also falls back to CPU when sessions exhausted."""
        result = parse_preset_hardware_acceleration_encode(
            self.ffmpeg_path,
            "preset-nvidia",
            input="-i input.mp4",
            output="-c:v libx264 output.mp4",
            type=EncodeTypeEnum.timelapse,
        )
        assert "libx264" in result
        assert "nvenc" not in result

    @patch("frigate.util.nvenc_session.acquire_nvenc_session", return_value=False)
    def test_default_preset_not_affected_by_session_tracking(self, _mock_acquire):
        """Default (software) presets should not acquire NVENC sessions."""
        result = parse_preset_hardware_acceleration_encode(
            self.ffmpeg_path,
            "default",
            input=self.input,
            output=self.output,
            type=EncodeTypeEnum.birdseye,
        )
        assert "libx264" in result
        _mock_acquire.assert_not_called()


class TestCameraEncodePresets(unittest.TestCase):
    """Tests for camera.py FFMpegConverter with hardware encode support."""

    def setUp(self):
        self.ffmpeg = type("FfmpegConfig", (), {"ffmpeg_path": "/usr/bin/ffmpeg"})()
        self.input_queue: Any = queue.Queue()
        self.stop_event = threading.Event()

    @patch("subprocess.Popen")
    @patch("frigate.util.nvenc_session.acquire_nvenc_session", return_value=True)
    def test_camera_hw_encode_uses_nvenc(self, _mock_acquire, mock_popen):
        """Camera FFMpegConverter with NVENC config uses h264_nvenc."""
        from frigate.config.camera.encode import EncodeHardwareConfig
        from frigate.output.camera import FFMpegConverter

        encode_config = EncodeHardwareConfig(hwaccel_args="preset-nvidia", gpu=0)
        FFMpegConverter(
            "test_cam",
            self.ffmpeg,
            self.input_queue,
            self.stop_event,
            1920,
            1080,
            640,
            360,
            5,
            encode_config=encode_config,
        )

        cmd = mock_popen.call_args[0][0]
        cmd_str = " ".join(cmd)
        assert "h264_nvenc" in cmd_str, f"Expected h264_nvenc in command: {cmd_str}"
        assert "mpeg1video" not in cmd_str

    @patch("subprocess.Popen")
    def test_camera_no_hw_fallback_to_mpeg1video(self, mock_popen):
        """Camera FFMpegConverter without encode config uses mpeg1video."""
        from frigate.output.camera import FFMpegConverter

        FFMpegConverter(
            "test_cam",
            self.ffmpeg,
            self.input_queue,
            self.stop_event,
            1920,
            1080,
            640,
            360,
            5,
        )

        cmd = mock_popen.call_args[0][0]
        cmd_str = " ".join(cmd)
        assert "mpeg1video" in cmd_str, f"Expected mpeg1video in command: {cmd_str}"
        assert "h264_nvenc" not in cmd_str


class TestNvencSessionModule(unittest.TestCase):
    """Tests for frigate.util.nvenc_session module directly."""

    def setUp(self):
        import frigate.util.nvenc_session as ns

        ns._semaphore = None
        ns._limit = 2

    def test_acquire_and_release(self):
        from frigate.util.nvenc_session import (
            acquire_nvenc_session,
            release_nvenc_session,
        )

        assert acquire_nvenc_session(timeout=1.0) is True
        release_nvenc_session()

    def test_acquire_multiple_until_limit(self):
        from frigate.util.nvenc_session import (
            acquire_nvenc_session,
            release_nvenc_session,
        )

        assert acquire_nvenc_session(timeout=1.0) is True
        assert acquire_nvenc_session(timeout=1.0) is True

        assert acquire_nvenc_session(timeout=0.1) is False

        release_nvenc_session()
        assert acquire_nvenc_session(timeout=1.0) is True

        release_nvenc_session()
        release_nvenc_session()

    def test_release_without_acquire_is_safe(self):
        from frigate.util.nvenc_session import (
            acquire_nvenc_session,
            release_nvenc_session,
        )

        release_nvenc_session()

        assert acquire_nvenc_session(timeout=1.0) is True
        release_nvenc_session()

    def test_double_release_is_safe(self):
        from frigate.util.nvenc_session import (
            acquire_nvenc_session,
            release_nvenc_session,
        )

        assert acquire_nvenc_session(timeout=1.0) is True
        release_nvenc_session()
        release_nvenc_session()

    def test_acquire_after_release_cycles(self):
        from frigate.util.nvenc_session import (
            acquire_nvenc_session,
            release_nvenc_session,
        )

        for _ in range(5):
            assert acquire_nvenc_session(timeout=1.0) is True
            release_nvenc_session()

    def test_concurrent_acquire_release(self):
        import threading
        import time

        from frigate.util.nvenc_session import (
            acquire_nvenc_session,
            release_nvenc_session,
        )

        results: list[str] = []
        errors: list[Exception] = []
        acquired_lock = threading.Lock()
        acquired_count = 0
        all_acquired_ev = threading.Event()
        release_ev = threading.Event()

        def worker():
            nonlocal acquired_count
            try:
                if acquire_nvenc_session(timeout=0.1):
                    with acquired_lock:
                        acquired_count += 1
                        if acquired_count == 2:
                            all_acquired_ev.set()

                    release_ev.wait(timeout=10)
                    results.append("acquired")
                    release_nvenc_session()
                    results.append("released")
                else:
                    results.append("denied")
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=worker) for _ in range(5)]
        for t in threads:
            t.start()

        all_acquired_ev.wait(timeout=5)
        time.sleep(0.5)

        release_ev.set()

        for t in threads:
            t.join(timeout=5)

        assert len(errors) == 0, f"Errors occurred: {errors}"

        acq = results.count("acquired")
        rel = results.count("released")
        den = results.count("denied")

        assert acq == 2, f"Expected 2 acquired, got {acq}: {results}"
        assert rel == 2, f"Expected 2 released, got {rel}"
        assert den == 3, f"Expected 3 denied, got {den}"
