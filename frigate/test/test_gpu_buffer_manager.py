"""Tests for GpuBufferManager."""

import unittest
from unittest.mock import MagicMock, patch

from frigate.detectors.gpu_buffer_manager import (
    GpuBufferManager,
    _compute_buffer_sizes,
)


class TestBufferSizes(unittest.TestCase):
    """Verify _compute_buffer_sizes returns correct sizes."""

    def test_sizes_320(self):
        sizes = _compute_buffer_sizes(
            frame_height=1080, frame_width=1920, model_height=320, model_width=320
        )
        self.assertEqual(sizes["yuv_frame"], 1080 * 3 // 2 * 1920)
        self.assertEqual(sizes["rgb_intermediate"], 320 * 320 * 3)
        self.assertEqual(sizes["tensor"], 320 * 320 * 3 * 4)
        self.assertEqual(sizes["output_detections"], 20 * 6 * 4)
        self.assertEqual(sizes["nms_output"], 20 * 6 * 4)

    def test_sizes_640(self):
        sizes = _compute_buffer_sizes(
            frame_height=1080, frame_width=1920, model_height=640, model_width=640
        )
        self.assertEqual(sizes["yuv_frame"], 1080 * 3 // 2 * 1920)
        self.assertEqual(sizes["rgb_intermediate"], 640 * 640 * 3)
        self.assertEqual(sizes["tensor"], 640 * 640 * 3 * 4)
        self.assertEqual(sizes["output_detections"], 20 * 6 * 4)
        self.assertEqual(sizes["nms_output"], 20 * 6 * 4)


class TestGpuBufferManagerInit(unittest.TestCase):
    """Verify default state after construction."""

    def test_default_out_of_memory_is_false(self):
        mgr = GpuBufferManager()
        self.assertFalse(mgr.out_of_memory)

    def test_no_buffers_after_init(self):
        mgr = GpuBufferManager()
        self.assertIsNone(mgr.get_buffer("yuv_frame"))

    def test_reset_on_empty_manager_is_safe(self):
        mgr = GpuBufferManager()
        mgr.reset()
        self.assertFalse(mgr.out_of_memory)


class TestGpuBufferManagerRegistration(unittest.TestCase):
    """Verify register_model allocates and stores buffers."""

    def setUp(self):
        self.mock_cuda = MagicMock()
        self.mock_cuda.CUresult.CUDA_SUCCESS = 0
        self.mock_cuda.cuMemAlloc.return_value = (0, 0xDEADBEEF)

        self._patcher = patch(
            "frigate.detectors.gpu_buffer_manager.cuda", self.mock_cuda
        )
        self._patcher.start()
        self.mgr = GpuBufferManager()

    def tearDown(self):
        self._patcher.stop()

    def test_register_model_320_creates_five_buffers(self):
        self.mgr.register_model(
            "test",
            frame_height=1080,
            frame_width=1920,
            model_height=320,
            model_width=320,
        )

        for name in [
            "yuv_frame",
            "rgb_intermediate",
            "tensor",
            "output_detections",
            "nms_output",
        ]:
            ptr = self.mgr.get_buffer(f"test:{name}")
            self.assertIsNotNone(ptr, f"buffer {name} should not be None")
            self.assertEqual(ptr, 0xDEADBEEF)

    def test_register_model_640_creates_five_buffers(self):
        self.mgr.register_model(
            "cam1",
            frame_height=1080,
            frame_width=1920,
            model_height=640,
            model_width=640,
        )

        for name in [
            "yuv_frame",
            "rgb_intermediate",
            "tensor",
            "output_detections",
            "nms_output",
        ]:
            ptr = self.mgr.get_buffer(f"cam1:{name}")
            self.assertIsNotNone(ptr, f"buffer {name} should not be None")

    def test_get_buffer_with_short_name_for_single_model(self):
        self.mgr.register_model(
            "default",
            frame_height=1080,
            frame_width=1920,
            model_height=320,
            model_width=320,
        )
        ptr = self.mgr.get_buffer("yuv_frame")
        self.assertIsNotNone(ptr)

    def test_get_buffer_short_name_ambiguous_returns_none(self):
        self.mgr.register_model(
            "cam1",
            frame_height=1080,
            frame_width=1920,
            model_height=320,
            model_width=320,
        )
        self.mgr.register_model(
            "cam2",
            frame_height=720,
            frame_width=1280,
            model_height=320,
            model_width=320,
        )
        ptr = self.mgr.get_buffer("yuv_frame")
        self.assertIsNone(ptr)

    def test_unknown_buffer_returns_none(self):
        self.mgr.register_model(
            "test",
            frame_height=1080,
            frame_width=1920,
            model_height=320,
            model_width=320,
        )
        ptr = self.mgr.get_buffer("nonexistent")
        self.assertIsNone(ptr)


class TestGpuBufferManagerOom(unittest.TestCase):
    """Verify out-of-memory handling."""

    def setUp(self):
        self.mock_cuda = MagicMock()
        self.mock_cuda.CUresult.CUDA_SUCCESS = 0
        self.mock_cuda.cuMemAlloc.return_value = (1, 0)

        self._patcher = patch(
            "frigate.detectors.gpu_buffer_manager.cuda", self.mock_cuda
        )
        self._patcher.start()

    def tearDown(self):
        self._patcher.stop()

    def test_out_of_memory_returns_none_and_sets_flag(self):
        mgr = GpuBufferManager()
        mgr.register_model(
            "test",
            frame_height=1080,
            frame_width=1920,
            model_height=320,
            model_width=320,
        )

        self.assertTrue(mgr.out_of_memory)
        self.assertIsNone(mgr.get_buffer("test:yuv_frame"))

    def test_subsequent_register_skipped_on_oom(self):
        mgr = GpuBufferManager()
        mgr.register_model(
            "test",
            frame_height=1080,
            frame_width=1920,
            model_height=320,
            model_width=320,
        )

        self.assertTrue(mgr.out_of_memory)
        self.assertIsNone(mgr.get_buffer("test:rgb_intermediate"))


class TestGpuBufferManagerReset(unittest.TestCase):
    """Verify reset() frees memory and allows re-initialization."""

    def setUp(self):
        self.mock_cuda = MagicMock()
        self.mock_cuda.CUresult.CUDA_SUCCESS = 0
        self.mock_cuda.cuMemAlloc.return_value = (0, 0xDEADBEEF)

        self._patcher = patch(
            "frigate.detectors.gpu_buffer_manager.cuda", self.mock_cuda
        )
        self._patcher.start()

    def tearDown(self):
        self._patcher.stop()

    def test_reset_clears_all_buffers(self):
        mgr = GpuBufferManager()
        mgr.register_model(
            "test",
            frame_height=1080,
            frame_width=1920,
            model_height=320,
            model_width=320,
        )

        mgr.reset()

        self.assertFalse(mgr.out_of_memory)
        self.assertIsNone(mgr.get_buffer("test:yuv_frame"))

    def test_can_register_after_reset(self):
        mgr = GpuBufferManager()
        mgr.register_model(
            "test",
            frame_height=1080,
            frame_width=1920,
            model_height=320,
            model_width=320,
        )
        mgr.reset()

        mgr.register_model(
            "test",
            frame_height=1080,
            frame_width=1920,
            model_height=320,
            model_width=320,
        )
        self.assertIsNotNone(mgr.get_buffer("test:yuv_frame"))

    def test_cu_mem_free_called_on_reset(self):
        mgr = GpuBufferManager()
        mgr.register_model(
            "test",
            frame_height=1080,
            frame_width=1920,
            model_height=320,
            model_width=320,
        )

        mgr.reset()

        self.assertEqual(self.mock_cuda.cuMemFree.call_count, 5)

    def test_reset_clears_oom_flag(self):
        self.mock_cuda.cuMemAlloc.return_value = (1, 0)

        mgr = GpuBufferManager()
        mgr.register_model(
            "test",
            frame_height=1080,
            frame_width=1920,
            model_height=320,
            model_width=320,
        )
        self.assertTrue(mgr.out_of_memory)

        mgr.reset()
        self.assertFalse(mgr.out_of_memory)


class TestGpuBufferManagerCudaUnavailable(unittest.TestCase):
    """Verify behavior when cuda-python is not installed."""

    def test_cuda_unavailable_sets_oom_on_register(self):
        with patch("frigate.detectors.gpu_buffer_manager.cuda", None):
            mgr = GpuBufferManager()
            mgr.register_model(
                "test",
                frame_height=1080,
                frame_width=1920,
                model_height=320,
                model_width=320,
            )
            self.assertTrue(mgr.out_of_memory)
            self.assertIsNone(mgr.get_buffer("test:yuv_frame"))
