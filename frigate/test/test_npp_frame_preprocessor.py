"""Tests for NppFramePreprocessor."""

import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from frigate.detectors.gpu_buffer_manager import GpuBufferManager
from frigate.detectors.npp_frame_preprocessor import (
    NppError,
    NppFramePreprocessor,
)


def _make_npp(success_val=0):
    """Build a mock NPP module with predictable return values."""
    m = MagicMock()
    m.NPP_SUCCESS = success_val
    m.NPPI_INTER_LINEAR = 1

    # Make NppiSize and NppiRect callables that return themselves
    m.NppiSize = MagicMock(return_value=MagicMock())
    m.NppiRect = MagicMock(return_value=MagicMock())
    m.Npp32f = MagicMock(side_effect=lambda v: v)

    # All image-processing functions return success by default
    for fn_name in [
        "nppiYUVToRGB_8u_P3R3C4",
        "nppiResize_8u_C4R",
        "nppiConvert_8u32f_C4R",
        "nppiDivC_32f_C4R",
    ]:
        getattr(m, fn_name).return_value = success_val

    return m


def _make_cuda(success_val=0):
    """Build a mock CUDA module with predictable return values."""
    m = MagicMock()
    m.CUresult.CUDA_SUCCESS = success_val
    m.CUmemorytype.CU_MEMORYTYPE_HOST = 1
    m.CUmemorytype.CU_MEMORYTYPE_DEVICE = 2
    m.CUDA_MEMCPY2D = MagicMock(return_value=MagicMock())

    m.cuMemAlloc.return_value = (success_val, 0x1000)
    m.cuMemFree.return_value = success_val
    m.cuStreamCreate.return_value = (success_val, 0x2000)
    m.cuMemcpy2DAsync.return_value = success_val
    m.cuStreamSynchronize.return_value = success_val

    return m


class _BaseTest(unittest.TestCase):
    """Shared setUp / tearDown for all NppFramePreprocessor tests."""

    NPP_SUCCESS = 0

    def setUp(self):
        self.mock_cuda = _make_cuda()
        self.mock_npp = _make_npp()

        self._cuda_patcher = patch(
            "frigate.detectors.npp_frame_preprocessor.cuda", self.mock_cuda
        )
        self._cuda_patcher.start()

        self._npp_patcher = patch(
            "frigate.detectors.npp_frame_preprocessor.npp", self.mock_npp
        )
        self._npp_patcher.start()

        # Also patch the cuda used by GpuBufferManager
        self._buf_cuda_patcher = patch(
            "frigate.detectors.gpu_buffer_manager.cuda", self.mock_cuda
        )
        self._buf_cuda_patcher.start()

        self.bm = GpuBufferManager()
        self.bm.register_model(
            "test",
            frame_height=1080,
            frame_width=1920,
            model_height=320,
            model_width=320,
        )

    def tearDown(self):
        self._cuda_patcher.stop()
        self._npp_patcher.stop()
        self._buf_cuda_patcher.stop()

    def _make_pre(self, **kw):
        return NppFramePreprocessor(
            buffer_manager=self.bm,
            model_name="test",
            frame_height=1080,
            frame_width=1920,
            model_height=320,
            model_width=320,
            **kw,
        )


class TestNppFramePreprocessorInit(_BaseTest):
    """Verify construction and buffer lookup."""

    def test_constructor_requires_buffer_manager(self):
        pre = self._make_pre()
        self.assertIsNotNone(pre)

    def test_constructor_creates_cuda_stream(self):
        pre = self._make_pre()
        self.assertIsNotNone(pre.stream)

    def test_constructor_without_registered_model_returns_none_buffers(self):
        bm = GpuBufferManager()
        pre = NppFramePreprocessor(
            buffer_manager=bm,
            model_name="missing",
            frame_height=1080,
            frame_width=1920,
            model_height=320,
            model_width=320,
        )
        self.assertIsNone(pre.yuv_ptr)
        self.assertIsNone(pre.rgb_ptr)
        self.assertIsNone(pre.tensor_ptr)


class TestNppFramePreprocessorNoRegion(_BaseTest):
    """Verify behavior with empty region list."""

    def test_process_no_regions_returns_tensor_pointer(self):
        frame = np.zeros(1080 * 3 // 2 * 1920, dtype=np.uint8)
        result = self._make_pre().process_regions(frame, [])
        self.assertIsNotNone(result)


class TestNppFramePreprocessorOneRegion(_BaseTest):
    """Verify processing a single region."""

    def test_process_uploads_yuv_frame(self):
        frame = np.zeros(1080 * 3 // 2 * 1920, dtype=np.uint8)
        self._make_pre().process_regions(frame, [(0, 0, 320, 320)])
        self.mock_cuda.cuMemcpy2DAsync.assert_called_once()

    def test_process_calls_yuv_to_rgb(self):
        frame = np.zeros(1080 * 3 // 2 * 1920, dtype=np.uint8)
        self._make_pre().process_regions(frame, [(0, 0, 320, 320)])
        self.mock_npp.nppiYUVToRGB_8u_P3R3C4.assert_called_once()

    def test_process_calls_resize(self):
        frame = np.zeros(1080 * 3 // 2 * 1920, dtype=np.uint8)
        self._make_pre().process_regions(frame, [(0, 0, 320, 320)])
        self.mock_npp.nppiResize_8u_C4R.assert_called_once()

    def test_process_calls_normalize(self):
        frame = np.zeros(1080 * 3 // 2 * 1920, dtype=np.uint8)
        self._make_pre().process_regions(frame, [(0, 0, 320, 320)])
        self.mock_npp.nppiConvert_8u32f_C4R.assert_called_once()
        self.mock_npp.nppiDivC_32f_C4R.assert_called_once()

    def test_process_returns_tensor_pointer(self):
        frame = np.zeros(1080 * 3 // 2 * 1920, dtype=np.uint8)
        result = self._make_pre().process_regions(frame, [(0, 0, 320, 320)])
        self.assertIsNotNone(result)
        self.assertIsInstance(result, int)


class TestNppFramePreprocessorMultipleRegions(_BaseTest):
    """Verify processing multiple regions."""

    def test_yuv_uploaded_once_for_multiple_regions(self):
        frame = np.zeros(1080 * 3 // 2 * 1920, dtype=np.uint8)
        regions = [(0, 0, 320, 320), (100, 100, 420, 420)]
        self._make_pre().process_regions(frame, regions)
        self.assertEqual(self.mock_cuda.cuMemcpy2DAsync.call_count, 1)

    def test_yuv_to_rgb_called_per_region(self):
        frame = np.zeros(1080 * 3 // 2 * 1920, dtype=np.uint8)
        regions = [(0, 0, 320, 320), (100, 100, 420, 420), (200, 200, 520, 520)]
        self._make_pre().process_regions(frame, regions)
        self.assertEqual(self.mock_npp.nppiYUVToRGB_8u_P3R3C4.call_count, 3)

    def test_resize_called_per_region(self):
        frame = np.zeros(1080 * 3 // 2 * 1920, dtype=np.uint8)
        regions = [(0, 0, 320, 320), (100, 100, 420, 420)]
        self._make_pre().process_regions(frame, regions)
        self.assertEqual(self.mock_npp.nppiResize_8u_C4R.call_count, 2)

    def test_normalize_called_per_region(self):
        frame = np.zeros(1080 * 3 // 2 * 1920, dtype=np.uint8)
        regions = [(0, 0, 320, 320), (100, 100, 420, 420)]
        self._make_pre().process_regions(frame, regions)
        self.assertEqual(self.mock_npp.nppiConvert_8u32f_C4R.call_count, 2)
        self.assertEqual(self.mock_npp.nppiDivC_32f_C4R.call_count, 2)


class TestNppFramePreprocessorErrors(_BaseTest):
    """Verify error handling raises NppError."""

    def test_cuda_unavailable_raises_npp_error(self):
        with patch("frigate.detectors.npp_frame_preprocessor.cuda", None):
            pre = self._make_pre()
            frame = np.zeros(1, dtype=np.uint8)
            with self.assertRaises(NppError):
                pre.process_regions(frame, [(0, 0, 320, 320)])

    def test_npp_unavailable_raises_npp_error(self):
        with patch("frigate.detectors.npp_frame_preprocessor.npp", None):
            pre = self._make_pre()
            frame = np.zeros(1, dtype=np.uint8)
            with self.assertRaises(NppError):
                pre.process_regions(frame, [(0, 0, 320, 320)])

    def test_cuda_upload_error_raises_npp_error(self):
        self.mock_cuda.cuMemcpy2DAsync.side_effect = RuntimeError("upload failed")
        pre = self._make_pre()
        frame = np.zeros(1080 * 3 // 2 * 1920, dtype=np.uint8)
        with self.assertRaises(NppError):
            pre.process_regions(frame, [(0, 0, 320, 320)])

    def test_yuv_to_rgb_error_raises_npp_error(self):
        self.mock_npp.nppiYUVToRGB_8u_P3R3C4.return_value = 99
        pre = self._make_pre()
        frame = np.zeros(1080 * 3 // 2 * 1920, dtype=np.uint8)
        with self.assertRaises(NppError):
            pre.process_regions(frame, [(0, 0, 320, 320)])

    def test_resize_error_raises_npp_error(self):
        self.mock_npp.nppiResize_8u_C4R.return_value = 99
        pre = self._make_pre()
        frame = np.zeros(1080 * 3 // 2 * 1920, dtype=np.uint8)
        with self.assertRaises(NppError):
            pre.process_regions(frame, [(0, 0, 320, 320)])

    def test_normalize_error_raises_npp_error(self):
        self.mock_npp.nppiConvert_8u32f_C4R.return_value = 99
        pre = self._make_pre()
        frame = np.zeros(1080 * 3 // 2 * 1920, dtype=np.uint8)
        with self.assertRaises(NppError):
            pre.process_regions(frame, [(0, 0, 320, 320)])


class TestNppFramePreprocessorTensorPointer(_BaseTest):
    """Verify the returned tensor pointer matches expectations."""

    def test_tensor_ptr_matches_preallocated_buffer(self):
        pre = self._make_pre()
        frame = np.zeros(1080 * 3 // 2 * 1920, dtype=np.uint8)
        result = pre.process_regions(frame, [(0, 0, 320, 320)])
        expected = self.bm.get_buffer("test:tensor")
        self.assertEqual(result, expected)

    def test_multiple_regions_still_returns_tensor_ptr(self):
        pre = self._make_pre()
        frame = np.zeros(1080 * 3 // 2 * 1920, dtype=np.uint8)
        result = pre.process_regions(frame, [(0, 0, 320, 320), (100, 100, 420, 420)])
        expected = self.bm.get_buffer("test:tensor")
        self.assertEqual(result, expected)
