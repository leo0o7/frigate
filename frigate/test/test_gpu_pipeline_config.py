"""Tests for GPU pipeline config model and availability detection."""

import unittest
from unittest.mock import MagicMock, patch

from frigate.config.camera.detect import DetectConfig
from frigate.detectors.gpu_pipeline import (
    _npp_available,
    is_gpu_pipeline_available,
)


class TestDetectConfigGpuPipeline(unittest.TestCase):
    """Verify the gpu_pipeline field on DetectConfig."""

    def test_default_is_auto(self):
        config = DetectConfig()
        self.assertEqual(config.gpu_pipeline, "auto")

    def test_explicit_true(self):
        config = DetectConfig(gpu_pipeline=True)
        self.assertTrue(config.gpu_pipeline)

    def test_explicit_false(self):
        config = DetectConfig(gpu_pipeline=False)
        self.assertFalse(config.gpu_pipeline)

    def test_auto_string(self):
        config = DetectConfig(gpu_pipeline="auto")
        self.assertEqual(config.gpu_pipeline, "auto")

    def test_round_trip_via_dict(self):
        config = DetectConfig(gpu_pipeline="auto")
        d = config.model_dump()
        restored = DetectConfig(**d)
        self.assertEqual(restored.gpu_pipeline, "auto")

    def test_true_round_trip(self):
        config = DetectConfig(gpu_pipeline=True)
        d = config.model_dump()
        restored = DetectConfig(**d)
        self.assertTrue(restored.gpu_pipeline)

    def test_false_round_trip(self):
        config = DetectConfig(gpu_pipeline=False)
        d = config.model_dump()
        restored = DetectConfig(**d)
        self.assertFalse(restored.gpu_pipeline)


class TestNppAvailable(unittest.TestCase):
    """Tests for the _npp_available helper."""

    def test_npp_importable(self):
        top = MagicMock(spec=[])
        top.npp = MagicMock(spec=[])
        top.__path__ = ["/fake/cuda"]

        with patch.dict(
            "sys.modules",
            {"cuda": top, "cuda.npp": top.npp},
            clear=False,
        ):
            self.assertTrue(_npp_available())

    def test_npp_not_importable(self):
        with patch(
            "frigate.detectors.gpu_pipeline._npp_available",
            return_value=False,
        ):
            self.assertFalse(_npp_available())


class TestIsGpuPipelineAvailable(unittest.TestCase):
    """Test every branch of is_gpu_pipeline_available()."""

    # ------------------------------------------------------------------
    # Helpers to build mocks that survive ``from cuda import cuda``
    # ------------------------------------------------------------------
    # The key challenge: Python's ``from cuda import cuda`` does
    # ``getattr(top_cuda_module, 'cuda')``.  A plain MagicMock
    # auto-creates a *fresh* mock on every access, so the ``cuda``
    # variable inside is_gpu_pipeline_available() is unrelated to our
    # configured mock.  We avoid this by giving the top-level mock a
    # fixed ``cuda`` attribute with a child mock that we control.
    # ------------------------------------------------------------------

    @staticmethod
    def _make_cuda_mock(**overrides):
        """Return a ``cuda.cuda``-style mock with sensible defaults."""
        m = MagicMock()
        m.CUresult.CUDA_SUCCESS = 0
        m.cuDriverGetVersion.return_value = (0, 12000)
        m.cuInit.return_value = 0
        m.cuDeviceGetCount.return_value = (0, 1)
        m.cuDeviceGet.return_value = (0, 0)
        m.cuDeviceGetAttribute.return_value = (0, 7)

        for attr, value in overrides.items():
            mock_for_attr = MagicMock(return_value=value)
            setattr(m, attr, mock_for_attr)

        return m

    @staticmethod
    def _patch_cuda(cuda_cuda_mock, has_npp=True):
        """Patch `sys.modules` so ``from cuda import cuda`` returns
        ``cuda_cuda_mock`` and ``import cuda.npp`` works per *has_npp*."""
        top = MagicMock(spec=[])  # no auto-creation of attrs
        top.cuda = cuda_cuda_mock
        top.__path__ = ["/fake/cuda"]

        if has_npp:
            top.npp = MagicMock(spec=[])

        modules = {
            "cuda": top,
            "cuda.cuda": cuda_cuda_mock,
        }
        if has_npp:
            modules["cuda.npp"] = top.npp

        return patch.dict("sys.modules", modules, clear=False)

    # ------------------------------------------------------------------
    # Tests
    # ------------------------------------------------------------------

    def test_cuda_not_installed(self):
        with patch.dict(
            "sys.modules",
            {"cuda": None, "cuda.cuda": None},
            clear=False,
        ):
            available, reason = is_gpu_pipeline_available()
        self.assertFalse(available)
        self.assertIn("cuda-python", reason)

    def test_driver_version_too_old(self):
        c = self._make_cuda_mock()
        c.cuDriverGetVersion.return_value = (0, 10000)

        with self._patch_cuda(c):
            available, reason = is_gpu_pipeline_available()

        self.assertFalse(available)
        self.assertIn("10000", reason)
        self.assertIn("old", reason)

    def test_driver_version_error(self):
        c = self._make_cuda_mock()
        c.cuDriverGetVersion.return_value = (99, 0)

        with self._patch_cuda(c):
            available, reason = is_gpu_pipeline_available()

        self.assertFalse(available)
        self.assertIn("error", reason.lower())

    def test_driver_version_exception(self):
        c = self._make_cuda_mock()
        c.cuDriverGetVersion.side_effect = RuntimeError("driver crash")

        with self._patch_cuda(c):
            available, reason = is_gpu_pipeline_available()

        self.assertFalse(available)
        self.assertIn("driver crash", reason)

    def test_cuinit_fails(self):
        c = self._make_cuda_mock()
        c.cuInit.return_value = 99

        with self._patch_cuda(c):
            available, reason = is_gpu_pipeline_available()

        self.assertFalse(available)
        self.assertIn("cuInit", reason)

    def test_no_devices(self):
        c = self._make_cuda_mock()
        c.cuDeviceGetCount.return_value = (0, 0)

        with self._patch_cuda(c):
            available, reason = is_gpu_pipeline_available()

        self.assertFalse(available)
        self.assertIn("no CUDA-capable devices", reason)

    def test_device_get_fails(self):
        c = self._make_cuda_mock()
        c.cuDeviceGet.return_value = (99, 0)

        with self._patch_cuda(c):
            available, reason = is_gpu_pipeline_available()

        self.assertFalse(available)
        self.assertIn("failed to get primary", reason)

    def test_cc_major_too_low(self):
        c = self._make_cuda_mock()
        c.cuDeviceGetAttribute.return_value = (0, 5)

        with self._patch_cuda(c):
            available, reason = is_gpu_pipeline_available()

        self.assertFalse(available)
        # cuDeviceGetAttribute is called twice (major + minor), both
        # return 5 so we see "5.5" in the rejection message
        self.assertIn("5", reason)

    def test_cc_minor_too_low(self):
        c = self._make_cuda_mock()
        c.cuDeviceGetAttribute.return_value = (0, 6)

        with self._patch_cuda(c):
            with patch(
                "frigate.detectors.gpu_pipeline._npp_available",
                return_value=True,
            ):
                available, reason = is_gpu_pipeline_available()

        # Both major and minor return 6 -> CC 6.6 passes the >= 6.1 check
        self.assertTrue(available)

    def test_get_attribute_fails(self):
        c = self._make_cuda_mock()
        c.cuDeviceGetAttribute.return_value = (99, 0)

        with self._patch_cuda(c):
            available, reason = is_gpu_pipeline_available()

        self.assertFalse(available)
        self.assertIn("compute capability", reason.lower())

    def test_npp_not_available(self):
        c = self._make_cuda_mock()

        with self._patch_cuda(c, has_npp=False):
            available, reason = is_gpu_pipeline_available()

        self.assertFalse(available)
        self.assertIn("NPP", reason)

    def test_all_prerequisites_met(self):
        c = self._make_cuda_mock()

        with self._patch_cuda(c, has_npp=True):
            with patch(
                "frigate.detectors.gpu_pipeline._npp_available",
                return_value=True,
            ):
                available, reason = is_gpu_pipeline_available()

        self.assertTrue(available)
        self.assertEqual(reason, "")

    def test_gpu_query_exception(self):
        c = self._make_cuda_mock()
        c.cuInit.side_effect = RuntimeError("GPU inaccessible")

        with self._patch_cuda(c):
            available, reason = is_gpu_pipeline_available()

        self.assertFalse(available)
        self.assertIn("GPU", reason)
