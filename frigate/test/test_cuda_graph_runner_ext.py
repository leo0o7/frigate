"""Tests for CudaGraphRunner GPU-input extensions."""

import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from frigate.detectors.detection_runners import CudaGraphRunner


def _make_fake_ort_session():
    """Create a minimal mock ORT InferenceSession."""
    sess = MagicMock()

    # Mock input metadata
    inp = MagicMock()
    inp.name = "input"
    inp.shape = [1, 3, 320, 320]
    inp.type = "tensor(float)"
    sess.get_inputs.return_value = [inp]

    # Mock output metadata
    out = MagicMock()
    out.name = "output"
    out.shape = [1, 20, 6]
    out.type = "tensor(float)"
    sess.get_outputs.return_value = [out]

    # IOBinding
    io_binding = MagicMock()
    io_binding.copy_outputs_to_cpu.return_value = [
        np.zeros((1, 20, 6), dtype=np.float32)
    ]
    sess.io_binding.return_value = io_binding

    return sess, io_binding


class TestCudaGraphRunnerGpuInput(unittest.TestCase):
    """Verify bind_gpu_input / bind_gpu_output / replay / copy_results_to_cpu."""

    def setUp(self):
        sess, io = _make_fake_ort_session()
        self.sess = sess
        self.io = io
        self.runner = CudaGraphRunner(sess, cuda_device_id=0)

    def test_bind_gpu_input_stores_ptr(self):
        self.runner.bind_gpu_input(0xDEAD, 320 * 320 * 3 * 4)
        self.assertEqual(self.runner._gpu_input_ptr, 0xDEAD)
        self.assertTrue(self.runner._gpu_mode)

    def test_bind_gpu_output_stores_ptr(self):
        self.runner.bind_gpu_output(0xBEEF, 20 * 6 * 4)
        self.assertEqual(self.runner._gpu_output_ptr, 0xBEEF)

    def test_bind_gpu_input_calls_bind_input_with_ptr(self):
        self.runner.bind_gpu_input(0xDEAD, 320 * 320 * 3 * 4)
        self.io.bind_input.assert_called_once()

    def test_bind_gpu_output_calls_bind_output_with_ptr(self):
        self.runner.bind_gpu_output(0xBEEF, 20 * 6 * 4)
        self.io.bind_output.assert_called_once()

    def test_replay_calls_run_with_iobinding(self):
        self.runner.bind_gpu_input(0xDEAD, 320 * 320 * 3 * 4)
        self.runner.bind_gpu_output(0xBEEF, 20 * 6 * 4)
        self.runner.replay()
        self.sess.run_with_iobinding.assert_called_once()

    def test_copy_results_to_cpu_returns_numpy(self):
        self.runner.bind_gpu_input(0xDEAD, 320 * 320 * 3 * 4)
        self.runner.bind_gpu_output(0xBEEF, 20 * 6 * 4)
        self.runner.replay()
        result = self.runner.copy_results_to_cpu()
        self.assertIsInstance(result, list)
        self.assertIsInstance(result[0], np.ndarray)


class TestCudaGraphRunnerCpuPath(unittest.TestCase):
    """Verify existing CPU-input path is not broken."""

    def setUp(self):
        sess, io = _make_fake_ort_session()
        self.sess = sess
        self.io = io
        self.runner = CudaGraphRunner(sess, cuda_device_id=0)

    def test_gpu_mode_false_by_default(self):
        self.assertFalse(self.runner._gpu_mode)

    def test_cpu_run_first_call_sets_up_io_binding(self):
        with patch("onnxruntime.OrtValue.ortvalue_from_numpy") as mock_from_numpy:
            mock_from_numpy.return_value = MagicMock()
            self.runner.run({"input": np.zeros((1, 3, 320, 320), dtype=np.float32)})
        self.sess.run_with_iobinding.assert_called_once()


class TestCudaGraphRunnerGpuInputErrors(unittest.TestCase):
    """Verify error handling for GPU-path edge cases."""

    def setUp(self):
        sess, io = _make_fake_ort_session()
        self.sess = sess
        self.io = io
        self.runner = CudaGraphRunner(sess, cuda_device_id=0)

    def test_bind_gpu_input_with_zero_ptr_raises(self):
        with self.assertRaises(ValueError):
            self.runner.bind_gpu_input(0, 100)

    def test_bind_gpu_input_with_zero_size_raises(self):
        with self.assertRaises(ValueError):
            self.runner.bind_gpu_input(0xDEAD, 0)

    def test_replay_without_binding_raises(self):
        with self.assertRaises(RuntimeError):
            self.runner.replay()
