"""Tests for DetectorCapabilities and get_capabilities()."""

import importlib
import unittest
from unittest.mock import patch

# Patch problematic imports before importing plugin modules
mock_onnxruntime = patch.dict(
    "sys.modules",
    {
        "onnxruntime": importlib.import_module("unittest.mock").Mock(),
        "openvino": importlib.import_module("unittest.mock").Mock(),
    },
)
mock_onnxruntime.start()

from frigate.config.camera.objects import (  # noqa: E402
    ObjectConfig,
    ObjectDetectorAssignment,
)
from frigate.detectors.detector_config import (  # noqa: E402
    BaseDetectorConfig,
    DetectorCapabilities,
    ModelTypeEnum,
)
from frigate.detectors.plugins.cpu_tfl import (  # noqa: E402
    CpuDetectorConfig,
)
from frigate.detectors.plugins.edgetpu_tfl import (  # noqa: E402
    EdgeTpuDetectorConfig,
)
from frigate.detectors.plugins.memryx import (  # noqa: E402
    MemryXDetectorConfig,
)
from frigate.detectors.plugins.onnx import (  # noqa: E402
    ONNXDetectorConfig,
)
from frigate.detectors.plugins.openvino import (  # noqa: E402
    OvDetectorConfig,
)
from frigate.detectors.plugins.rknn import (  # noqa: E402
    RknnDetectorConfig,
)
from frigate.detectors.plugins.tensorrt import (  # noqa: E402
    TensorRTDetectorConfig,
)

# Clean up mock so other tests aren't affected
mock_onnxruntime.stop()


class TestDetectorCapabilitiesDataclass(unittest.TestCase):
    """DetectorCapabilities dataclass has all required fields."""

    def test_all_fields_present(self):
        caps = DetectorCapabilities(
            supported_model_types=[ModelTypeEnum.ssd],
            supported_precisions=["int8"],
            max_input_width=320,
            max_input_height=320,
            typical_watts=2.0,
            wake_latency_ms=0,
            supports_async=False,
        )
        self.assertEqual(caps.supported_model_types, [ModelTypeEnum.ssd])
        self.assertEqual(caps.supported_precisions, ["int8"])
        self.assertEqual(caps.max_input_width, 320)
        self.assertEqual(caps.max_input_height, 320)
        self.assertEqual(caps.typical_watts, 2.0)
        self.assertEqual(caps.wake_latency_ms, 0)
        self.assertFalse(caps.supports_async)

    def test_default_base_config(self):
        caps = BaseDetectorConfig.get_capabilities()
        self.assertIsInstance(caps, DetectorCapabilities)
        self.assertEqual(caps.typical_watts, 0.0)


class TestCpuDetectorCapabilities(unittest.TestCase):
    """CpuDetectorConfig returns correct capabilities."""

    def test_get_capabilities(self):
        caps = CpuDetectorConfig.get_capabilities()
        self.assertIn(ModelTypeEnum.ssd, caps.supported_model_types)
        self.assertIn(ModelTypeEnum.yologeneric, caps.supported_model_types)
        self.assertIn("int8", caps.supported_precisions)
        self.assertIn("float32", caps.supported_precisions)
        self.assertEqual(caps.typical_watts, 15.0)
        self.assertEqual(caps.wake_latency_ms, 0)
        self.assertFalse(caps.supports_async)


class TestEdgeTpuDetectorCapabilities(unittest.TestCase):
    """EdgeTpuDetectorConfig returns correct capabilities."""

    def test_get_capabilities(self):
        caps = EdgeTpuDetectorConfig.get_capabilities()
        self.assertIn(ModelTypeEnum.ssd, caps.supported_model_types)
        self.assertIn(ModelTypeEnum.yologeneric, caps.supported_model_types)
        self.assertEqual(caps.supported_precisions, ["int8"])
        self.assertEqual(caps.max_input_width, 320)
        self.assertEqual(caps.max_input_height, 320)
        self.assertEqual(caps.typical_watts, 2.0)
        self.assertEqual(caps.wake_latency_ms, 0)
        self.assertFalse(caps.supports_async)


class TestOnnxDetectorCapabilities(unittest.TestCase):
    """ONNXDetectorConfig returns correct capabilities."""

    def test_get_capabilities(self):
        caps = ONNXDetectorConfig.get_capabilities()
        self.assertIn(ModelTypeEnum.ssd, caps.supported_model_types)
        self.assertIn(ModelTypeEnum.rfdetr, caps.supported_model_types)
        self.assertIn(ModelTypeEnum.dfine, caps.supported_model_types)
        self.assertIn("float16", caps.supported_precisions)
        self.assertIn("float32", caps.supported_precisions)
        self.assertEqual(caps.typical_watts, 150.0)
        self.assertEqual(caps.wake_latency_ms, 2000)
        self.assertFalse(caps.supports_async)


class TestOpenVinoDetectorCapabilities(unittest.TestCase):
    """OvDetectorConfig returns correct capabilities."""

    def test_get_capabilities(self):
        caps = OvDetectorConfig.get_capabilities()
        self.assertIn(ModelTypeEnum.dfine, caps.supported_model_types)
        self.assertIn(ModelTypeEnum.ssd, caps.supported_model_types)
        self.assertIn(ModelTypeEnum.yologeneric, caps.supported_model_types)
        self.assertEqual(len(caps.supported_model_types), 6)
        self.assertEqual(caps.typical_watts, 15.0)
        self.assertEqual(caps.wake_latency_ms, 0)


class TestTensorRtDetectorCapabilities(unittest.TestCase):
    """TensorRTDetectorConfig returns correct capabilities."""

    def test_get_capabilities(self):
        caps = TensorRTDetectorConfig.get_capabilities()
        self.assertEqual(caps.supported_model_types, [ModelTypeEnum.yologeneric])
        self.assertEqual(caps.typical_watts, 100.0)
        self.assertEqual(caps.wake_latency_ms, 500)


class TestRknnDetectorCapabilities(unittest.TestCase):
    """RknnDetectorConfig returns correct capabilities."""

    def test_get_capabilities(self):
        caps = RknnDetectorConfig.get_capabilities()
        self.assertIn(ModelTypeEnum.yologeneric, caps.supported_model_types)
        self.assertIn(ModelTypeEnum.yolonas, caps.supported_model_types)
        self.assertIn(ModelTypeEnum.yolox, caps.supported_model_types)
        self.assertEqual(caps.typical_watts, 5.0)
        self.assertEqual(caps.wake_latency_ms, 0)


class TestMemryXDetectorCapabilities(unittest.TestCase):
    """MemryXDetectorConfig returns correct capabilities."""

    def test_get_capabilities(self):
        caps = MemryXDetectorConfig.get_capabilities()
        self.assertIn(ModelTypeEnum.ssd, caps.supported_model_types)
        self.assertIn(ModelTypeEnum.yolonas, caps.supported_model_types)
        self.assertIn(ModelTypeEnum.yologeneric, caps.supported_model_types)
        self.assertIn(ModelTypeEnum.yolox, caps.supported_model_types)
        self.assertEqual(caps.typical_watts, 8.0)
        self.assertEqual(caps.wake_latency_ms, 0)
        self.assertTrue(caps.supports_async)


class TestAllPluginsProvideCapabilities(unittest.TestCase):
    """Every BaseDetectorConfig subclass provides capabilities."""

    def test_all_plugins_have_non_empty_capabilities(self):
        for cls in BaseDetectorConfig.__subclasses__():
            caps = cls.get_capabilities()
            self.assertIsInstance(caps, DetectorCapabilities)
            self.assertGreater(len(caps.supported_model_types), 0)
            self.assertGreater(len(caps.supported_precisions), 0)
            self.assertGreater(caps.max_input_width, 0)
            self.assertGreater(caps.max_input_height, 0)


class TestObjectDetectorAssignment(unittest.TestCase):
    """ObjectDetectorAssignment model works correctly."""

    def test_defaults(self):
        a = ObjectDetectorAssignment()
        self.assertEqual(a.primary, "")
        self.assertIsNone(a.secondary)
        self.assertIsNone(a.secondary_trigger)
        self.assertEqual(a.secondary_threshold, 0.5)

    def test_with_values(self):
        a = ObjectDetectorAssignment(
            primary="coral",
            secondary="gpu",
            secondary_trigger="low_confidence",
            secondary_threshold=0.3,
        )
        self.assertEqual(a.primary, "coral")
        self.assertEqual(a.secondary, "gpu")
        self.assertEqual(a.secondary_trigger, "low_confidence")
        self.assertEqual(a.secondary_threshold, 0.3)


class TestObjectConfigDetectorFields(unittest.TestCase):
    """ObjectConfig detector routing fields work correctly."""

    def test_defaults(self):
        c = ObjectConfig()
        self.assertEqual(c.detector, "")
        self.assertEqual(c.object_detectors, {})

    def test_with_detector(self):
        c = ObjectConfig(detector="coral")
        self.assertEqual(c.detector, "coral")

    def test_with_object_detectors(self):
        c = ObjectConfig(
            detector="coral",
            object_detectors={
                "person": ObjectDetectorAssignment(primary="coral"),
                "package": ObjectDetectorAssignment(
                    primary="gpu", secondary_trigger="always"
                ),
            },
        )
        self.assertEqual(c.detector, "coral")
        self.assertEqual(c.object_detectors["person"].primary, "coral")
        self.assertEqual(c.object_detectors["package"].primary, "gpu")
        self.assertEqual(c.object_detectors["package"].secondary_trigger, "always")
