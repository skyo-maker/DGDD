"""Provider selection and failure paths that must also work without a GPU."""
import os
import unittest
from unittest.mock import Mock, patch

from rally3d import inference
from rally3d.inference import CPU, CUDA, Model


class InferenceTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, RALLY3D_DEVICE="auto"))
        self.ort = self.enterContext(patch.object(inference, "_runtime")).return_value
        self.ort.get_available_providers.return_value = [CUDA, CPU]
        self.enterContext(patch.object(inference.sys, "platform", "win32"))
        self.device = self.enterContext(patch.object(inference, "_windows_cuda_device",
                                                    return_value="NVIDIA"))
        inference._cuda_status.cache_clear()
        self.addCleanup(inference._cuda_status.cache_clear)

    def session(self, provider):
        session = Mock()
        session.get_inputs.return_value = [Mock()]
        session.get_inputs.return_value[0].name = "input"
        session.get_providers.return_value = [provider]
        session.run.return_value = ["prediction"]
        return session

    def test_cpu_does_not_probe_cuda(self):
        os.environ["RALLY3D_DEVICE"] = "cpu"
        self.assertEqual(inference.backend()[0], CPU)
        self.device.assert_not_called()
        self.ort.get_available_providers.return_value = [CPU]
        os.environ["RALLY3D_DEVICE"] = "auto"
        self.assertEqual(inference.backend()[0], CPU)
        self.device.assert_not_called()

    def test_broken_driver_does_not_count_as_gpu(self):
        self.device.side_effect = RuntimeError("cuInit 100")
        self.assertEqual(inference.backend(), (CPU, "cuInit 100"))
        os.environ["RALLY3D_DEVICE"] = "cuda"
        with self.assertRaisesRegex(RuntimeError, "cuInit 100"):
            Model("ball.onnx")
        self.ort.InferenceSession.assert_not_called()

    def test_cuda_first_and_pose_outputs_preserved(self):
        self.ort.InferenceSession.return_value = session = self.session(CUDA)
        outputs = ["Identity", "Identity_1", "Identity_4"]
        session.run.return_value = [1, 2, 3]
        model = Model("pose.onnx", outputs=outputs)
        providers = self.ort.InferenceSession.call_args.kwargs["providers"]
        self.assertEqual((providers[0][0], providers[1]), (CUDA, CPU))
        self.assertEqual(model("crop"), [1, 2, 3])
        session.run.assert_called_once_with(outputs, {"input": "crop"})
        self.assertEqual(model.provider, CUDA)

    def test_silent_session_downgrade_is_rejected_in_strict_mode(self):
        self.ort.InferenceSession.return_value = self.session(CPU)
        os.environ["RALLY3D_DEVICE"] = "cuda"
        with self.assertRaisesRegex(RuntimeError, "未能启用 CUDA"):
            Model("player.onnx")

    def test_forced_cuda_never_retries_a_failed_frame_on_cpu(self):
        os.environ["RALLY3D_DEVICE"] = "cuda"
        self.ort.InferenceSession.return_value = session = self.session(CUDA)
        session.run.side_effect = RuntimeError("driver lost")
        model = Model("ball.onnx")
        with self.assertRaisesRegex(RuntimeError, "driver lost"):
            model("frame")
        session.disable_fallback.assert_called_once()
        self.ort.InferenceSession.assert_called_once()

    def test_failed_session_creation_retries_on_cpu(self):
        self.ort.InferenceSession.side_effect = [OSError("missing DLL"), self.session(CPU)]
        model = Model("table.onnx")
        self.assertEqual(model.provider, CPU)
        self.assertEqual(self.ort.InferenceSession.call_args.kwargs["providers"], [CPU])
        self.assertEqual(model("image"), "prediction")

    def test_retry_same_frame_once_and_stay_on_cpu(self):
        gpu, cpu = self.session(CUDA), self.session(CPU)
        gpu.run.side_effect = RuntimeError("out of memory")
        self.ort.InferenceSession.side_effect = [gpu, cpu]
        model = Model("ball.onnx")
        self.assertEqual(model("frame"), "prediction")
        self.assertEqual(gpu.run.call_args, cpu.run.call_args)
        self.assertEqual(model.provider, CPU)
        cpu.run.side_effect = ValueError("bad input")
        with self.assertRaisesRegex(ValueError, "bad input"):
            model("bad")
        self.assertEqual(gpu.run.call_count, 1)
        self.assertEqual(self.ort.InferenceSession.call_count, 2)

    def test_gpu_check_excludes_copies(self):
        def node(op, provider):
            return {"cat": "Node", "args": {"op_name": op, "provider": provider}}
        trace = [node("MemcpyFromHost", CUDA), node("Conv", CPU), node("MemcpyToHost", CUDA)]
        self.assertEqual(inference._node_counts(trace), (0, 1))
        self.assertEqual(inference._node_counts(trace + [node("Conv", CUDA)]), (1, 2))
