"""Geometry, integration and checkpoint regressions for box-space Flow Matching."""

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from detectron2.config import get_cfg
from detectron2.modeling import build_model
from detectron2.structures import Boxes, Instances

from diffusiondet import add_diffusiondet_config, add_mobilenetv4_config
from diffusiondet.detector import DiffusionDet
from diffusiondet.util.box_ops import box_cxcywh_to_xyxy


def model_config(transport):
    cfg = get_cfg()
    add_diffusiondet_config(cfg)
    add_mobilenetv4_config(cfg)
    root = Path(__file__).resolve().parents[1]
    cfg.merge_from_file(str(root / "configs/experiments/lpi/lpi-002.yaml"))
    cfg.MODEL.DEVICE = "cpu"
    cfg.MODEL.TIMM.PRETRAINED = False
    sampler = cfg.MODEL.DiffusionDet
    sampler.NUM_PROPOSALS = 8
    sampler.TRANSPORT = transport
    if transport == "flow_matching":
        sampler.BOX_RENEWAL = False
        sampler.ENSEMBLE_MODE = "final_only"
    return cfg


def sampler(steps=1):
    model = DiffusionDet.__new__(DiffusionDet)
    nn.Module.__init__(model)
    model.device = torch.device("cpu")
    model.num_proposals = 2
    model.num_timesteps = 1000
    model.sampling_timesteps = steps
    model.scale = 2.0
    model.transport = "flow_matching"
    model.flow_t0_prob = 0.0
    model.flow_endpoint_loss_weight = 0.0
    return model


def pixel_boxes_from_state(state, images_whwh):
    return box_cxcywh_to_xyxy((state / 2.0 + 1.0) / 2.0) * images_whwh[:, None, :]


class FlowMatchingTests(unittest.TestCase):
    def test_training_interpolates_gaussian_and_box_endpoints(self):
        model = sampler()
        gt = torch.tensor([[0.5, 0.75, 0.25, 0.125], [0.25, 0.5, 0.5, 0.75]])
        source = torch.tensor([[1.5, -0.5, 0.25, 0.5], [0.5, 0.0, -0.75, 1.0]])
        for uniform_time, t0_prob, expected_time in ((0.25, 0.0, 0.25), (0.08, 0.1, 0.0), (0.55, 0.1, 0.5)):
            with self.subTest(uniform_time=uniform_time, t0_prob=t0_prob):
                model.flow_t0_prob = t0_prob
                with patch("torch.rand", return_value=torch.tensor([uniform_time])), patch(
                    "torch.randn", return_value=source
                ) as gaussian:
                    boxes, sampled_source, time, endpoints = model.prepare_flow_concat(gt)
                gaussian.assert_called_once_with(2, 4, device=model.device)
                torch.testing.assert_close(sampled_source, source)
                torch.testing.assert_close(endpoints, (gt * 2.0 - 1.0) * 2.0)
                torch.testing.assert_close(time, torch.tensor([(1 - expected_time) * 999]))
                state = (1 - expected_time) * source + expected_time * endpoints
                expected_boxes = box_cxcywh_to_xyxy((state / 2.0 + 1.0) / 2.0)
                torch.testing.assert_close(boxes, expected_boxes)

    def test_oracle_states_and_final_box_output(self):
        whwh = torch.tensor([[32.0, 48.0, 32.0, 48.0]])
        source = torch.tensor([[[2.5, -0.5, 1.0, 1.5], [0.0, 0.25, 0.5, 1.75]]])
        endpoint = torch.tensor([[[0.25, 0.5, 1.0, 1.0], [0.0, -0.25, 0.5, 0.5]]])
        for steps in (1, 2, 3, 8):
            with self.subTest(steps=steps):
                model = sampler(steps)
                calls = []

                def head(features, images_whwh, state, time):
                    calls.append((state.clone(), time.clone()))
                    boxes = pixel_boxes_from_state(endpoint, images_whwh)
                    return torch.full((1, 1, 2, 1), len(calls), dtype=torch.float), boxes[None]

                def inference(logits, boxes, sizes):
                    return logits, boxes, sizes

                model._head_from_state = head
                model.inference = inference
                with patch("torch.randn", return_value=source) as gaussian:
                    logits, boxes, _ = model.flow_sample(
                        [{}], [], whwh, SimpleNamespace(image_sizes=[(48, 32)]), do_postprocess=False
                    )
                gaussian.assert_called_once_with((1, 2, 4), device=model.device)
                self.assertEqual(len(calls), steps)
                for step, (state, time) in enumerate(calls):
                    fraction = step / steps
                    torch.testing.assert_close(state, (1 - fraction) * source + fraction * endpoint)
                    torch.testing.assert_close(time, torch.tensor([(1 - fraction) * 999]))
                    self.assertTrue(torch.isfinite(state).all())
                torch.testing.assert_close(boxes, pixel_boxes_from_state(endpoint, whwh))
                self.assertTrue(torch.all(logits == steps))

    def test_multistep_reconstructs_velocity_from_current_state(self):
        model = sampler(3)
        whwh = torch.full((1, 4), 32.0)
        source = torch.zeros(1, 2, 4)
        states = []

        def head(features, images_whwh, state, time):
            states.append(state.clone())
            endpoint = (torch.ones_like(state) if len(states) == 1 else torch.full_like(state, -0.5))
            return torch.zeros((1, 1, 2, 1)), pixel_boxes_from_state(endpoint, images_whwh)[None]

        model._head_from_state = head
        model.inference = lambda logits, boxes, sizes: boxes
        with patch("torch.randn", return_value=source):
            model.flow_sample([{}], [], whwh, SimpleNamespace(image_sizes=[(32, 32)]), do_postprocess=False)
        torch.testing.assert_close(states[1], torch.full_like(source, 1 / 3))
        # 第二次的端点预测改变，按当前状态更新会偏离源点锚定的步进结果。
        torch.testing.assert_close(states[2], torch.full_like(source, -1 / 12))

    def test_endpoint_supervision_only_uses_real_paired_slots(self):
        model = sampler()
        model.flow_endpoint_loss_weight = 0.1

        def instances(coords):
            result = Instances((32, 48))
            result.gt_boxes = Boxes(torch.tensor(coords, dtype=torch.float).reshape(-1, 4))
            result.gt_classes = torch.zeros(len(coords), dtype=torch.long)
            return result

        real = instances([[4.0, 8.0, 12.0, 16.0]])
        noise = instances([])
        targets, boxes, _, time = model.prepare_targets([real, noise])
        self.assertEqual(boxes.shape, (2, 2, 4))
        self.assertEqual(time.shape, (2, 1))
        self.assertEqual(targets[1]["labels"].numel(), 0)
        states = torch.stack([target["flow_endpoint"] for target in targets])
        states[0, 0] += 0.5
        states[0, 1] += 5.0
        states[1] += 6.0
        whwh = torch.tensor([[48.0, 32.0, 48.0, 32.0]]).repeat(2, 1)
        pixels = pixel_boxes_from_state(states, whwh).requires_grad_()
        loss = model._flow_endpoint_loss(pixels, targets, whwh)
        torch.testing.assert_close(loss, torch.tensor(0.25))
        loss.backward()
        self.assertGreater(float(pixels.grad[0, 0].abs().sum()), 0.0)
        self.assertEqual(float(pixels.grad[0, 1].abs().sum()), 0.0)
        self.assertEqual(float(pixels.grad[1].abs().sum()), 0.0)
        self.assertEqual(model._flow_endpoint_loss(pixels[1:], targets[1:], whwh[1:]).item(), 0.0)

    def test_one_step_same_parameters_and_rng_match_original_diffusion(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(2)
        ddpm = build_model(model_config("diffusion")).eval()
        flow = build_model(model_config("flow_matching")).eval()
        with self.assertRaisesRegex(RuntimeError, "Unexpected key"):
            flow.load_state_dict(ddpm.state_dict())
        self.assertEqual(set(dict(ddpm.named_parameters())), set(dict(flow.named_parameters())))
        flow.backbone.load_state_dict(ddpm.backbone.state_dict())
        flow.head.load_state_dict(ddpm.head.state_dict())
        self.assertNotIn("betas", flow.state_dict())
        item = {"image": torch.linspace(0, 255, 3 * 64 * 96).reshape(3, 64, 96)}
        ddpm_calls = []
        flow_calls = []

        def record(calls):
            return lambda _, __, output: calls.append(tuple(t.detach().clone() for t in output))

        with ddpm.head.register_forward_hook(record(ddpm_calls)), flow.head.register_forward_hook(record(flow_calls)):
            torch.manual_seed(40244023)
            ordinary = ddpm([item])[0]["instances"]
            ordinary_rng = torch.get_rng_state()
            torch.manual_seed(40244023)
            transported = flow([item])[0]["instances"]
        self.assertEqual(len(ddpm_calls), 1)
        self.assertEqual(len(flow_calls), 1)
        for before, after in zip(ddpm_calls[0], flow_calls[0]):
            torch.testing.assert_close(before, after, rtol=0, atol=0)
        torch.testing.assert_close(ordinary.pred_boxes.tensor, transported.pred_boxes.tensor, rtol=0, atol=0)
        torch.testing.assert_close(ordinary.scores, transported.scores, rtol=0, atol=0)
        torch.testing.assert_close(ordinary.pred_classes, transported.pred_classes)
        torch.testing.assert_close(ordinary_rng, torch.get_rng_state())


if __name__ == "__main__":
    unittest.main()
