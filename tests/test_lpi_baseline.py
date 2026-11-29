"""R50 baseline architecture and post-load initialization provenance regressions."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
from detectron2.config import get_cfg
from detectron2.modeling import build_model
from diffusiondet import add_diffusiondet_config, add_mobilenetv4_config
from tools.lpi_common import ROOT, experiment, sha256, write_json
from tools.lpi_diffusion_train import InitializationProvenanceMixin, initialization_record
from tools import lpi_train, lpi_evaluate


def baseline_cfg():
    cfg = get_cfg()
    add_diffusiondet_config(cfg)
    add_mobilenetv4_config(cfg)
    cfg.merge_from_file(str(ROOT / 'configs/experiments/lpi/lpi-000.yaml'))
    cfg.MODEL.DEVICE = 'cpu'
    return cfg


class NativeLoader:
    def resume_or_load(self, resume=True):
        if self.fail:
            raise OSError('initial weights unavailable')
        with torch.no_grad():
            self.model.backbone.weight.fill_(7 if resume else 3)


class RecordingLoader(InitializationProvenanceMixin, NativeLoader):
    def __init__(self, cfg):
        self.cfg = cfg
        self.model = nn.Module()
        self.model.backbone = nn.Linear(2, 2, bias=False)
        self.fail = False


class LpiBaselineTests(unittest.TestCase):
    def test_original_r50_architecture_and_parameter_count(self):
        model = build_model(baseline_cfg())
        self.assertEqual(sum(p.numel() for p in model.parameters()), 110557686)
        self.assertEqual(len(model.head.head_series), 6)
        self.assertEqual(model.head.head_sharing, 'none')
        self.assertEqual(len({id(h.inst_interact) for h in model.head.head_series}), 6)
        self.assertEqual({v.channels for v in model.backbone.output_shape().values()}, {256})
        self.assertFalse(any(p.requires_grad for p in model.backbone.bottom_up.stem.parameters()))
        self.assertFalse(any(p.requires_grad for p in model.backbone.bottom_up.res2.parameters()))

    def test_records_loaded_weights_and_preserves_initialization_on_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = baseline_cfg()
            cfg.OUTPUT_DIR = tmp
            source = Path(tmp) / 'initial.pth'
            source.write_bytes(b'initial checkpoint fixture')
            cfg.MODEL.WEIGHTS = str(source)
            trainer = RecordingLoader(cfg)
            before = initialization_record(cfg, trainer.model)
            trainer.resume_or_load(resume=False)
            path = Path(tmp) / 'lpi_initialization.json'
            original = path.read_bytes()
            record = json.loads(original)
            self.assertEqual(record['backbone'], 'resnet50')
            self.assertTrue(record['pretrained'])
            self.assertEqual(record['initial_weights_sha256'], sha256(source))
            self.assertEqual(record['effective_backbone_state_sha256'], initialization_record(cfg, trainer.model)['effective_backbone_state_sha256'])
            self.assertNotEqual(record['effective_backbone_state_sha256'], before['effective_backbone_state_sha256'])
            self.assertNotEqual(record['effective_parameter_state_sha256'], before['effective_parameter_state_sha256'])
            trainer.resume_or_load(resume=True)
            self.assertEqual(path.read_bytes(), original)
            path.unlink()
            trainer.resume_or_load(resume=True)
            self.assertFalse(path.exists())

    def test_failed_initialization_never_records_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = baseline_cfg()
            cfg.OUTPUT_DIR = tmp
            trainer = RecordingLoader(cfg)
            trainer.fail = True
            with self.assertRaisesRegex(OSError, 'unavailable'):
                trainer.resume_or_load(resume=False)
            self.assertFalse((Path(tmp) / 'lpi_initialization.json').exists())

    def test_timm_initialization_keeps_real_backbone_identity(self):
        cfg = baseline_cfg()
        cfg.merge_from_file(str(ROOT / 'configs/experiments/lpi/lpi-001.yaml'))
        record = initialization_record(cfg, RecordingLoader(cfg).model)
        self.assertEqual(record['backbone'], 'repvit_m0_9.dist_450e_in1k')
        self.assertTrue(record['pretrained'])
        self.assertEqual(record['initial_weights'], '')

    def test_training_and_evaluation_route_baseline_to_difdet(self):
        _, _, run, weight = experiment('lpi-000')
        self.assertEqual(weight, run / 'model_best.pth')
        self.assertTrue(run.name.startswith('lpi-000__r50-'))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(lpi_train, 'ROOT', root), patch('sys.argv', ['lpi_train.py', 'lpi-000']), patch.object(lpi_train, 'git_state', return_value={'status': ''}), patch.object(lpi_train.subprocess, 'run'), patch.object(lpi_train, 'run_python') as run_python:
                lpi_train.main()
                run_python.assert_called_once_with('Difdet', 'tools/lpi_train.py', 'lpi-000', '--worker')
            weight = root / 'model_best.pth'
            weight.write_bytes(b'checkpoint')
            with patch.object(lpi_evaluate, 'ROOT', root), patch('sys.argv', ['lpi_evaluate.py', 'lpi-000']), patch.object(lpi_evaluate, 'experiment', return_value=(root/'config.yaml', {}, root, weight)), patch.object(lpi_evaluate, 'run_python') as run_python:
                lpi_evaluate.main()
                calls = [c.args for c in run_python.call_args_list]
                self.assertTrue(all(c[0] == 'Difdet' for c in calls))
                self.assertIn('val', calls[0])
                self.assertEqual(calls[1][2], 'calibrate')
                self.assertIn('test', calls[2])

    def test_completed_baseline_cannot_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            write_json(run/'lpi_preflight.json', {'config_sha256': lpi_train.digest({}), 'data': {}})
            write_json(run/'experiment_manifest.json', {'status': 'completed'})
            with patch.object(lpi_train, 'experiment', return_value=(run/'config.yaml', {}, run, run/'model_best.pth')), patch.object(lpi_train, 'check_environment', return_value={}), patch.object(lpi_train, 'check_dataset', return_value={}):
                with self.assertRaisesRegex(ValueError, '已完成实验不能恢复'):
                    lpi_train.worker('lpi-000', resume=True)


if __name__ == '__main__':
    unittest.main()
