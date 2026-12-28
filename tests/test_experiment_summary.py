"""索引只读汇总、历史保留、固定主批次与原子失败保护。"""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import warnings
import yaml

from tools import summarize_experiments as summary


class SummaryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.config = self.root / 'configs/experiments/lpi/lpi-003.yaml'
        self.config.parent.mkdir(parents=True)
        self.config.write_text(yaml.safe_dump({'EXPERIMENT': {'ID': 'lpi-003', 'NAME': 'repvit-seed3', 'DATASET': 'lpi'}, 'SEED': 3, 'SOLVER': {'MAX_ITER': 20, 'IMS_PER_BATCH': 2}}))

    def run_dir(self):
        path = self.root / 'runs/lpi/lpi-003__repvit-seed3'
        path.mkdir(parents=True)
        (path / 'config.yaml').write_text(self.config.read_text())
        (path / 'experiment_manifest.json').write_text(json.dumps({'experiment': {'id': 'lpi-003', 'dataset': 'lpi'}, 'status': 'completed', 'execution': {'git': {'commit': 'abc', 'dirty': True, 'status': ['M model.py']}}}))
        (path / 'metrics.json').write_text(json.dumps({'bbox/AP': 80, 'bbox/APs': -1, 'iteration': 19}) + '\n')
        return path

    def test_missing_run_preserves_observation_and_status(self):
        run = self.run_dir()
        data = summary.refresh(self.root)
        entry = data['experiments'][0]
        self.assertEqual(entry['metrics']['native_val']['final']['AP'], .8)
        self.assertIsNone(entry['metrics']['native_val']['final']['APs'])
        self.assertEqual(entry['workspace_status'], ['M model.py'])
        run.rename(run.with_name('archived'))
        new = summary.refresh(self.root)['experiments'][0]
        self.assertEqual(new['status'], 'completed')
        self.assertEqual(new['metrics'], entry['metrics'])
        self.assertEqual(new['evidence']['availability'], 'partial')
        self.assertFalse(new['evidence']['run_dir_exists'])
        run.with_name('archived').rename(run)
        restored = summary.refresh(self.root)['experiments'][0]
        self.assertTrue(restored['evidence']['run_dir_exists'])
        self.assertEqual(restored['evidence']['availability'], 'available')

    def test_new_experiment_reuses_parameter_evidence_and_rejects_conflict(self):
        run = self.run_dir()
        (run / 'lpi_initialization.json').write_text(json.dumps({'parameter_count': 123}))
        data = summary.refresh(self.root)
        self.assertEqual(data['experiments'][0]['parameters']['count'], 123)
        bundle = run / 'evaluations/new/test/manifest.json'
        bundle.parent.mkdir(parents=True)
        bundle.write_text(json.dumps({'status': 'completed', 'parameter_count_before_inference_fusion': 123}))
        self.assertEqual(summary.refresh(self.root)['experiments'][0]['parameters']['count'], 123)
        before = (self.root / 'summary.json').read_bytes()
        bundle.write_text(json.dumps({'status': 'completed', 'parameter_count_before_inference_fusion': 124}))
        with warnings.catch_warnings(record=True):
            self.assertFalse(summary.safe_refresh(self.root))
        self.assertEqual((self.root / 'summary.json').read_bytes(), before)

    def test_duplicate_config_or_run_rejected(self):
        (self.config.parent / 'duplicate.yaml').write_text(self.config.read_text())
        with self.assertRaisesRegex(ValueError, '重复实验配置'):
            summary.collect(self.root)
        (self.config.parent / 'duplicate.yaml').unlink()
        self.run_dir()
        (self.root / 'runs/lpi/lpi-003__another').mkdir()
        with self.assertRaisesRegex(ValueError, '重复运行'):
            summary.collect(self.root)

    def test_failed_refresh_leaves_original_bytes_and_status(self):
        self.run_dir()
        original = summary.refresh(self.root)
        before = (self.root / 'summary.json').read_bytes()
        with patch.object(summary, 'collect', side_effect=ValueError('broken evidence')), warnings.catch_warnings(record=True) as messages:
            self.assertFalse(summary.safe_refresh(self.root))
        self.assertEqual((self.root / 'summary.json').read_bytes(), before)
        self.assertEqual(original['experiments'][0]['status'], 'completed')
        self.assertIn('原索引保留', str(messages[0].message))

    def test_run_rename_updates_identity_without_reclassifying(self):
        run = self.run_dir()
        summary.refresh(self.root)
        target = run.with_name(run.name + '_orgin')
        run.rename(target)
        data = summary.refresh(self.root)
        self.assertEqual(data['experiments'][0]['run_dir'], str(target.relative_to(self.root)))
        self.assertEqual(summary.collect(self.root, data), data)

    def test_planned_configuration_budget_refreshes(self):
        summary.refresh(self.root)
        cfg = yaml.safe_load(self.config.read_text())
        cfg['SOLVER']['MAX_ITER'] = 30
        self.config.write_text(yaml.safe_dump(cfg))
        self.assertEqual(summary.refresh(self.root)['experiments'][0]['budget']['max_iter'], 30)

    def test_fixed_primary_not_replaced_by_latest_evaluation(self):
        run = self.run_dir()
        evaluation = run / 'evaluations/20990101/report'
        evaluation.mkdir(parents=True)
        (evaluation.parent / 'evaluation.json').write_text(json.dumps({'status': 'completed', 'experiment_id': 'lpi-003'}))
        (evaluation / 'metrics.json').write_text(json.dumps({'rows': [{'group': 'overall', 'class': 'all', 'operating_point': 'f1', 'AP': .99}]}))
        entry = summary.collect(self.root)['experiments'][0]
        self.assertIsNone(entry['metrics']['unified_test'])
        self.assertEqual(entry['evaluations'][0]['metrics']['AP'], .99)
        model = {'training': {'status': 'completed', 'best': {'AP': .7}, 'final': {'AP': .6}}, 'parameters': 20, 'label': 'fixed', 'batch': 2, 'rows': [{'group': 'overall', 'class': 'all', 'operating_point': 'f1', 'AP': .8, 'AP50': .9, 'AP75': .8, 'Pd': .9, 'F1': .9, 'FP_obj': 1, 'TP_obj': 9}], 'background': {}, 'evaluation': 'fixed-20261013', 'run': str(run)}
        summary.apply_fixed(entry, model, self.root)
        self.assertEqual(entry['metrics']['unified_test']['AP'], .8)
        self.assertIn('fixed-20261013', entry['metrics']['unified_test']['evaluation'])

    def test_flow_pilot_reports_are_screening_evidence(self):
        run = self.root / 'runs/lpi/lpi-test-014__mnv4-flow-pilot-flow'
        batch = run / 'evaluations/20261128T200000Z'
        batch.mkdir(parents=True)
        training = run / 'flow_pilot_training.json'
        training.write_text(json.dumps({'source_experiment': 'lpi-002', 'seconds': 123}))
        comparison = batch / 'flow_pilot.json'
        comparison.write_text(json.dumps({'status': 'completed'}))
        seeded = summary.empty_entry('lpi-test-014')
        entry = summary.run_entry(run, seeded, self.root)
        self.assertEqual(entry['kind'], 'screening')
        self.assertEqual(entry['source_experiment'], 'lpi-002')
        self.assertEqual(entry['timing']['seconds'], 123)
        self.assertIsNone(entry['metrics']['unified_test'])
        self.assertIn(str(comparison.relative_to(self.root)), entry['evidence']['sources'])

    def test_transport_comparisons_are_discovered_as_screening_only(self):
        from experiment_manager import ExperimentError, metadata_from_cfg, validate_metadata
        from tools.lpi_common import discover_configs

        paired = self.root / "configs/experiments/test"
        paired.mkdir(parents=True)
        for identity in ("flow-test-001", "ddim-test-001"):
            config = {
                "EXPERIMENT": {"ID": identity, "NAME": "one-budget", "DATASET": "lpi"},
                "SOLVER": {"MAX_ITER": 6600, "IMS_PER_BATCH": 24},
            }
            validate_metadata(metadata_from_cfg(config))
            (paired / (identity + ".yaml")).write_text(yaml.safe_dump(config))
            config["EXPERIMENT"]["DATASET"] = "sar_ship"
            with self.assertRaises(ExperimentError):
                validate_metadata(metadata_from_cfg(config))
        entries = summary.config_entries(self.root)
        self.assertEqual(set(discover_configs(self.root)), {"lpi-003"})
        self.assertEqual(entries["flow-test-001"]["kind"], "screening")
        self.assertEqual(entries["ddim-test-001"]["status"], "planned")

    def test_auxiliary_index_is_separate_from_formal_runs(self):
        path = self.root / "docs/reports/paired-background/study.json"
        path.parent.mkdir(parents=True)
        path.write_text("{}")
        before = summary.collect(self.root)
        self.assertEqual(before["auxiliary_studies"]["paired-background"],
                         "docs/reports/paired-background/study.json")
        path.unlink()
        self.assertEqual(summary.collect(self.root, before), before)
        self.assertEqual([r["exp_id"] for r in before["experiments"]], ["lpi-003"])

    def test_document_refresh_only_changes_marked_blocks(self):
        (self.root / 'docs').mkdir()
        text = '人工结论\n' + summary.BLOCK_START + '\n旧表\n' + summary.BLOCK_END + '\n尾部\n'
        for path in (self.root / 'README.md', self.root / 'docs/实验日志.md'):
            path.write_text(text)
        summary.update_docs(summary.collect(self.root), self.root)
        content = (self.root / 'README.md').read_text()
        self.assertTrue(content.startswith('人工结论\n'))
        self.assertTrue(content.endswith('\n尾部\n'))
        (self.root / 'docs/实验日志.md').write_text('无标记')
        before = (self.root / 'README.md').read_bytes()
        with self.assertRaisesRegex(ValueError, '标记'):
            summary.update_docs(summary.collect(self.root), self.root)
        self.assertEqual((self.root / 'README.md').read_bytes(), before)


if __name__ == '__main__':
    unittest.main()
