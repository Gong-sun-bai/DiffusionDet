"""失败的 smoke 不能沿用已完成训练的状态，也不能改写旧目录。"""
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from tools import smoke_lpi


class SmokeRecordingTests(unittest.TestCase):
    def test_failed_new_smoke_records_failure_and_refreshes_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            with patch.object(smoke_lpi, 'ACTIVE_RUN', run), patch.object(smoke_lpi, 'ACTIVE_STARTED', time.monotonic()), patch.object(smoke_lpi, 'main', side_effect=ValueError('export failed')), patch('tools.summarize_experiments.safe_refresh') as refresh:
                with self.assertRaisesRegex(ValueError, 'export failed'):
                    smoke_lpi.cli()
            self.assertEqual(json.loads((run / 'smoke_summary.json').read_text())['status'], 'failed')
            refresh.assert_called_once_with(smoke_lpi.ROOT)

    def test_rejected_existing_id_never_writes_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            record = Path(tmp) / 'smoke_summary.json'
            record.write_text('{"status":"completed"}')
            before = record.read_bytes()
            with patch.object(smoke_lpi, 'ACTIVE_RUN', None), patch.object(smoke_lpi, 'main', side_effect=ValueError('existing ID')), patch('tools.summarize_experiments.safe_refresh') as refresh:
                with self.assertRaisesRegex(ValueError, 'existing ID'):
                    smoke_lpi.cli()
            refresh.assert_not_called()
            self.assertEqual(record.read_bytes(), before)


if __name__ == '__main__':
    unittest.main()
