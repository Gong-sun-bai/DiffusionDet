"""论文报告回归：旧四模型不能误画成六模型，完整分组与图中模型不得丢失。"""

import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools import report_lpi_results as report

ROOT = Path(__file__).resolve().parents[1]


class ReportTests(unittest.TestCase):
    def setUp(self):
        path = ROOT / "docs/reports/lpi-six-models-20261013/comparison.json"
        self.summary = json.loads(path.read_text())

    def test_missing_or_duplicate_model_rejected(self):
        report.validate_summary(self.summary)
        for models in (
            self.summary["models"][:-1],
            self.summary["models"][:5] + self.summary["models"][:1],
        ):
            invalid = {**self.summary, "models": models}
            with self.assertRaisesRegex(ValueError, "缺失或重复模型"):
                report.validate_summary(invalid)

    def test_missing_or_duplicate_snr_class_row_rejected(self):
        invalid = copy.deepcopy(self.summary)
        rows = invalid["models"][0]["rows"]
        rows[-1] = rows[0]
        with self.assertRaisesRegex(ValueError, "指标行缺失或重复"):
            report.validate_summary(invalid)

    def test_tables_export_all_864_rows_without_touching_narrative(self):
        import csv

        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            report.tables(self.summary, output)
            with (output / "metrics.csv").open(encoding="utf-8-sig") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 864)
            self.assertEqual({r["model"] for r in rows}, {s[0] for s in report.SPECS})
            self.assertEqual(sum(r["group"] == "overall" and r["class"] == "all" for r in rows), 12)
            self.assertIn("92.4616", (output / "tables.md").read_text())

    def test_tampered_class_count_rejected(self):
        invalid = copy.deepcopy(self.summary)
        row = next(
            r
            for r in invalid["models"][0]["rows"]
            if r["group"] == "overall" and r["class"] == "LFM"
        )
        row["TP_obj"] += 1
        with self.assertRaisesRegex(ValueError, "类别计数与总体不一致"):
            report.validate_summary(invalid)

    def test_figures_include_six_models_and_r50_log_axis(self):
        # 直接检查实际图中的数据对象，能捕获 zip 到四种颜色而静默丢模型的问题。
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figures = []

        def record(figure, path, **kwargs):
            figures.append((Path(path).name, figure))

        with tempfile.TemporaryDirectory() as temporary, patch(
            "matplotlib.figure.Figure.savefig", record
        ):
            report.figures(self.summary, Path(temporary))
        mapping = {name: figure for name, figure in figures}
        parameter_axis = mapping["parameters_ap.png"].axes[0]
        self.assertEqual(parameter_axis.get_xscale(), "log")
        self.assertEqual(len(parameter_axis.collections), 6)
        self.assertGreater(parameter_axis.get_xlim()[1], 110.557686)
        self.assertEqual(len(mapping["training_validation.png"].axes), 6)
        for name in ("ap_snr.png", "pd_snr.png"):
            for axis in mapping[name].axes:
                self.assertEqual(len(axis.lines), 6)
        plt.close("all")

    def test_protected_output_rejected_before_collect(self):
        with patch(
            "sys.argv",
            ["report_lpi_results.py", "--collect", "--output-dir", str(ROOT / "runs/report")],
        ):
            with patch.object(report, "collect") as collect:
                with self.assertRaisesRegex(ValueError, "不得位于运行或数据目录"):
                    report.main()
                collect.assert_not_called()


if __name__ == "__main__":
    unittest.main()
