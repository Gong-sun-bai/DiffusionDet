"""Portable entrypoints preserve experiment identity and never reuse an occupied ID."""

import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from tools import lpi_common
from tools.new_lpi_experiment import create_experiment
from tools.validate_experiment_configs import resolved_config


class PortableEntrypointTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="lpi entrypoints ")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        for directory in ("configs/experiments/lpi", "configs/yolo/lpi"):
            (self.root / directory).mkdir(parents=True)
        self.source = {
            "EXPERIMENT": {
                "ID": "lpi-001", "NAME": "repvit-seed40244023",
                "DATASET": "lpi", "OUTPUT_ROOT": "./runs",
            },
            "SEED": 40244023,
            "SOLVER": {"MAX_ITER": 100, "STEPS": "(70, 90)"},
            "MODEL": {"WEIGHTS": "", "WIDTH": 128},
        }
        self.template = self.write_yaml("configs/experiments/lpi/template.yaml", self.source)
        self.yolo = {
            "name": "yolo-lpi-001__yolo26n-seed40244023",
            "project": "runs/yolo/lpi", "seed": 40244023,
            "model": "yolo26n.pt", "epochs": 200,
        }
        self.write_yaml("configs/yolo/lpi/template.yaml", self.yolo)
        self.write_yaml("configs/yolo/lpi/dataset.yaml", {"path": "LPI_COCO"})

    def write_yaml(self, relative, value):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(value), encoding="utf-8")
        return path

    def test_explicit_interpreter_takes_precedence_and_preserves_spaces(self):
        executable = self.root / "custom env/bin/python"
        executable.parent.mkdir(parents=True)
        executable.write_text("#!/bin/sh\nexit 0\n")
        executable.chmod(0o755)
        with patch.dict(os.environ, {"DIFFUSIONDET_PYTHON": str(executable)}), patch.object(
            lpi_common.subprocess, "check_output", side_effect=AssertionError("Conda must not run")
        ):
            self.assertEqual(lpi_common.environment_python("Difdet"), executable)
        with patch.dict(os.environ, {"YOLO_PYTHON": str(executable.with_name("missing"))}):
            with self.assertRaisesRegex(ValueError, "YOLO_PYTHON"):
                lpi_common.environment_python("yolo")

    def test_conda_lookup_uses_requested_environment_and_rejects_ambiguity(self):
        environments = []
        for name in ("Difdet", "yolo"):
            directory = self.root / "envs" / name
            (directory / "bin").mkdir(parents=True)
            (directory / "bin/python").touch()
            environments.append(str(directory))
        with patch.dict(os.environ, {"CONDA_EXE": "/custom/conda"}, clear=True), patch.object(
            lpi_common.sys, "prefix", str(self.root / "base")
        ), patch.object(lpi_common.subprocess, "check_output", return_value=json.dumps({"envs": environments})) as query:
            self.assertEqual(lpi_common.environment_python("yolo"), Path(environments[1]) / "bin/python")
            query.assert_called_once_with(["/custom/conda", "env", "list", "--json"], text=True)
            query.return_value = json.dumps({"envs": [environments[0], environments[0]]})
            with self.assertRaisesRegex(ValueError, "唯一定位"):
                lpi_common.environment_python("Difdet")

    def test_discovery_is_dynamic_and_duplicate_ids_fail(self):
        found = lpi_common.discover_configs(self.root)
        self.assertEqual(set(found), {"lpi-001", "yolo-lpi-001"})
        target = create_experiment("lpi-001", "lpi-003", seed=17, root=self.root)
        self.assertEqual(lpi_common.discover_configs(self.root)["lpi-003"], target)
        changed = resolved_config(target)
        self.assertEqual(changed["SEED"], 17)
        self.assertEqual(changed["EXPERIMENT"]["NAME"], "repvit-seed17")
        self.assertEqual(resolved_config(self.template), self.source)
        self.write_yaml("configs/experiments/lpi/duplicate.yaml", changed)
        with self.assertRaisesRegex(ValueError, "重复 LPI 实验 ID"):
            lpi_common.discover_configs(self.root)

    def test_config_creation_respects_historical_index_and_result_directories(self):
        for identity, existing in (
            ("lpi-003", "runs/lpi/lpi-003__previous"),
            ("yolo-lpi-004", "runs/yolo/lpi/yolo-lpi-004__previous"),
        ):
            (self.root / existing).mkdir(parents=True)
            template = "yolo-lpi-001" if identity.startswith("yolo-") else "lpi-001"
            with self.assertRaisesRegex(ValueError, "已占用"):
                create_experiment(template, identity, root=self.root)
        (self.root / "summary.json").write_text(json.dumps({"experiments": [{"exp_id": "lpi-004"}]}))
        with self.assertRaisesRegex(ValueError, "已占用"):
            create_experiment("lpi-001", "lpi-004", root=self.root)
        with self.assertRaisesRegex(ValueError, "seed 必须非负"):
            create_experiment("lpi-001", "lpi-005", seed=-1, root=self.root)
        self.assertFalse((self.root / "configs/experiments/lpi/lpi-005.yaml").exists())

    def test_yolo_creation_changes_identity_and_keeps_protocol(self):
        target = create_experiment("yolo-lpi-001", "yolo-lpi-004", seed=19, root=self.root)
        cfg = resolved_config(target)
        self.assertEqual(cfg["name"], "yolo-lpi-004__yolo26n-seed19")
        self.assertEqual(cfg["epochs"], 200)
        self.assertEqual(cfg["seed"], 19)
        with self.assertRaisesRegex(ValueError, "新 ID"):
            create_experiment("yolo-lpi-001", "lpi-005", root=self.root)

    def test_new_config_flattens_inheritance_and_survives_template_removal(self):
        self.write_yaml("configs/experiments/base.yaml", {
            "SEED": self.source["SEED"], "SOLVER": self.source["SOLVER"],
            "MODEL": self.source["MODEL"],
        })
        self.write_yaml("configs/experiments/lpi/template.yaml", {
            "_BASE_": "../base.yaml", "EXPERIMENT": self.source["EXPERIMENT"],
        })
        target = create_experiment("lpi-001", "lpi-003", root=self.root)
        self.template.unlink()
        (self.root / "configs/experiments/base.yaml").unlink()
        config = resolved_config(target)
        self.assertNotIn("_BASE_", config)
        self.assertEqual(config["MODEL"], self.source["MODEL"])
        self.assertEqual(config["SOLVER"], self.source["SOLVER"])

    def test_explicit_historical_directory_checks_identity_and_frozen_recipe(self):
        run = self.root / "elsewhere/lpi-001__repvit_orgin"
        run.mkdir(parents=True)
        frozen = copy.deepcopy(self.source)
        frozen["UNRELATED_NATIVE_DEFAULT"] = True
        self.write_yaml(str((run / "config.yaml").relative_to(self.root)), frozen)
        provenance = run / "lpi_preflight.json"
        provenance.write_text(json.dumps({"config_sha256": lpi_common.digest(self.source)}))
        with patch.object(lpi_common, "ROOT", self.root), patch.object(
            lpi_common, "CONFIGS", {"lpi-001": self.template}
        ):
            _, _, actual, weights = lpi_common.evaluation_run("lpi-001", run)
            self.assertEqual(actual, run)
            self.assertEqual(weights, run / "model_best.pth")
            with self.assertRaisesRegex(ValueError, "目录与实验 ID"):
                lpi_common.evaluation_run("lpi-001", run.parent / "lpi-002__wrong")
            frozen["MODEL"]["WIDTH"] = 64
            self.write_yaml(str((run / "config.yaml").relative_to(self.root)), frozen)
            with self.assertRaisesRegex(ValueError, "冻结配置不匹配：MODEL.WIDTH"):
                lpi_common.evaluation_run("lpi-001", run)
            provenance.write_text(json.dumps({"config_sha256": "incorrect"}))
            with self.assertRaisesRegex(ValueError, "配置指纹"):
                lpi_common.evaluation_run("lpi-001", run)

    def test_yolo_descriptor_resolves_after_repository_move(self):
        descriptor = self.root / "configs/yolo/lpi/dataset.yaml"
        with patch.object(lpi_common, "ROOT", self.root):
            cached = lpi_common.runtime_yolo_data(descriptor)
            self.assertEqual(resolved_config(cached)["path"], str(self.root / "LPI_COCO"))
            self.assertEqual(resolved_config(descriptor)["path"], "LPI_COCO")
            self.assertEqual(lpi_common.runtime_yolo_data(descriptor), cached)


if __name__ == "__main__":
    unittest.main()
