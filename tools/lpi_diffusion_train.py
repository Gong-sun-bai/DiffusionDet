"""Attach LPI input provenance after train_net's native directory guard, before training."""

import argparse
import hashlib
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_net
from tools.lpi_common import sha256, write_json
from detectron2.engine import default_argument_parser
from detectron2.utils.file_io import PathManager


def tensor_state_sha256(named_tensors):
    h = hashlib.sha256()
    for name, tensor in sorted(named_tensors):
        value = tensor.detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str(value.dtype).encode())
        h.update(str(tuple(value.shape)).encode())
        h.update(value.numpy().tobytes())
    return h.hexdigest()


# 记录真正加载后的有效 backbone（含 FPN）指纹；R50 的来源不是 timm 默认名称。
# 初始化与恢复必须区分，不能把续训 checkpoint 标成 ImageNet 初始化。
def initialization_record(cfg, model):
    """Describe effective initialization only after the native weight loader succeeds."""
    timm = cfg.MODEL.BACKBONE.NAME == "build_timm_fpn_backbone"
    record = {
        "backbone": cfg.MODEL.TIMM.NAME if timm else f"resnet{cfg.MODEL.RESNETS.DEPTH}",
        "backbone_builder": cfg.MODEL.BACKBONE.NAME,
        "pretrained": bool(cfg.MODEL.WEIGHTS) or (timm and cfg.MODEL.TIMM.PRETRAINED),
        "initial_weights": cfg.MODEL.WEIGHTS,
        "effective_backbone_state_sha256": tensor_state_sha256(model.backbone.state_dict().items()),
        "effective_parameter_state_sha256": tensor_state_sha256(model.named_parameters()),
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "capture_phase": "after_initial_weights_loaded_before_training",
        "note": "首次加载成功后、首个优化步骤前记录 backbone（含 FPN）及全部模型参数指纹；恢复不改写。",
    }
    if cfg.MODEL.WEIGHTS:
        local = PathManager.get_local_path(cfg.MODEL.WEIGHTS)
        record.update(initial_weights_local_path=str(local), initial_weights_sha256=sha256(local))
    return record


# 仅在首次预训练加载成功、首个优化步骤之前记录；恢复不覆盖也不补造指纹。
class InitializationProvenanceMixin:
    def resume_or_load(self, resume=True):
        initializer = getattr(self, "lpi_weight_initializer", None)
        if initializer is not None and not resume:
            extra = initializer(self.cfg, self.model)
            result = None
        else:
            extra = {}
            result = super().resume_or_load(resume=resume)
        path = Path(self.cfg.OUTPUT_DIR) / "lpi_initialization.json"
        # A resumed checkpoint can never stand in for the original initialization,
        # including older runs whose initialization record is absent.
        if not resume and not path.exists():
            write_json(path, {**initialization_record(self.cfg, self.model), **extra})
        return result


def main(*, initializer=None):
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--preflight", type=Path, required=True)
    known, rest = pre.parse_known_args()
    original_setup = train_net.setup
    native_trainer = train_net.Trainer

    class ProvenanceTrainer(InitializationProvenanceMixin, native_trainer):
        lpi_weight_initializer = staticmethod(initializer) if initializer is not None else None

    train_net.Trainer = ProvenanceTrainer

    def setup(args):
        cfg, context, existing = original_setup(args)
        if existing is None:
            path = Path(context.run_dir) / "lpi_preflight.json"
            if not path.exists():
                from tools.lpi_source_snapshot import persist_preflight

                persist_preflight(known.preflight, path)
        return cfg, context, existing

    train_net.setup = setup
    # Native custom CLI is configured in train_net's __main__; our formal entry needs only resume.
    args = default_argument_parser().parse_args(rest)
    args.run_until_iter = None
    train_net.main(args)


if __name__ == "__main__":
    main()
