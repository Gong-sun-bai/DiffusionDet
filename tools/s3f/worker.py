"""Private child process for one assigned device and immutable training identity."""

import sys
from pathlib import Path

from .data import ROOT, file_hash, read_json
from .decision import CENTERED, run_dir
from .evaluate import evaluate
from .train import train


def main():
    directory, profile, arm, seed, action = sys.argv[1:6]
    seed = int(seed)
    resume = "--resume" in sys.argv[6:]
    device = "cpu" if profile == "cpu" else "cuda"
    base = ROOT / ".cache/s3f" / profile
    out = run_dir(Path(directory), arm, seed)
    trained = out / "trained.json"
    if action in ("tune", "train"):
        if not trained.exists():
            train(base, out, profile, arm, seed, device, resume=resume and out.exists())
        elif not resume:
            raise ValueError(
                "Run already exists, use --resume for an interrupted stage"
            )
    proof = read_json(trained)
    if proof["weights"] != file_hash(out / "final.pth") or proof["data"] != file_hash(
        base / "manifest.json"
    ):
        raise ValueError("Checkpoint or dataset changed")
    if action != "train":
        if not (resume and (out / (action + ".json")).exists()):
            evaluate(base, out, profile, arm, seed, device, action)
        if "--center" in sys.argv[6:] and arm in CENTERED.values():
            from .center import paired_control

            paired_control(
                base, Path(directory), profile, arm, seed, device, action, resume
            )


if __name__ == "__main__":
    main()
