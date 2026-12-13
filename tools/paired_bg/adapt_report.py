"""对每个预定训练节点做成对比较，保留各自校准的敏感性结果。"""
import argparse
from pathlib import Path

from .adapt import EXTENSION, SETTINGS, SPEC, destination
from .axis_report import compute, verify, paired_f1
from .data import CACHE, file_hash, load, read_json, write_json
from .report import interval


def report(study, workers):
    root = destination(study)
    start = read_json(root / "start.json")
    meta = start["evaluation"]
    base = CACHE / SETTINGS["evaluation"]
    if start["protocol"] != file_hash(SPEC) or meta != read_json(base / "manifest.json"):
        raise ValueError("实验配置或数据有变动")
    reference = start.get("reference")
    baseline = destination(reference) if reference else root
    previous = {}
    if reference:
        extension = read_json(EXTENSION)
        other = read_json(baseline / "start.json")
        if start["extension"] != file_hash(EXTENSION) or any(
            other[k] != start[k] for k in ("data", "evaluation", "protocol")
        ):
            raise ValueError("补充实验与原图组的数据或方案不一致")
        for path in (baseline / "evaluations").glob("*/results.json"):
            old = read_json(path)
            if verify(path.parent) != old["hashes"]:
                raise ValueError("原图记录有变动")
            previous[old["detector"]["epoch"]] = (old, file_hash(path))
    names = [extension["candidate"]] if reference else SETTINGS["arms"]
    candidate = names[-1]
    ref = read_json(baseline / "raw/start.json")
    trial = read_json(root / candidate / "start.json")
    if (any(ref[k] != trial[k] for k in ("source", "order", "seed")) or ref["config"] != SETTINGS
            or trial["config"] != dict(SETTINGS, arms=names)):
        raise ValueError("训练不可配对")
    rows = load(base / "confirm")
    stages = {}
    for out in sorted((root / "evaluations").iterdir()):
        if not (out / "hashes.json").is_file():
            continue
        hashes = verify(out)
        info = read_json(out / "detector.json")
        results = compute(out, rows, names, read_json(out / "thresholds.json"),
                          workers, SETTINGS["threshold"])
        if reference:
            old, sha = previous[info["epoch"]]
            results["raw"] = old["results"]["raw"]
            info["weights"]["raw"] = old["detector"]["weights"]["raw"]
            info["reference"] = dict(study=reference, results=sha, extension=start["extension"])
        a, b = results["raw"], results[candidate]
        difference = dict(f1=paired_f1(a["clusters"], b["clusters"]),
                          shift_pd=interval([a["scenes"]], [b["scenes"]]))
        if reference and info["epoch"] == SETTINGS["epochs"][-1]:
            mixed = [m["primary"]["groups"]["mixed_-14"]["Pd"] for m in (a, b)]
            difference["mixed_pd"] = mixed[1] - mixed[0]
            difference["advance"] = (difference["f1"]["delta"] > 0
                                     and difference["mixed_pd"] >= extension["min_mixed_pd"])
        stages[str(info["epoch"])] = difference
        write_json(out / "results.json", dict(study=study, detector=info, evaluation=out.name,
                   hashes=hashes, source=file_hash(root / "source.json"), protocol=start["protocol"],
                   results=results, difference=difference, analysis=file_hash(__file__),
                   scoring=file_hash(Path(__file__).with_name("axis_report.py"))))
        print(info["epoch"], difference, flush=True)
    if sorted(map(int, stages)) == SETTINGS["epochs"]:
        write_json(root / "comparison.json", stages)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--study", required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    report(args.study, args.workers)
