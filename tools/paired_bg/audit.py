"""仅核验数据与身份。不读取预测，也不做阈值或模型选择。"""
import json
from collections import Counter, defaultdict

from .data import BASE, SHIFT, CACHE, REPOSITORY, SIZES, jobs, load, write_json, read_json, file_hash


def old_seeds():
    path = REPOSITORY / "LPI_COCO/metadata/images.jsonl"
    if not path.is_file():
        return None
    with path.open() as stream:
        return {json.loads(line)["measurements"]["noise_seed"] for line in stream}


def audit():
    old = old_seeds()
    scenes, images, seeds = set(), set(), set()
    result = {}
    specs = dict(SIZES)
    if (CACHE / "replication/manifest.json").is_file():
        specs["replication"] = {"confirm": (180, 180)}
    for stage, splits in specs.items():
        folder = CACHE / stage
        manifest = read_json(folder / "manifest.json")
        summary = {}
        for split, (n, b) in splits.items():
            rows = load(folder / split)
            grouped = defaultdict(list)
            counts, backgrounds = Counter(), Counter()
            for r in rows:
                grouped[r["scene_id"]].append(r)
                if r["sha256"] in images or r["noise_seed"] in seeds:
                    raise ValueError("重复的 PNG 哈希或噪声种子")
                images.add(r["sha256"])
                seeds.add(r["noise_seed"])
                if not r["labels"]:
                    backgrounds[r["noise"]] += 1
                counts.update(a["category_id"] for a in r["labels"])
                if ("teacher" in r) != (split == "train") or (r["snr_db"] is None) != (not r["labels"]):
                    raise ValueError("教师标签或空窗 SNR 错误")
            if stage == "replication":
                expected = {f"spectral-{i:06d}": list(BASE + SHIFT + (("mixed", -14),))
                            for i in range(n)}
                for i, family in enumerate(("white", "color", "burst", "mixed")):
                    expected.update({f"spectral-{n+i*b+j:06d}": [(family, None)] for j in range(b)})
            else:
                expected = {j["scene_id"]: list(j["views"]) for _, j in jobs(stage, split)}
            if set(grouped) != set(expected) or scenes.intersection(grouped):
                raise ValueError("场景重复或缺失")
            scenes.update(grouped)
            for scene, group in grouped.items():
                labels = [[(a["category_id"], a["component"], a["bbox"]) for a in r["labels"]]
                          for r in group]
                if any(v != labels[0] for v in labels) or [(r["noise"], r["snr_db"]) for r in group] != expected[scene]:
                    raise ValueError(scene)
            if len(counts) != 5 or len(set(counts.values())) != 1 or set(backgrounds.values()) != {b}:
                raise ValueError("类别或背景配额不符")
            summary[split] = dict(images=len(rows), signal_scenes=n, per_class=counts,
                                  backgrounds=backgrounds, index=manifest["splits"][split]["index"])
            print(stage, split, len(rows), flush=True)
        result[stage] = dict(manifest=file_hash(folder / "manifest.json"), splits=summary)
    return dict(stages=result, distinct_scenes_including_empty=len(scenes), unique_png=len(images),
                unique_noise_seeds=len(seeds), historical_noise_seeds=len(old) if old else None,
                reused_noise_seeds=len(seeds & old) if old else None)


if __name__ == "__main__":
    result = audit()
    write_json(CACHE / "audit.json", result)
