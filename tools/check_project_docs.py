#!/usr/bin/env python3
"""检查仓库文档保留清单、Markdown 本地链接及标题锚点；不修改文件。"""
from collections import Counter
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
EXPECTED = {
    "实验日志.md", "数据集说明.md", "改进过程与实验结果分析.md", "question.md",
    "FlowDet对比实验.md",
}


def anchors(path):
    result = set()
    counts = Counter()
    fenced = False
    for line in path.read_text().splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
        if fenced:
            continue
        match = re.match(r"^#{1,6}\s+(.+)", line)
        if match:
            title = re.sub(r"[^\w\- ]", "", match.group(1).lower()).replace(" ", "-")
            suffix = f"-{counts[title]}" if counts[title] else ""
            result.add(title + suffix)
            counts[title] += 1
    return result


def check(root=ROOT):
    errors = []
    actual = {path.name for path in (root / "docs").glob("*.md")}
    if actual != EXPECTED:
        errors.append(f"docs 顶层清单不符：{sorted(actual)}")
    files = [root / "README.md", root / "AGENTS.md", *(root / "docs").rglob("*.md")]
    for path in files:
        text = path.read_text()
        for target in re.findall(r"\]\(([^\n)]+)\)", text):
            parts = urlsplit(target.strip().strip("<>"))
            if parts.scheme or parts.netloc:
                continue
            destination = (path.parent / unquote(parts.path)).resolve() if parts.path else path
            if not destination.exists():
                errors.append(f"{path.relative_to(root)} → 缺失文件 {target}")
            elif destination.suffix == ".md" and parts.fragment:
                if unquote(parts.fragment) not in anchors(destination):
                    errors.append(f"{path.relative_to(root)} → 缺失标题 {target}")
    return errors


if __name__ == "__main__":
    errors = check()
    if errors:
        raise SystemExit("\n".join(errors))
    print("顶层文档、README/AGENTS 及报告资源的本地链接和锚点通过。")
