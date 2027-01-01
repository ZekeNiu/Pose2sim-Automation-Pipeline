"""Render the project checklist as one offline HTML file using only Python 3."""
import argparse
import json
from pathlib import Path
import re
import tempfile


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "阶段功能清单.md"
DEST = HERE.parents[1] / "MotionLab-Local" / "MotionLab-阶段功能清单.html"
STATUS = {"已具备", "部分可用", "待验证", "待实现", "按需", "待确认"}


def plain(line):
    return re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", line.strip())


def parse(source):
    """Only task rows and their annotations carry structured data."""
    summary = source.split("## 当前建议\n")[1].split("\n## ")[0]
    title, intro = [s.strip("*") for s in summary.strip().split("\n\n")[:2]]
    steps = re.findall(r"^\d+\. (.+)", summary, re.M)
    linked, hint = summary.split("**关联目标**　", 1)[1].strip().split("。", 1)
    related = linked.split("、")
    quality = source.split("## 每次交付的共同检查\n")[1].split("\n## ")[0]
    questions = [[k, plain(v)] for k, v in re.findall(r"^- \*\*(.+?)\*\*　(.+)", quality, re.M)]
    phases = dict(re.findall(r"^## 阶段 (\d+) (.+)$", source, re.M))
    if not all((phases, title, intro, steps, questions)):
        raise ValueError("请核对阶段、当前建议和共同检查的格式。")

    history = source.split("## 交付与验收记录\n")[1].split("\n## ")[0]
    releases = []
    for entry in history.split("\n### ")[1:]:
        name, body = entry.strip().split("\n", 1)
        paragraphs = [plain(line).replace("**", "") for line in body.splitlines() if line.strip()]
        if not paragraphs:
            raise ValueError(f"缺少交付记录正文 {name}")
        releases.append(dict(name=name.strip(), lines=paragraphs))
    if not releases:
        raise ValueError("缺少交付与验收记录")

    tasks = {}
    section = None
    mode = "goals"
    for line in source.splitlines():
        if line == "## 核对细项":
            mode = "items"
        heading = re.match(r"(?:## |<summary>)阶段 (\d+)", line)
        if heading:
            section = heading[1]
        if re.match(r"^- \[.\]", line):
            match = re.fullmatch(r"- \[([ x])\] \*\*((\d+)(?:\.\d+|[A-Z]))　(.+?)\*\*　(.+)", line)
            if not match:
                raise ValueError(f"无法解析条目 {line}")
            mark, key, phase, first, second = match.groups()
            if key in tasks or phase not in phases or phase != section:
                raise ValueError(f"编号重复或所在阶段有误 {key}")
            item = mode == "items"
            label, text = (first, second) if item else (second, first)
            state = label.split(" · ")[0]
            if (state not in STATUS or (mark == "x") != (state == "已具备")
                    or item != ("." in key)):
                raise ValueError(f"编号、勾选与状态不一致 {key}")
            row = dict(id=key, phase=phase, kind=mode, state=state, text=plain(text),
                       proof="验收" in label, initial=mark == "x")
            if text != row["text"]:
                row["linked"] = text
            tasks[key] = row
        elif line.startswith("  - "):
            name, value = line[4:].split("　", 1)
            field = {"现状": "now", "验收": "test", "核对": "refs"}[name]
            row[field] = value.split("、") if field == "refs" else plain(value)

    items = {k for k, t in tasks.items() if t["kind"] == "items"}
    goals = tasks.keys() - items
    refs = set()
    for key in goals:
        if not all(tasks[key].get(k) for k in ("now", "test", "refs")):
            raise ValueError(f"缺少现状、验收或细项 {key}")
        refs.update(tasks[key]["refs"])
    if refs != items or not set(related) <= goals:
        raise ValueError(f"请核对关联编号 {refs ^ items} / {set(related) - goals}")
    return dict(title=title, intro=intro, steps=steps, related=related, hint=hint,
                phases=phases, tasks=list(tasks.values()), questions=questions, releases=releases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check the local HTML without writing")
    args = parser.parse_args()
    data = parse(SOURCE.read_text(encoding="utf-8"))
    page = (HERE / "page.html.in").read_text(encoding="utf-8")
    for token, filename in (("STYLE", "page.css"), ("SCRIPT", "page.js")):
        page = page.replace("{{" + token + "}}", (HERE / filename).read_text(encoding="utf-8"))
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    output = page.replace("{{DATA}}", payload).encode("utf-8")
    if args.check:
        if not DEST.is_file() or DEST.read_bytes() != output:
            raise SystemExit("离线清单与来源不一致，请重新生成。")
    elif not DEST.is_file() or DEST.read_bytes() != output:
        DEST.parent.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=DEST.parent) as temp:
            staged = Path(temp) / DEST.name
            staged.write_bytes(output)
            staged.replace(DEST)
    print(f"{DEST}  {len(data['tasks'])} entries, {len(data['questions'])} review questions")


if __name__ == "__main__":
    main()
