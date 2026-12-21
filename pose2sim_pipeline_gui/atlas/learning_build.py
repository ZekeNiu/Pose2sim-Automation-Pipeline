"""Rebuild the offline learning dataset from public source snapshots.

Build dependencies only: beautifulsoup4. No upstream scripts are executed.
Run with --fetch to populate an empty source-cache directory. Without it
no network requests are made. See learning_NOTICE.md for source licenses.
"""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
import struct
from time import sleep
from urllib.parse import quote
from urllib.request import Request, urlopen
from zipfile import ZipFile

from bs4 import BeautifulSoup

HERE = Path(__file__).resolve().parent
ATLAS_SHA = "e029688545627bd0214b269e1063143abb580aad72b2c2445d6d8a9a0d9da736"
ATLAS_REV = "4a317a3b751835be3f4dcbc5550d3b7cd2cb8e97"
ZH = {"人体肌肉列表": 96073837, "鼻肌": 73022184, "额肌": 61993967,
      "眼轮匝肌": 83232332, "三角肌": 88038471, "头夹肌": 94982132,
      "腹外斜肌": 64911618, "腹内斜肌": 91097099, "臀大肌": 84801898,
      "臀小肌": 85247435, "臀中肌": 95280039, "腹直肌": 85223140}
EN = "List_of_skeletal_muscles_of_the_human_body"
EN_ARTICLES = {
    "背阔肌": ("Latissimus_dorsi_muscle", 1387366306),
    "股外侧肌": ("Vastus_lateralis_muscle", 1282030801),
    "股内侧肌": ("Vastus_medialis", 1336718053),
    "腘肌": ("Popliteus_muscle", 1380881418),
    "小趾短屈肌": ("Flexor_digiti_minimi_brevis_muscle_of_foot", 1352578921),
    "胸横肌": ("Transversus_thoracis_muscle", 1380881213),
    "棘间肌": ("Interspinales_muscles", 1222225477),
    "提肋肌": ("Levatores_costarum_muscles", 1353005564),
    "拇短屈肌": ("Flexor_pollicis_brevis_muscle", 1360659630),
    "足骨间背侧肌": ("Dorsal_interossei_of_the_foot", 1354942041),
}
LABELS = ("起点", "止点", "功能", "神经支配")
COLUMNS = ("起点", "终点", "动作", "神经")
EN_COLUMNS = ("Origin", "Insertion", "Action", "Nerve")
EN_INDEX = (2, 3, 6, 5)


def sources():
    result = {}
    for title, revision in ZH.items():
        query = "人體肌肉列表" if title == "人体肌肉列表" else title
        url = f"https://zh.wikipedia.org/w/index.php?title={quote(query)}&oldid={revision}&variant=zh-cn"
        result[title] = dict(title=title, revision=revision, url=url)
    result["en"] = dict(title="英文肌肉列表", revision=1385897108,
                        url=f"https://en.wikipedia.org/w/index.php?title={EN}&oldid=1385897108")
    for name, (slug, revision) in EN_ARTICLES.items():
        result[name] = dict(title=name + "（英）", revision=revision,
                            url=f"https://en.wikipedia.org/w/index.php?title={slug}&oldid={revision}")
    result["Z"] = dict(title="Z-Anatomy", revision=ATLAS_REV, sha256=ATLAS_SHA,
                       file="Z-Anatomy/Startup.blend",
                       archive=f"https://raw.githubusercontent.com/Z-Anatomy/Models-of-human-anatomy/{ATLAS_REV}/Z-Anatomy.zip",
                       url=f"https://github.com/Z-Anatomy/Models-of-human-anatomy/blob/{ATLAS_REV}/Readme.md#definitions")
    return result


def download(cache):
    cache.mkdir(exist_ok=True, parents=True)
    for key, page in sources().items():
        file = cache / ("Z-Anatomy.zip" if key == "Z" else str(page["revision"]) + ".html")
        if file.exists():
            continue
        url = page.get("archive", page["url"])
        headers = {"User-Agent": "MotionLabLearning/0.8 (https://github.com/ZekeNiu/Pose2sim-Automation-Pipeline)"}
        with urlopen(Request(url, headers=headers), timeout=90) as response:
            raw = response.read()
        if key == "Z" and sha256(raw).hexdigest() != ATLAS_SHA:
            raise ValueError("Unexpected Z-Anatomy.zip")
        if key != "Z" and b"wgRevisionId" not in raw:
            raise ValueError("Missing source revision")
        file.write_bytes(raw)
        sleep(1.1)


def atlas_texts(path):
    """Read only the TX blocks of the pinned Blender 3.05 file and their line buffers."""
    if sha256(path.read_bytes()).hexdigest() != ATLAS_SHA:
        raise ValueError("Unexpected Z-Anatomy.zip")
    with ZipFile(path) as archive:
        raw = archive.read("Z-Anatomy/Startup.blend")
    if not raw.startswith(b"BLENDER-v305"):
        raise ValueError("Unexpected .blend format")
    offset, texts, current = 12, {}, None
    while offset + 24 <= len(raw):
        code, size, _, kind, count = struct.unpack_from("<4sIQII", raw, offset)
        offset += 24
        if code == b"TX\0\0":
            name = raw[offset+40:offset+106].split(b"\0")[0]
            if name[:2] != b"TX":
                raise ValueError("Unexpected text ID")
            current = name[2:].decode()
            texts[current] = []
        elif code != b"DATA":
            current = None
        elif current is not None and kind == 0 and count == 1:
            texts[current].append(raw[offset:offset+size].split(b"\0")[0].decode())
        offset += size
    if offset != len(raw) or len(texts) != 3839:
        raise ValueError("Incomplete text blocks")
    return texts


def clean(td):
    return "\n".join(line.strip() for line in td.get_text().splitlines() if line.strip())


def wiki(raw, revision):
    if f'"wgRevisionId":{revision},' not in raw.decode("utf8"):
        raise ValueError(f"Unexpected revision, wanted {revision}")
    soup = BeautifulSoup(raw, "html.parser")
    footer = soup.select_one("#footer-info-copyright")
    if not footer or not re.search(r"(?:署名-相同方式共享|Attribution-ShareAlike) 4\.0", footer.get_text()):
        raise ValueError(f"Missing CC BY-SA 4.0 notice for {revision}")
    for tag in soup.select(".ilh-comment, sup.reference, style, .noprint"):
        tag.decompose()
    for tag in soup.select("br"):
        tag.replace_with("\n")
    return soup


def chinese_rows(soup):
    result = {}
    for number, table in enumerate(soup.select("table.wikitable"), 1):
        rows = table.select("tr")
        heading = table.find_previous(["h2", "h3", "h4"])
        if [clean(c) for c in rows[0].select("th,td")] != ["肌肉", "起点", "终点", "动脉", "神经", "动作", "拮抗"]:
            continue
        # Retain actual source row for shared cells. Never fill blanks from adjoining rows.
        grid = {}
        for i, row in enumerate(rows[1:], 1):
            j = 0
            for td in row.find_all(["td", "th"], recursive=False):
                while (i, j) in grid:
                    j += 1
                for y in range(i, i + int(td.get("rowspan", 1))):
                    for x in range(j, j + int(td.get("colspan", 1))):
                        if (y, x) in grid:
                            raise ValueError((number, i, j, "overlapping table cells"))
                        grid[y, x] = (clean(td), i, j)
                j += 1
            if (i, 0) not in grid or grid.get((i, 0)) == grid.get((i, 1)):
                continue
            result[f"{number}.{i}"] = (heading["id"], [grid.get((i, k)) for k in range(7)])
    return result


def reference(cache):
    texts = atlas_texts(cache / "Z-Anatomy.zip")
    boxes = {}
    for key, page in sources().items():
        if key == "Z":
            continue
        rev = page["revision"]
        soup = wiki((cache / f"{rev}.html").read_bytes(), rev)
        if key == "人体肌肉列表":
            zh = chinese_rows(soup)
        elif key == "en":
            table = soup.select_one("table.wikitable")
            en = [[clean(td) for td in row.select("td,th")] for row in table.select("tr")]
            if [en[0][j] for j in EN_INDEX] != list(EN_COLUMNS) or len(en) != 289:
                raise ValueError("English table layout changed")
        else:
            expected = EN_ARTICLES[key][0].replace("_", " ") if key in EN_ARTICLES else key
            if clean(soup.select_one("h1")) != expected:
                raise ValueError(f"Unexpected article for {key}")
            boxes[key] = {}
            for j, paragraph in enumerate(soup.select(".mw-parser-output p"), 1):
                boxes[key][f"p{j}"] = clean(paragraph)
            for row in soup.select("table.infobox tr"):
                th, td = row.find("th", recursive=False), row.find("td", recursive=False)
                if th and td:
                    boxes[key][clean(th)] = clean(td)
    return zh, en, boxes, texts


def extract(ref, atlas, table_row, index, spec):
    zh, en, boxes, texts = ref
    selector, _, translation = spec.partition("=")
    page, first, last = selector.split(":") if ":" in selector else (selector, "", "")
    if page == "中":
        section, cells = zh[table_row]
        col = (1, 2, 5, 4)[index]
        value, source_row, source_col = cells[col]
        if source_col != col:
            raise ValueError(f"Merged subject headers for {atlas}")
        table, row = map(int, table_row.split("."))
        item = dict(page="人体肌肉列表", section=section, table=table, row=row,
                    subject=cells[0][0], column=COLUMNS[index])
        if row != source_row:
            item["shared_from_row"] = source_row
    elif page.startswith("英"):
        num = int(page[1:])
        value = en[num][EN_INDEX[index]]
        item = dict(page="en", table=1, row=num, subject=en[num][0], column=EN_COLUMNS[index])
    elif page.startswith("Z"):
        num = int(page[1:])
        lines = texts[atlas]
        value = lines[num - 1].strip()
        item = dict(page="Z", block=atlas, line=num)
        url = next((s.strip() for s in reversed(lines) if s.startswith("https://en.wikipedia.org/wiki/")), None)
        if url:
            item["url"] = url
    else:
        page, _, paragraph = page.partition("/")
        if paragraph:
            value = boxes[page][paragraph]
            item = dict(page=page, paragraph=int(paragraph[1:]))
        else:
            if page in EN_ARTICLES:
                field = "Actions" if index == 2 else EN_COLUMNS[index]
            else:
                field = "相关动作" if index == 2 else COLUMNS[index]
            value = boxes[page][field]
            item = dict(page=page, infobox=field)
    if re.search(r"来源请求|来源请求中|citation needed|需[要求]来源|有争议|待查证|疑似|待核实|[?？]", value, re.I):
        raise ValueError(f"Disputed field {atlas} {page}")
    if first or last:
        bounds = int(first or 0), int(last or len(value))
        if not 0 <= bounds[0] < bounds[1] <= len(value):
            raise ValueError((page, atlas, bounds))
        item["range"] = bounds
        value = value[slice(*bounds)]
    needs_translation = item["page"] in ("Z", "en") or item["page"] in EN_ARTICLES
    if not value.strip(" -—") or bool(translation) != needs_translation:
        raise ValueError(f"Missing value or unexpected translation for {atlas} {spec}")
    if translation:
        item["original"] = value
    item["text"] = translation.replace("\\n", "\n") if translation else value
    return item


def build(cache):
    refs = reference(cache)
    with (HERE / "names.tsv").open(encoding="utf8") as file:
        names = {row["name_en"] for row in csv.DictReader(file, delimiter="\t")}
    result = dict(version=1, license="CC BY-SA 4.0", sources=sources(), lessons=[])
    with (HERE / "learning_map.tsv").open(encoding="utf8") as file:
        for row in csv.DictReader(file, delimiter="\t"):
            keys = row["atlas"].split("|")
            for key in keys:
                names.remove(key)  # Fails for unknown or duplicate names.
            fields = {label: extract(refs, keys[0], row["row"], j, row[label])
                      for j, label in enumerate(LABELS) if row[label] != "-"}
            if not fields:
                raise ValueError(f"No content for {keys}")
            result["lessons"].append(dict(atlas=keys, name=row["name"], fields=fields))
    return (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode()


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fetch", action="store_true")
    args = parser.parse_args()
    if args.fetch:
        download(args.cache)
    raw = build(args.cache)
    args.output.write_bytes(raw)
    print(sha256(raw).hexdigest(), args.output)


if __name__ == "__main__":
    main()
