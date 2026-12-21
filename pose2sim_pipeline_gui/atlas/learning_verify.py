"""Check every excerpt independently against a cache made by learning_build.py.

Build-time verification only. Requires lxml. Compares the original text, not
the quality of a translation or the anatomical accuracy of the source.
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from lxml import html


def document(raw):
    tree = html.fromstring(raw.decode("utf8"))
    for node in tree.xpath("//style|//sup[contains(@class,'reference')]|//*[contains(@class,'ilh-comment')"
                           " or contains(concat(' ', @class, ' '), ' noprint ')]"):
        node.drop_tree()
    for br in tree.xpath("//br"):
        br.tail = "\n" + (br.tail or "")
    return tree


def clean(element):
    return "\n".join(s.strip() for s in element.text_content().splitlines() if s.strip())


def table_cell(table, field):
    rows = table.xpath(".//tr")
    index = [clean(c) for c in rows[0].xpath("./th|./td")].index(field["column"])
    # Reconstruct each column's remaining rowspan rather than expanding the grid.
    occupied = {}
    for n, tr in enumerate(rows[1:field["row"] + 1], 1):
        column = 0
        for cell in tr.xpath("./td|./th"):
            while column in occupied and occupied[column][0] >= n:
                column += 1
            through = n + int(cell.get("rowspan", "1")) - 1
            for _ in range(int(cell.get("colspan", "1"))):
                occupied[column] = through, n, cell
                column += 1
    end, row, cell = occupied[index]
    if end < field["row"] or row != field.get("shared_from_row", field["row"]):
        raise ValueError("Unexpected source row")
    if clean(occupied[0][2]) != field["subject"]:
        raise ValueError("Unexpected source subject")
    return clean(cell)


def verify(cache: Path, path: Path):
    data = json.loads(path.read_bytes())
    pages, tables = {}, {}
    for key, page in data["sources"].items():
        if key == "Z":
            archive = cache / "Z-Anatomy.zip"
            if sha256(archive.read_bytes()).hexdigest() != page["sha256"]:
                raise ValueError("Wrong Z-Anatomy archive")
            with ZipFile(archive) as z:
                blender = z.read(page["file"])
            continue
        rev = page["revision"]
        raw = (cache / f"{rev}.html").read_bytes()
        if f'"wgRevisionId":{rev},'.encode() not in raw:
            raise ValueError(f"Wrong revision for {key}")
        pages[key] = document(raw)
        tables[key] = pages[key].find_class("wikitable")

    counts = Counter()
    for lesson in data["lessons"]:
        for label, field in lesson["fields"].items():
            key = field["page"]
            text = field.get("original", field["text"])
            if key == "Z":
                # Verify directly within the named TX record, without using
                # the builder's Blender block parser or running any add-on.
                header = b"TX" + field["block"].encode() + b"\0"
                begin = blender.index(header)
                end = blender.find(b"TX\0\0", begin + len(header))
                if blender.find(text.encode(), begin, end) < 0:
                    raise ValueError((field["block"], label, field["line"]))
                counts["blender"] += 1
                continue
            page = pages[key]
            if "table" in field:
                if field.get("section"):
                    page.get_element_by_id(field["section"])
                value = table_cell(tables[key][field["table"] - 1], field)
                counts["table"] += 1
            elif "infobox" in field:
                rows = page.find_class("infobox")[0].xpath(".//tr[th and td]")
                value, = [clean(row.xpath("./td")[0]) for row in rows
                          if clean(row.xpath("./th")[0]) == field["infobox"]]
                counts["infobox"] += 1
            else:
                paragraphs = page.find_class("mw-parser-output")[0].xpath(".//p")
                value = clean(paragraphs[field["paragraph"] - 1])
                counts["paragraph"] += 1
            if "range" in field:
                value = value[slice(*field["range"])]
            if value != text:
                raise ValueError((lesson["name"], label, key, value, text))
    return counts


if __name__ == "__main__":
    print(verify(Path(sys.argv[1]), Path(sys.argv[2])))
