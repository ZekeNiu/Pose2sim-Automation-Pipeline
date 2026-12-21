"""Content, provenance and fail-closed checks for the offline anatomy cards."""
import csv
from hashlib import sha256
import json
import re
from urllib.parse import parse_qs, urlsplit

import numpy as np

from pose2sim_pipeline_gui import lab_anatomy, lab_learning


def test_lookup_matches_the_atlas_and_never_guesses_by_substring_or_model_name():
    directory = lab_learning._DATA.parent
    catalog = lab_learning.catalog()
    with np.load(directory / "anatomy_atlas.npz", allow_pickle=False) as atlas:
        muscles = [n for n, k in zip(atlas["names_en"], atlas["kinds"]) if k == "muscle"]
        assert len(muscles) == 462 and len(set(muscles)) == 232
        assert set(catalog) == set(muscles)
        for key, name, kind in zip(atlas["keys"], atlas["names_en"], atlas["kinds"]):
            lesson = lab_learning.lookup(name)
            assert bool(lesson) == (kind == "muscle"), key
    assert set(lab_anatomy.TRACK_GROUPS) <= set(catalog)
    for bad in ("", "recfem_r", "股直肌", "Rectus femoris", "Rectus femoris muscle.l", "Tendon", None):
        assert lab_learning.lookup(bad) is None
    catalog.clear()
    assert lab_learning.lookup("Rectus femoris muscle")


def test_each_field_has_a_matching_source_and_english_excerpts_keep_the_original():
    path = lab_learning._DATA
    data = json.loads(path.read_bytes())
    assert data["version"] == 1
    assert data["license"] == "CC BY-SA 4.0"
    with path.with_name("learning_map.tsv").open(encoding="utf8") as file:
        mapping = list(csv.DictReader(file, delimiter="\t"))
    assert len(data["lessons"]) == len(mapping) == 211
    count = originals = 0
    names = []
    for row, record in zip(mapping, data["lessons"]):
        assert record["name"] == row["name"]
        assert record["atlas"] == row["atlas"].split("|")
        names.extend(record["atlas"])
        item = lab_learning.lookup(record["atlas"][0])
        assert item.name == record["name"]
        assert item.source and item.url and item.sources[0] == (item.source, item.url)
        assert item.license == data["license"] and "by-sa/4.0/" in item.license_url
        assert 1 <= len(item.sources) <= 4
        urls = {url for caption, url in item.sources if caption}
        assert all(urlsplit(url).scheme == "https" for url in urls)
        assert set(record["fields"]) == {k for k in lab_learning._LABELS if row[k] != "-"}
        assert dict(item.fields) == {k: f["text"] for k, f in record["fields"].items()}
        assert dict(item.originals) == {k: f["original"] for k, f in record["fields"].items()
                                        if "original" in f}
        for label, field in record["fields"].items():
            count += 1
            assert re.search(r"[\u4e00-\u9fff0-9]", field["text"])
            assert not re.search(r"[<>?？]|来源请求|需要来源|有争议|待核实|citation needed", field["text"], re.I)
            page = data["sources"][field["page"]]
            assert any(url.partition("#")[0] == page["url"].partition("#")[0] for url in urls)
            base = urlsplit(page["url"])
            if base.hostname == "github.com":
                assert field["block"] in record["atlas"] and field["line"] > 0
                assert len(page["sha256"]) == 64 and page["revision"] in page["url"]
                assert page["file"].endswith("Startup.blend")
                if "url" in field:
                    assert field["url"] in urls
            else:
                assert base.hostname in {"en.wikipedia.org", "zh.wikipedia.org"}
                assert int(parse_qs(base.query)["oldid"][0]) == page["revision"]
                if "table" in field:
                    assert field["row"] > 0 and field["subject"] and field["column"]
                    assert field.get("shared_from_row", 1) <= field["row"]
                    if base.hostname == "zh.wikipedia.org":
                        assert field["section"]
                        assert f'{field["table"]}.{field["row"]}' == row["row"]
                else:
                    assert field.get("infobox") or field.get("paragraph")
            if base.hostname == "zh.wikipedia.org":
                assert "original" not in field and "=" not in row[label]
            else:
                originals += 1
                assert field["original"] and field["text"] == row[label].split("=", 1)[1]
    assert count == 826 and originals == 199
    assert len(names) == len(set(names))


def test_whole_muscle_sources_and_head_specific_sources_are_not_confused():
    lookup = lab_learning.lookup
    shared = lookup("Long head of biceps femoris")
    assert shared is lookup("Short head of biceps femoris")
    assert shared.name == "股二头肌"
    assert all(k in dict(shared.fields)["神经支配"] for k in ("长头", "短头"))
    assert lookup("Clavicular head of pectoralis major muscle") != lookup("Sternocostal head of pectoralis major muscle")
    assert lookup("Lumbrical muscles of hand") != lookup("Lumbrical muscles of foot")
    assert lookup("Flexor digiti minimi of hand") != lookup("Flexor digiti minimi of foot")
    assert "起点" not in dict(lookup("Temporoparietalis muscle").fields)


def test_reviewed_exceptions_never_fall_back_to_known_incorrect_cells():
    def text(name, field):
        return dict(lab_learning.lookup(name).fields)[field]

    assert "髂前下棘" in text("Rectus femoris muscle", "起点")
    assert "inferior iliac spine" in dict(lab_learning.lookup("Rectus femoris muscle").originals)["起点"]
    for head in ("Medial", "Lateral"):
        origin = text(f"{head} head of gastrocnemius", "起点")
        assert "股骨" in origin and "胫骨" not in origin
    assert "肩胛骨" not in text("Acromial part of deltoid muscle", "功能")
    assert "第一跖骨" in text("Fibularis longus muscle", "止点")
    assert "第五跖骨" in text("Fibularis brevis muscle", "止点")
    assert "第五跖骨" in text("Fibularis tertius muscle", "止点")
    assert "2、3、4、5" in text("Radial head of flexor digitorum superficialis", "止点")
    assert "跖屈" in text("Flexor hallucis longus", "功能")
    assert "髋" in text("Gluteus medius muscle", "功能")
    assert "胸背神经" in text("Latissimus dorsi muscle", "神经支配")
    assert "膈神经" in text("Diaphragm", "神经支配")


def test_learning_failure_never_disrupts_the_atlas(tmp_path, monkeypatch):
    file = tmp_path / "learning.json"
    raw = lab_learning._DATA.read_bytes().replace(b"\r\n", b"\n")
    assert sha256(raw).hexdigest() == lab_learning._DIGEST
    file.write_bytes(raw.replace(b"\n", b"\r\n"))
    assert lab_learning._read(file) == lab_learning.catalog()
    with monkeypatch.context() as patch:
        patch.setattr(lab_learning, "_DATA", file)
        for contents in (b"", raw[:-20], raw.replace(b"wikipedia.org", b"another-site.invalid"), None):
            if contents is None:
                file.unlink()
            else:
                file.write_bytes(contents)
            lab_learning._index.cache_clear()
            assert not lab_learning.catalog()
            assert lab_learning.lookup("Soleus muscle") is None
    lab_learning._index.cache_clear()
    assert lab_learning.lookup("Soleus muscle")
