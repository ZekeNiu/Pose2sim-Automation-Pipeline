"""Display the recorded alignment decision without recalculating it."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .paths import project_key, project_leaf
from .subframe import RECORD, read_summary

BASIS = {"event_offset": "共同事件", "mapped_sensor": "设备时间"}
STRATEGY = {"linear": "线性插值", "auto": "自动选择"}


@dataclass(frozen=True)
class AlignmentRecord:
    method: str = "待核对"
    source: str = ""
    basis: str = ""
    estimated: int | None = None
    retained: int | None = None
    missing: int | None = None

    @property
    def label(self):
        return f"对齐方法　{self.method}"

    def quality_rows(self):
        if not self.source:
            return [("对齐方法", self.method, "对齐记录不完整。")]
        return [
            ("对齐方法", self.method, self.basis),
            ("来源试次", self.source, ""),
            ("二维关键点", f"估计点 {self.estimated:,}　·　保留点 {self.retained:,}　·　缺测 {self.missing:,}", ""),
        ]


def alignment_record(trial: Path) -> AlignmentRecord | None:
    if not (trial / RECORD).exists():
        return None
    try:
        data = read_summary(trial)
        name = project_key(data["source"])
        cameras = data["cameras"]
        reference = project_leaf(data["reference"])
        frames = data["frame_count"]
        if (not isinstance(cameras, list) or len(cameras) < 2 or reference not in cameras
                or len(set(cameras)) != len(cameras) or type(frames) is not int or frames < 1):
            raise ValueError
        values = [data["summary"][k] for k in ("estimated", "observed", "missing", "fallback")]
        if (any(type(v) is not int or v < 0 for v in values)
                or sum(values[:3]) != len(cameras) * frames * 26 or values[3] > values[1]):
            raise ValueError
        basis = f'{BASIS[data["timing_method"]]}同步　·　参考机位 {reference}'
        return AlignmentRecord(STRATEGY[data["strategy"]], name, basis, *values[:3])
    except (OSError, KeyError, TypeError, ValueError, AttributeError, OverflowError, RecursionError):
        return AlignmentRecord()
