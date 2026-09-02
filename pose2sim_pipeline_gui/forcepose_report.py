from __future__ import annotations

import html
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

from .forcepose_data import PreparedPose


CHANNELS = ["Fx1", "Fy1", "Fz1", "Fx2", "Fy2", "Fz2"]
LABELS = ["左侧 X", "左侧垂直", "左侧 Z", "右侧 X", "右侧垂直", "右侧 Z"]


def write_force_sto(path: Path, times: np.ndarray, forces_newtons: np.ndarray) -> None:
    if times.ndim != 1 or not len(times) or not np.isfinite(times).all() or forces_newtons.shape != (len(times), 6) or not np.isfinite(forces_newtons).all() or np.any(np.diff(times) <= 0):
        raise ValueError("力时序数据格式或时间顺序无效。")
    header = (f"ForcePose force estimates\nversion=1\nnRows={len(times)}\nnColumns=7\ninDegrees=no\n"
              "# Force units: N; coordinate frame: ForcePose training reference\n"
              "# force1/force2: official left/right force-plate channels\nendheader\n"
              "time\tforce1_x\tforce1_y\tforce1_z\tforce2_x\tforce2_y\tforce2_z\n")
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(header)
        np.savetxt(stream, np.column_stack([times, forces_newtons]), delimiter="\t", fmt="%.10f")


def generate_force_reports(folder: Path, prepared: PreparedPose, forces: np.ndarray, mass: float, metadata: dict) -> None:
    if not np.isfinite(mass) or mass <= 0 or forces.shape != (len(prepared.times), 6) or not np.isfinite(forces).all():
        raise ValueError("模型结果不完整，未生成报告。")
    folder.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({"time_seconds": prepared.times, "segment": prepared.segments + 1,
                          "source_frame": prepared.source_frames})
    for index, channel in enumerate(CHANNELS):
        frame[f"{channel}_N_per_kg"] = forces[:, index]
        frame[f"{channel}_N"] = forces[:, index] * mass
    edge = np.zeros(len(frame), dtype=bool)
    sto_files = []
    for segment in np.unique(prepared.segments):
        indices = np.flatnonzero(prepared.segments == segment)
        edge[indices[:40]] = True
        edge[indices[-40:]] = True
        filename = f"forcepose_forces_{int(segment) + 1:03d}.sto"
        write_force_sto(folder / filename, prepared.times[indices], forces[indices] * mass)
        sto_files.append(filename)
    frame["uses_edge_padding"] = edge
    frame.to_csv(folder / "力时序.csv", index=False, encoding="utf-8-sig", float_format="%.10f")
    metadata = dict(metadata, force_files=sto_files, mass_kg=mass)
    (folder / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    with pd.ExcelWriter(folder / "受力估算.xlsx", engine="openpyxl") as writer:
        frame.to_excel(writer, sheet_name="力时序", index=False)
        pd.DataFrame(prepared.metadata["segments"]).to_excel(writer, sheet_name="有效片段", index=False)
        def excel_value(value):
            text = json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else str(value)
            return text if len(text) <= 32000 else "详细清单较长，已完整保存在随附的处理记录中。"
        pd.DataFrame([{"项目": key, "内容": excel_value(value)}
                      for key, value in metadata.items()]).to_excel(writer, sheet_name="处理记录", index=False)
        for sheet in writer.book.worksheets:
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
            for column in sheet.columns:
                sheet.column_dimensions[column[0].column_letter].width = min(48, max(18, len(str(column[0].value)) + 2))
    plot_times, plot_values = [], []
    for segment in np.unique(prepared.segments):
        indices = np.flatnonzero(prepared.segments == segment)
        plot_times.extend(prepared.times[indices].tolist() + [None])
        plot_values.extend(forces[indices].tolist() + [[None] * 6])
    raw = [[row[column] for row in plot_values] for column in range(6)]
    newtons = [[value * mass if value is not None else None for value in column] for column in raw]
    figure = go.Figure()
    for index, label in enumerate(LABELS):
        figure.add_trace(go.Scatter(x=plot_times, y=newtons[index], name=label, mode="lines", connectgaps=False,
                                   visible=index in (1, 4), line={"color": "#087f8c" if index < 3 else "#c44569", "width": 2,
                                                                              "dash": ["dot", "solid", "dash"][index % 3]},
                                   hovertemplate="%{x:.3f} 秒<br>%{y:.3f}<extra>%{fullData.name}</extra>"))
    figure.update_layout(template="plotly_white", height=480, margin=dict(l=65, r=24, t=35, b=70),
                         font=dict(family="Microsoft YaHei, sans-serif", size=13),
                         xaxis_title="时间（秒）", yaxis_title="估算力（N）", hovermode="x unified",
                         legend=dict(orientation="h", y=-0.18), autosize=True)
    chart = pio.to_html(figure, include_plotlyjs=True, full_html=False, div_id="forces", config={"responsive": True, "displaylogo": False})
    settings = metadata.get("settings", {})
    camera = html.escape(str(settings.get("camera", "")))
    notes = (f"体重 {mass:g} kg · {len(prepared.times)} 个采样点 · {len(sto_files)} 个有效片段"
             f" · 时间 {prepared.times[0]:.2f}–{prepared.times[-1]:.2f} 秒")
    payload = json.dumps({"raw": raw, "newtons": newtons}, allow_nan=False).replace("</", "<\\/")
    document = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:,">
<title>ForcePose 受力估算</title><style>
*{{box-sizing:border-box}}body{{margin:0;color:#222;background:#f4f6f7;font:15px/1.65 'Microsoft YaHei',sans-serif;letter-spacing:0}}
header{{background:#fff;border-bottom:1px solid #dce2e5;padding:24px max(20px,calc((100% - 1120px)/2))}}
main{{max-width:1160px;margin:0 auto;padding:20px}}h1{{font-size:25px;margin:0}}h2{{font-size:18px;margin:0}}
.muted{{color:#5d6770}}.toolbar{{display:flex;gap:16px;align-items:center;flex-wrap:wrap;margin:12px 0}}
select,button,a{{font:inherit}}select,button{{padding:7px 12px;border:1px solid #bac6cd;border-radius:4px;background:white;color:#222}}
button{{cursor:pointer}}a{{color:#096c77}}.chart{{background:white;min-width:0}}.links{{display:flex;gap:20px;flex-wrap:wrap;margin:18px 0}}
dialog{{width:640px;max-width:92vw;max-height:85vh;overflow:auto;border:1px solid #ccd5db;border-radius:6px;padding:24px}}
@media(max-width:600px){{main{{padding:12px}}h1{{font-size:22px}}.toolbar{{gap:10px}}}}
</style></head><body><header><h1>ForcePose 受力估算</h1><div class="muted">{camera} · {notes}</div></header>
<main><div class="toolbar"><h2>受力曲线</h2>
<label>方向 <select id="axis"><option value="1">垂直方向</option><option value="0">X 方向</option><option value="2">Z 方向</option><option value="all">全部方向</option></select></label>
<label>单位 <select id="units"><option value="N">N</option><option value="N/kg">N/kg</option></select></label>
<button aria-label="受力数据说明" onclick="document.getElementById('help').showModal()">i</button></div>
<div class="chart">{chart}</div><nav class="links"><a href="受力估算.xlsx">Excel 报告</a><a href="力时序.csv">力时序数据</a></nav>
<dialog id="help"><h2>数据说明</h2><p>曲线来自 ForcePose 官方二维姿态模型。左右两组曲线保留官方的两块测力台通道约定；垂直为 Y 方向，X 和 Z 是模型参考坐标中的水平方向。</p>
<p>N 表示牛顿；N/kg 表示按体重归一化的力。体重仅用于两种单位之间换算。</p>
<p>各片段独立估算，缺失片段之间不连接。每个片段开头和末尾 0.8 秒使用边界补帧，处理记录保留其标记。</p>
<p>模型研究主要覆盖深蹲和跳跃；其他动作也可运行，其准确性需要实际验证。当前导出量为力；完整来源、时间和坐标信息随数据保存。</p>
<button onclick="this.closest('dialog').close()">关闭</button></dialog></main>
<script>const values={payload};
document.getElementById('axis').onchange=e=>Plotly.restyle('forces',{{visible:[0,1,2,3,4,5].map(i=>e.target.value==='all'||i%3===Number(e.target.value))}});
document.getElementById('units').onchange=e=>{{Plotly.restyle('forces',{{y:e.target.value==='N'?values.newtons:values.raw}});Plotly.relayout('forces',{{'yaxis.title.text':'估算力（'+e.target.value+'）'}})}};
</script></body></html>"""
    (folder / "受力估算报告.html").write_text(document, encoding="utf-8")


def export_opensim_bundle(trial: Path, result, settings) -> Path:
    from .forcepose_bridge import result_is_current
    from .forcepose_data import file_hash
    from .mot import read_mot
    from .results_export import _copy_opensim_geometry

    if not result_is_current(trial, settings, result):
        raise ValueError("输入或设置已变化，请重新估算后再导出。")
    metadata = json.loads(result.metadata_path.read_text(encoding="utf-8"))
    export_root = result.output_dir / "OpenSim数据"
    export_root.mkdir(exist_ok=True)
    bundle = Path(tempfile.mkdtemp(prefix="export_", dir=export_root))
    for filename in metadata["force_files"]:
        source = (result.output_dir / filename).resolve()
        source.relative_to(result.output_dir.resolve())
        shutil.copy2(source, bundle / source.name)
    shutil.copy2(result.metadata_path, bundle / "metadata.json")
    kinematics = trial / "kinematics"
    motion_files, model_files, motion_timing = [], [], []
    copied_sources = {}
    for extension, records in (("*.mot", motion_files), ("*.osim", model_files)):
        for path in sorted(kinematics.glob(extension)):
            shutil.copy2(path, bundle / path.name)
            records.append(path.name)
            copied_sources[str(path)] = file_hash(bundle / path.name)
            if path.suffix == ".mot":
                table = read_mot(bundle / path.name).frame
                times = np.asarray(table["time"], dtype=float)
                if not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
                    raise ValueError("现有运动文件时间信息无效，请先重新生成动作分析结果。")
                shared_clock = metadata["time_basis"] == "pose2sim_frame_numbers" and any(
                    Path(name).suffix.lower() == ".trc" for name in metadata.get("time_reference_files", []))
                overlaps = []
                if shared_clock:
                    for segment in metadata["segments"]:
                        start, end = max(float(times[0]), segment["start"]), min(float(times[-1]), segment["end"])
                        if start <= end:
                            overlaps.append([start, end])
                motion_timing.append({"file": path.name, "start": float(times[0]), "end": float(times[-1]),
                                      "shared_time_reference_confirmed": shared_clock, "overlap_intervals": overlaps})
    if model_files:
        _copy_opensim_geometry(bundle)
        for geometry in [trial / "Geometry", kinematics / "Geometry"]:
            if geometry.is_dir():
                shutil.copytree(geometry, bundle / "Geometry", dirs_exist_ok=True)
    if not result_is_current(trial, settings, result) or any(file_hash(Path(path)) != digest for path, digest in copied_sources.items()):
        raise ValueError("整理过程中项目资料发生变化，请重新导出。")
    record = {"motion_files": motion_files, "model_files": model_files,
              "force_files": metadata["force_files"], "time_basis": metadata["time_basis"],
              "motion_timing": motion_timing, "source_sha256": copied_sources,
              "opensim_ground_registered": False, "available_quantities": ["force"]}
    (bundle / "bundle.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    (bundle / "OpenSim_查看说明.txt").write_text(
        "OpenSim 数据包\n\n1. 在 OpenSim 中打开身体模型，加载同名运动文件。\n"
        "2. 在 Plot 工具中加载 forcepose_forces 开头的文件，横轴选 time，纵轴选力分量。\n"
        "3. 每个文件对应一个连续有效片段，单位为 N。不要跨缺失片段插值。\n"
        "4. 力保留 ForcePose 官方坐标定义；坐标配准、时间来源见 metadata.json。\n"
        "数据内容：六路估算力；未提供压力中心和接触力矩。\n",
        encoding="utf-8",
    )
    return bundle
