from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil
import tempfile

import numpy as np
import pandas as pd

from .forcepose_data import PreparedPose, file_hash
from .lab_force import CHANNELS, ForceSeries, force_payload, force_summary, read_samples, total_columns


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


def _motion_hashes(video: Path) -> dict[str, str]:
    """Bind playback to the motion files present when this result was produced."""
    trial = video.parent.parent if video.parent.name == "videos" else video.parent
    result = {}
    for path in sorted((trial / "kinematics").glob("*.mot")):
        try:
            if path.resolve() == path:
                result[path.name] = file_hash(path)
        except OSError:
            continue  # An unreadable motion disables only that pairing.
    return result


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
    metadata = dict(metadata, force_files=sto_files, mass_kg=mass, csv_sha256=file_hash(folder / "力时序.csv"))
    if "source_video" in metadata:
        metadata["motion_sha256"] = _motion_hashes(Path(metadata["source_video"]))
    (folder / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    _write_reports(folder, metadata, prepared.metadata["segments"])


def _write_reports(folder: Path, metadata: dict, segments: list) -> None:
    """Use the same saved precision, units and layout for new and earlier results."""
    frame = pd.read_csv(folder / "力时序.csv", encoding="utf-8-sig", float_precision="round_trip")
    newtons = frame[[f"{ch}_N" for ch in CHANNELS]].to_numpy()
    per_kg = frame[[f"{ch}_N_per_kg" for ch in CHANNELS]].to_numpy()
    intervals = [(s["start"], s["end"]) for s in segments]
    ids = frame["segment"].to_numpy()
    starts = [0, *(np.flatnonzero(np.diff(ids)) + 1).tolist()]
    camera = str(metadata.get("settings", {}).get("camera", ""))
    data = force_payload(camera, metadata["mass_kg"], frame["time_seconds"].to_numpy(), newtons, per_kg,
                         ids, frame["source_frame"].to_numpy(), frame["uses_edge_padding"].to_numpy(),
                         starts, intervals)
    for name, values in total_columns(data):
        frame[name] = values
    with pd.ExcelWriter(folder / "受力估算.xlsx", engine="openpyxl") as writer:
        pd.DataFrame(force_summary(data)).to_excel(writer, sheet_name="地面反作用力估算", index=False)
        frame.to_excel(writer, sheet_name="力时序", index=False)
        pd.DataFrame(segments).to_excel(writer, sheet_name="有效片段", index=False)
        def excel_value(value):
            text = json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else str(value)
            return text if len(text) <= 32000 else "完整清单见原始结果目录中的 metadata.json。"
        pd.DataFrame([{"项目": key, "内容": excel_value(value)}
                      for key, value in metadata.items()]).to_excel(writer, sheet_name="处理记录", index=False)
        for sheet in writer.book.worksheets:
            for row in sheet.iter_rows():
                for cell in row:
                    if cell.data_type == "f":
                        cell.data_type = "s"
            sheet.freeze_panes = "A2"
            sheet.auto_filter.ref = sheet.dimensions
            for column in sheet.columns:
                sheet.column_dimensions[column[0].column_letter].width = min(48, max(18, len(str(column[0].value)) + 2))
    (folder / "受力估算报告.html").write_text(_force_page(data), encoding="utf-8")


def export_saved_reports(data: ForceSeries) -> Path:
    """Rebuild a standalone report from a validated measurement, without running inference."""
    from .forcepose_bridge import OUTPUTS_DIR

    result = data.result
    run = result.output_dir
    root = run.parent / "独立报告"
    if (not run.is_relative_to(OUTPUTS_DIR) or run.resolve() != run or root == run or root.resolve() != root
            or result.metadata_path != run / "metadata.json"):
        raise ValueError("受力记录或导出目录无效。")
    table = run / "力时序.csv"
    try:
        if table.resolve() != table or result.metadata_path.resolve() != result.metadata_path:
            raise ValueError
        meta = json.loads(result.metadata_path.read_text(encoding="utf-8"))
        csv_digest = file_hash(table)
        saved = read_samples(result, meta)
        if (saved.settings != data.settings or Path(meta["source_video"]).name != data.settings.camera
                or tuple(meta["force_channels"]) != CHANNELS or run.parent.name != Path(data.settings.camera).stem
                or not all(np.array_equal(getattr(saved, key), getattr(data, key), equal_nan=True)
                           for key in ("times", "segments", "source_frames", "edge", "newtons", "per_kg"))):
            raise ValueError
        digests = {run / name: file_hash(run / name) for name in meta["force_files"]}
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError, csv.Error) as exc:
        raise ValueError("受力记录已变化或不完整，请重新读取后导出。") from exc

    # Stage the complete set before publishing. Older HTML and Excel files can
    # remain open in the viewer, and the measurement directory stays untouched.
    root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="", dir=root) as temp:
        folder = Path(temp) / run.name
        folder.mkdir()
        shutil.copyfile(table, folder / table.name)
        if file_hash(folder / table.name) != csv_digest:
            raise ValueError("导出期间受力记录发生变化，请重新读取后导出。")
        _write_reports(folder, meta, meta["segments"])
        if (file_hash(table) != csv_digest or json.loads(result.metadata_path.read_text(encoding="utf-8")) != meta
                or any(file_hash(path) != expected for path, expected in digests.items())):
            raise ValueError("导出期间受力记录发生变化，请重新读取后导出。")
        destination = root / f"{run.name}_{Path(temp).name}"
        folder.rename(destination)
    return destination / "受力估算报告.html"


def _force_page(data):
    from plotly.offline import get_plotlyjs

    samples = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    page = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<link rel="icon" href="data:,">
<title>MotionLab · 地面反作用力估算</title><style>
*{box-sizing:border-box}body{margin:0;color:#242522;background:#f5f6f4;font:15px/1.65 "Segoe UI","Microsoft YaHei UI",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1160px;margin:26px auto;padding-inline:20px}h1{font-size:25px;margin:0}h2{font-size:18px;margin:0}
.muted,small{color:#656a65}.toolbar,.switch,#peaks,nav{display:flex;gap:16px;align-items:center;flex-wrap:wrap}
.toolbar{margin:18px 0}section{padding:20px 24px;border:1px solid #e5e8e4;background:white;border-radius:16px;box-shadow:0 3px 12px #1c241e08}
button,a{font:inherit}button{padding:6px 11px;cursor:pointer;background:white;color:#292e2b;border:1px solid #dedfdb;border-radius:7px}
.switch{padding:3px;gap:1px;border-radius:9px;background:#eff1ee}
.switch button{font-size:14px;border:0;background:transparent;color:#4c514c}
button:hover,.switch button:hover{background:#e2e6e1}.switch button[aria-pressed=true]{background:#292e2b;color:white;font-weight:600}
a{color:#155f97}nav{margin:18px 0}#forces{min-height:380px}
#peaks{gap:9px}#peaks button{display:flex;gap:15px;align-items:baseline;padding:8px 12px;background:#f6f7f5;border:0;flex-wrap:wrap}
#peaks button:hover{background:#e9eeea}#peaks strong{font-size:18px}
summary{font-weight:600;cursor:pointer}.grid{overflow:auto;max-height:390px}
table{width:100%;border-collapse:collapse;white-space:nowrap;font-size:13px}td,th{text-align:right;padding:9px;border-bottom:1px solid #e5e8e4}
th{background:#f6f6f3;position:sticky;top:0}td button{padding:0;border:none;color:#155f97;background:none}tr:hover,tr.active{background:#eaf1ef}
dialog{width:600px;max-width:92vw;max-height:85vh;overflow:auto;border:1px solid #ccd5db;border-radius:12px;padding:24px}
@media(max-width:600px){main{padding-inline:10px}h1{font-size:22px}.toolbar{gap:8px}section{padding:12px}.switch button{padding-inline:7px}}
</style></head><body><main>
<h1>地面反作用力估算</h1><p class="muted" id="info"></p>
<section><div class="toolbar">
<div class="switch" id="axis" role="group" aria-label="受力方向">
<button value="1" aria-pressed="true">垂直 Y</button><button value="0" aria-pressed="false">内外侧 X</button><button value="2" aria-pressed="false">前后 Z</button><button value="all" aria-pressed="false">全部方向</button>
</div>
<div class="switch" id="mode" role="group" aria-label="受力显示">
<button value="sides" aria-pressed="true">分侧</button><button value="total" aria-pressed="false">总力</button>
</div>
<div class="switch" id="units" role="group" aria-label="受力单位">
<button value="N" aria-pressed="true">N</button><button value="N/kg" aria-pressed="false">N/kg</button>
</div>
<button onclick="document.getElementById('help').showModal()">数据说明</button></div>
<div id="peaks"></div><div id="forces"></div>
<details><summary>受力明细　<span class="muted" id="unit"></span></summary>
<div class="toolbar"><button id="previous">上一页</button><span class="muted" id="page"></span><button id="next">下一页</button></div>
<div class="grid"><table><thead><tr>
<th>时间 · s</th><th>Fx1</th><th>Fy1</th><th>Fz1</th><th>Fx2</th><th>Fy2</th><th>Fz2</th>
<th>总力 X</th><th>总力 Y</th><th>总力 Z</th><th>片段</th><th>原帧</th><th>补帧</th>
</tr></thead><tbody id="rows"></tbody></table></div>
</details></section>
<nav><a href="受力估算.xlsx">Excel 报告</a><a href="力时序.csv">力时序数据</a></nav>
<dialog id="help"><h2>数据说明</h2>
<p>ForcePose 通过单机位视频估算地面反作用力。1、2 分别对应模型的左侧、右侧测力台。总力为同一时刻两侧沿所选方向的分量之和。</p>
<p>Y 为垂直方向，X 为内外侧方向，Z 为前后方向。N 表示牛顿，N/kg 表示按体重归一化的力。</p>
<p>各片段独立估算。补帧标记表示该时刻的计算窗口包含片段边缘的填充样本。</p>
<button onclick="this.closest('dialog').close()">关闭</button></dialog></main>
<script>@@PLOTLY@@</script>
<script type="application/json" id="samples">@@SAMPLES@@</script>
<script>
"use strict";
const $=id=>document.getElementById(id),f=JSON.parse($('samples').textContent);
const sec=t=>t.toFixed(3)+' s',option=id=>$(id).querySelector('[aria-pressed=true]').value;
const starts=new Set(f.starts),pageSize=40;
let current=null,page=0;
$('info').textContent=[f.camera,f.mass_kg+' kg',f.times.length+' 个采样点',f.starts.length+' 个片段',sec(f.times[0])+' – '+sec(f.times.at(-1))].filter(Boolean).join('　·　');
function values(total){
 const n=option('units')==='N';
 return total?(n?f.totals:f.totals_per_kg):(n?f.newtons:f.per_kg)
}
function locate(i){
 current=i;
 const x=f.times[i];
 const shapes=[{type:'line',xref:'x',yref:'paper',x0:x,x1:x,y0:0,y1:1,line:{color:'#707972',width:1,dash:'dot'}}];
 for(const trace of $('forces').data){
  const j=trace.x.indexOf(x);
  if(j>=0&&trace.visible!=='legendonly')shapes.push({type:'circle',xref:'x',yref:'y',
   xsizemode:'pixel',ysizemode:'pixel',xanchor:x,yanchor:trace.y[j],x0:-4,x1:4,y0:-4,y1:4,
   fillcolor:trace.line.color,line:{color:'white',width:1.3}})
 }
 Plotly.relayout('forces',{shapes});
 Plotly.Fx.hover('forces',{xval:x});renderRows(Math.floor(i/pageSize))
}
function graph(){
 const total=option('mode')==='total',axis=option('axis'),unit=option('units'),rows=values(total),traces=[];
 $('peaks').replaceChildren();
 for(const a of (axis==='all'?[1,0,2]:[Number(axis)]))for(let j=0;j<(total?1:2);j++){
  const c=a+3*j,i=(total?f.total_peaks:f.peaks)[c],direction=['内外侧','垂直','前后'][a];
  const name=total?direction+'总力':(j?'右侧估算':'左侧估算')+' · '+direction+'力';
  const color=axis==='all'?[['#745890','#b34171'],['#236593','#9a5829'],['#157664','#858119']][a][j]:(j?'#9a5829':'#236593');
  const x=[],y=[];
  rows.forEach((row,k)=>{if(k&&starts.has(k)){x.push(null);y.push(null)}x.push(f.times[k]);y.push(row[c])});
  traces.push({x,y,name,type:'scatter',mode:'lines',connectgaps:false,line:{color,width:2.2},
   hovertemplate:'%{x:.3f} s　%{y:.3f} '+unit+'<extra>%{fullData.name}</extra>'});
  const button=document.createElement('button'),value=document.createElement('strong'),time=document.createElement('small');
  button.textContent=name+(a===1?'峰值':'最大值');button.style.color=color;
  value.textContent=rows[i][c].toFixed(unit==='N'?2:3)+' '+unit;time.textContent=sec(f.times[i]);
  button.append(value,time);button.onclick=()=>locate(i);$('peaks').append(button)
 }
 Plotly.react('forces',traces,{height:435,margin:{l:62,r:15,t:22,b:72},font:{family:'Microsoft YaHei UI, sans-serif',size:13},
  xaxis:{title:{text:'时间（s）'},gridcolor:'#eff1ee'},yaxis:{title:{text:'估算力（'+unit+'）'},gridcolor:'#e6e9e5'},
  hovermode:'x unified',legend:{orientation:'h',y:-.2},showlegend:true},{responsive:true,displaylogo:false})
}
function renderRows(next){
 const pages=Math.ceil(f.times.length/pageSize),raw=values(false),total=values(true);
 page=Math.max(0,Math.min(pages-1,next));
 $('page').textContent=(page+1)+' / '+pages;$('unit').textContent=option('units');
 $('previous').disabled=page===0;$('next').disabled=page===pages-1;
 $('rows').replaceChildren();
 for(let i=page*pageSize;i<Math.min(f.times.length,(page+1)*pageSize);i++){
  const tr=document.createElement('tr'),button=document.createElement('button');
  if(i===current)tr.className='active';
  button.textContent=f.times[i].toFixed(3);button.onclick=()=>{locate(i);$('forces').scrollIntoView({block:'center'})};
  tr.insertCell().append(button);
  for(const value of [...raw[i],...total[i]])tr.insertCell().textContent=value.toFixed(3);
  tr.insertCell().textContent=f.segments[i];tr.insertCell().textContent=f.source_frames[i]?.toFixed(2)??'—';
  tr.insertCell().textContent=f.edge[i]?'是':'';$('rows').append(tr)
 }
 $('rows').closest('.grid').scrollTop=0
}
$('previous').onclick=()=>renderRows(page-1);$('next').onclick=()=>renderRows(page+1);
for(const group of document.querySelectorAll('.switch'))for(const button of group.children){
 button.onclick=()=>{
  for(const b of group.children)b.setAttribute('aria-pressed',String(b===button));
  current=null;graph();renderRows(page)
 }
}
graph();renderRows(0);
$('forces').on('plotly_click',event=>{
 const i=f.times.indexOf(event.points[0]?.x);
 if(i>=0)locate(i)
});
</script></body></html>"""
    return page.replace("@@PLOTLY@@", get_plotlyjs()).replace("@@SAMPLES@@", samples)


def export_opensim_bundle(trial: Path, result, settings) -> Path:
    from .forcepose_bridge import result_is_current
    from .lab_force import load_force, motion_intervals
    from .mot import read_mot
    from .results_export import _copy_opensim_geometry

    metadata = json.loads(result.metadata_path.read_text(encoding="utf-8"))

    def checked_samples():
        if "adapter_version" in metadata:
            series = load_force(trial, settings)
            if series and series.current and series.result == result:
                return series
        elif result_is_current(trial, settings, result):
            # Unversioned exports can still be read, but lack a verified shared clock.
            return read_samples(result, metadata)
        raise ValueError("输入、设置或受力文件已变化，请核对后再导出。")

    samples = checked_samples()
    export_root = result.output_dir / "OpenSim数据"
    export_root.mkdir(exist_ok=True)
    bundle = Path(tempfile.mkdtemp(prefix="export_", dir=export_root))
    copied_sources = {}
    for filename in [*metadata["force_files"], "metadata.json"]:
        source = (result.output_dir / filename).resolve()
        source.relative_to(result.output_dir.resolve())
        shutil.copy2(source, bundle / source.name)
        copied_sources[str(source)] = file_hash(bundle / source.name)
    kinematics = trial / "kinematics"
    motion_files, model_files, motion_timing = [], [], []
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
                overlaps = motion_intervals(trial, samples, metadata, path)
                motion_timing.append({"file": path.name, "start": float(times[0]), "end": float(times[-1]),
                                      "shared_time_reference_confirmed": bool(overlaps), "overlap_intervals": overlaps})
    if model_files:
        _copy_opensim_geometry(bundle)
        for geometry in [trial / "Geometry", kinematics / "Geometry"]:
            if geometry.is_dir():
                shutil.copytree(geometry, bundle / "Geometry", dirs_exist_ok=True)
    checked_samples()
    if (json.loads((bundle / "metadata.json").read_text(encoding="utf-8")) != metadata
            or any(file_hash(Path(path)) != digest for path, digest in copied_sources.items())):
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
