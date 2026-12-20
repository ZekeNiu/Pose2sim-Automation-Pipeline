"""Standalone worker; only the isolated ForcePose environment imports torch."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch

if __package__:
    from .forcepose_artifacts import MODEL_SHA256, MODEL_SIZE, SOURCE_SHA256, verify_file
else:
    from forcepose_artifacts import MODEL_SHA256, MODEL_SIZE, SOURCE_SHA256, verify_file


LEFT = [1, 3, 5, 7, 9, 11, 13, 15]
RIGHT = [2, 4, 6, 8, 10, 12, 14, 16]


def load_model(repo: Path, weights: Path):
    verify_file(weights, MODEL_SIZE, MODEL_SHA256)
    source = repo / "common" / "model_poseformer.py"
    digest = hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if digest != SOURCE_SHA256:
        raise RuntimeError("ForcePose 程序与已验证版本不一致，请修复组件。")
    spec = importlib.util.spec_from_file_location("forcepose_official_model", source)
    if spec is None or spec.loader is None:
        raise RuntimeError("ForcePose 模型程序不完整，请安装或修复组件。")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.PoseTransformer(num_frame=81, num_joints=17, in_chans=2, embed_dim_ratio=32,
                                  depth=4, num_heads=8, mlp_ratio=2., qkv_bias=True,
                                  qk_scale=None, drop_path_rate=0, pred_force=True, multitask=False)
    # Original checkpoints also contain NumPy RNG state. Allow only these known data types.
    with torch.serialization.safe_globals([
        np.random._pickle.__randomstate_ctor, np.random.RandomState,
        np.core.multiarray._reconstruct, np.ndarray, np.dtype,
        type(np.dtype("uint32")), type(np.dtype("float64")),
    ]):
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    state = checkpoint.get("model_pos")
    if not isinstance(state, dict):
        raise ValueError("模型包中没有官方力估算参数，请使用正确的官方模型。")
    state = {key.removeprefix("module."): value for key, value in state.items()}
    # The pinned t2 checkpoint also contains a scoring head, unused by the
    # released inference class. Unlike upstream strict=False, allow only these
    # four surplus tensors. All model parameters, including head_grf, must match.
    unused = {"head_score.0.weight", "head_score.0.bias", "head_score.1.weight", "head_score.1.bias"}
    if state.keys() - model.state_dict().keys() != unused:
        raise ValueError("模型参数与已核对的二维受力模型版本不符。")
    for key in unused:
        del state[key]
    model.load_state_dict(state, strict=True)
    return model.eval()


def predict(model, coordinates: np.ndarray, segments: np.ndarray, device: str, progress=None) -> np.ndarray:
    if coordinates.ndim != 3 or coordinates.shape[1:] != (17, 2) or not np.isfinite(coordinates).all():
        raise ValueError("输入姿态格式无效。")
    if segments.shape != (len(coordinates),):
        raise ValueError("片段编号不完整。")
    torch.set_num_threads(min(8, torch.get_num_threads()))
    model = model.to(device)
    output = np.empty((len(coordinates), 6), dtype=np.float32)
    batch_size = 32 if device == "cuda" else 16
    done = 0
    with torch.inference_mode():
        for segment in np.unique(segments):
            indices = np.flatnonzero(segments == segment)
            if len(indices) < 81 or np.any(np.diff(indices) != 1):
                raise ValueError("有效片段长度不足或不连续。")
            padded = np.pad(coordinates[indices], ((40, 40), (0, 0), (0, 0)), mode="edge")
            for start in range(0, len(indices), batch_size):
                count = min(batch_size, len(indices) - start)
                batch = np.stack([padded[i:i + 81] for i in range(start, start + count)])
                inputs = torch.from_numpy(batch).to(device)
                flipped = inputs.clone()
                flipped[..., 0] *= -1
                flipped[:, :, LEFT + RIGHT, :] = flipped[:, :, RIGHT + LEFT, :].clone()
                original = model(inputs)
                mirrored = model(flipped)
                mirrored = torch.cat([mirrored[..., 3:], mirrored[..., :3]], dim=-1)
                prediction = ((original + mirrored) / 2).squeeze(1).cpu().numpy()
                if prediction.shape != (count, 6) or not np.isfinite(prediction).all():
                    raise RuntimeError("模型输出异常，请检查模型包及输入资料。")
                output[indices[start:start + count]] = prediction
                done += count
                if progress:
                    progress(done, len(coordinates))
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    if args.check:
        import timm
        import einops
        if args.weights.is_file():
            load_model(args.repo, args.weights)
        print(json.dumps({"python": sys.version.split()[0], "torch": torch.__version__,
                          "timm": timm.__version__, "einops": einops.__version__,
                          "cuda": torch.cuda.is_available(), "weights": args.weights.is_file()}))
        return 0
    if not args.input or not args.output:
        parser.error("--input and --output are required")
    model = load_model(args.repo, args.weights)
    with np.load(args.input, allow_pickle=False) as data:
        coordinates, segments = data["coordinates"], data["segments"]
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device
    def progress(done, total):
        print(f"FORCEPOSE_PROGRESS {done}/{total}", flush=True)
    try:
        result = predict(model, coordinates, segments, device, progress)
    except RuntimeError:
        if args.device != "auto" or device != "cuda":
            raise
        print("显卡推理未完成，改用 CPU 重新计算。", flush=True)
        device = "cpu"
        model = model.cpu()
        torch.cuda.empty_cache()
        result = predict(model, coordinates, segments, device, progress)
    np.savez_compressed(args.output, forces_n_per_kg=result, device=np.array(device))
    print(f"ForcePose 推理完成，使用 {device.upper()}。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
