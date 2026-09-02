"""Deterministic window/flip algorithm test, NOT pretrained model acceptance."""
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pose2sim_pipeline_gui.forcepose_worker import LEFT, RIGHT, predict


class CenterProbe(torch.nn.Module):
    def forward(self, batch):
        center = batch[:, 40]
        return torch.stack([center[:, 1, 0], center[:, 3, 1], center[:, 5, 0],
                            center[:, 2, 0], center[:, 4, 1], center[:, 6, 0]], dim=1).unsqueeze(1)


def main():
    rng = np.random.default_rng(142)
    coordinates = rng.normal(size=(190, 17, 2)).astype(np.float32)
    segments = np.r_[np.zeros(90), np.ones(100)].astype(np.int32)
    model = CenterProbe().eval()
    expected = []
    # Reproduce the official full-sequence padding and window construction.
    for part in [coordinates[:90], coordinates[90:]]:
        padded = np.pad(part, ((40, 40), (0, 0), (0, 0)), mode="edge")
        windows = torch.from_numpy(np.stack([padded[i:i + 81] for i in range(len(part))]))
        mirrored = windows.clone()
        mirrored[:, :, :, 0] *= -1
        mirrored[:, :, LEFT + RIGHT, :] = mirrored[:, :, RIGHT + LEFT, :].clone()
        original, flipped = model(windows), model(mirrored)
        flipped[:, :, :3], flipped[:, :, 3:] = flipped[:, :, 3:].clone(), flipped[:, :, :3].clone()
        expected.append(((original + flipped) / 2).squeeze(1).numpy())
    expected = np.concatenate(expected)
    cpu = predict(model, coordinates, segments, "cpu")
    np.testing.assert_array_equal(cpu, expected)
    # Center-frame Y channels must align exactly, without a 40-frame shift.
    np.testing.assert_array_equal(cpu[:, 1], coordinates[:, 3, 1])
    np.testing.assert_array_equal(cpu[:, 4], coordinates[:, 4, 1])
    if torch.cuda.is_available():
        gpu = predict(model, coordinates, segments, "cuda")
        np.testing.assert_allclose(gpu, cpu, atol=1e-6, rtol=1e-6)
        print("Deterministic window probe: CPU/GPU match; no checkpoint used.")
    else:
        print("Deterministic window probe: CPU pass; GPU unavailable; no checkpoint used.")


if __name__ == "__main__":
    main()
