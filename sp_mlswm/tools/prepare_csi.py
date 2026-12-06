"""Prepare the SCA-LLM UMa/UMi CSI corpus for the real-channel anchor.

Data: channel_data/2.4GHz/{UMa,UMi}_NLOS/*.mat (HDF5, shape 13 x 1000 x 30 x 12 x 4 x 4).
Velocity index 6 = 30 km/h; all 12 subcarriers; 4x4 MIMO flattened to 16 pairs,
real/imag concatenated to 32 features per time step.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np

ROOT = Path(r"D:\SCA-LLM-main - 副本\channel_data\2.4GHz")
OUT = Path(r"D:\1111\data_public")
VELOCITY = 6


def load(path: Path) -> np.ndarray:
    with h5py.File(path, "r") as handle:
        data = handle["channel_data"][VELOCITY]  # (1000, 30, 12, 4, 4) complex
    real = np.asarray(data["real"], dtype=np.float32).reshape(1000, 30, 12, 16)
    imag = np.asarray(data["imag"], dtype=np.float32).reshape(1000, 30, 12, 16)
    full = np.concatenate([real, imag], axis=-1)  # (1000, 30, 12, 32)
    return full.transpose(0, 2, 1, 3)  # (1000, 12, 30, 32)


for domain in ("UMa", "UMi"):
    folder = "UMa_NLOS" if domain == "UMa" else "UMi_NLOS"
    train = load(ROOT / folder / f"2.4GHz_{domain}_Train.mat")
    test = load(ROOT / folder / f"2.4GHz_{domain}_Test.mat")
    np.savez_compressed(
        OUT / f"csi_{domain}.npz",
        train=train[:800].reshape(-1, 30, 32),
        validation=train[800:].reshape(-1, 30, 32),
        test=test.reshape(-1, 30, 32),
    )
    print(
        domain,
        "train", train[:800].reshape(-1, 30, 32).shape,
        "val", train[800:].reshape(-1, 30, 32).shape,
        "test", test.reshape(-1, 30, 32).shape,
    )
