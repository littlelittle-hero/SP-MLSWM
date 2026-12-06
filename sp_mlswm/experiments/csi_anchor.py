"""Real-channel anchor on the SCA-LLM UMa/UMi CSI corpus (30 km/h, SNR 10 dB).

Task: 24-step history -> 6-step future CSI, per-sample power normalization and
AWGN exactly as in the SCA-LLM loader.  Variants: independent, shared, and
shared+private (ours), plus LSTM/GRU baselines.  Reported NMSE follows
||yhat-y||^2 / ||y||^2 on normalized test targets.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, r"D:\1111")

from sp_mlswm.models.layers import HybridTemporalEncoder, LinkAdapter

DATA = Path(r"D:\1111\data_public")
OUT = Path(r"D:\1111\runs\csi_anchor.json")
HIDDEN = 128
EPOCHS = 40
BATCH = 128
SEEDS = (42, 43, 44)
SEQ, PRED = 24, 6
FEATURES = 32


def load_domain(domain: str) -> dict[str, np.ndarray]:
    payload = np.load(DATA / f"csi_{domain}.npz")
    return {key: payload[key] for key in ("train", "validation", "test")}


class CSIWindows(torch.utils.data.Dataset):
    def __init__(self, array: np.ndarray, training: bool, seed: int = 0) -> None:
        self.array = array
        self.training = training
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.array)

    def __getitem__(self, index: int):
        sample = self.array[index].astype(np.float64)  # (30, 32)
        channel = sample[:, :16] + 1j * sample[:, 16:]
        history, future = channel[:SEQ], channel[SEQ:]
        snr = float(self.rng.uniform(0.0, 20.0)) if self.training else 10.0
        power = np.mean(np.abs(history) ** 2)
        noise_power = power * 10 ** (-snr / 10.0)
        noise_std = np.sqrt(noise_power / 2.0)
        history = history + noise_std * (
            self.rng.standard_normal(history.shape) + 1j * self.rng.standard_normal(history.shape)
        )
        norm = np.sqrt(np.mean(np.abs(history) ** 2))
        history = history / norm
        future = future / norm
        x = np.concatenate([history.real, history.imag], axis=-1).astype(np.float32)
        y = np.concatenate([future.real, future.imag], axis=-1).astype(np.float32)
        return torch.from_numpy(x), torch.from_numpy(y)


class DualWindows(torch.utils.data.Dataset):
    def __init__(self, first: CSIWindows, second: CSIWindows) -> None:
        self.items = [first, second]

    def __len__(self) -> int:
        return sum(len(item) for item in self.items)

    def __getitem__(self, index: int):
        first_count = len(self.items[0])
        domain = 0 if index < first_count else 1
        x, y = self.items[domain][index if domain == 0 else index - first_count]
        return x, y, domain


class Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.adapter = LinkAdapter(FEATURES, HIDDEN, 0.1)
        self.temporal = HybridTemporalEncoder(HIDDEN, 0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.temporal(self.adapter(x)).mean(dim=1)


class Decoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(HIDDEN, HIDDEN), nn.GELU(), nn.LayerNorm(HIDDEN)
        )
        self.head = nn.Linear(HIDDEN, PRED * FEATURES)

    def forward(self, token: torch.Tensor) -> torch.Tensor:
        return self.head(self.trunk(token)).view(-1, PRED, FEATURES)


class SharedCSI(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()
        self.domain = nn.Embedding(2, HIDDEN)

    def forward(self, x: torch.Tensor, domain: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x) + self.domain(domain))


class SharedPrivateCSI(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = Encoder()
        self.base = Decoder()
        self.residual = nn.ModuleList([Decoder() for _ in range(2)])
        self.gates = nn.ModuleList([nn.Linear(HIDDEN, 1) for _ in range(2)])
        for module in self.residual:
            nn.init.zeros_(module.head.weight)
            nn.init.zeros_(module.head.bias)
        self.domain = nn.Embedding(2, HIDDEN)

    def forward(self, x: torch.Tensor, domain: torch.Tensor) -> torch.Tensor:
        token = self.encoder(x) + self.domain(domain)
        base = self.base(token)
        correction = torch.zeros_like(base)
        for index in range(2):
            mask = (domain == index).float().unsqueeze(-1).unsqueeze(-1)
            correction = correction + mask * (
                torch.sigmoid(self.gates[index](token)).unsqueeze(-1)
                * self.residual[index](token)
            )
        return base + correction


class IndependentCSI(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoders = nn.ModuleList([Encoder() for _ in range(2)])
        self.decoders = nn.ModuleList([Decoder() for _ in range(2)])

    def forward(self, x: torch.Tensor, domain: torch.Tensor) -> torch.Tensor:
        output = torch.zeros(len(x), PRED, FEATURES, device=x.device)
        for index in range(2):
            mask = (domain == index).float().unsqueeze(-1).unsqueeze(-1)
            output = output + mask * self.decoders[index](self.encoders[index](x))
        return output


class RecurrentCSI(nn.Module):
    def __init__(self, kind: str) -> None:
        super().__init__()
        rnn = nn.LSTM if kind == "LSTM" else nn.GRU
        self.rnn = rnn(FEATURES, 128, num_layers=2, batch_first=True, dropout=0.1)
        self.head = nn.Linear(128, PRED * FEATURES)

    def forward(self, x: torch.Tensor, domain: torch.Tensor | None = None) -> torch.Tensor:
        output, _ = self.rnn(x)
        return self.head(output[:, -1]).view(-1, PRED, FEATURES)


def train_model(model, loader, epochs=EPOCHS, lr=1e-3) -> None:
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    model.train()
    for _ in range(epochs):
        for x, y, domain in loader:
            x, y, domain = x.cuda(), y.cuda(), domain.cuda()
            optimizer.zero_grad()
            loss = loss_fn(model(x, domain), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()


@torch.no_grad()
def evaluate(model, loader) -> float:
    model.eval()
    error = 0.0
    power = 0.0
    for x, y, domain in loader:
        x, y, domain = x.cuda(), y.cuda(), domain.cuda()
        prediction = model(x, domain)
        error += float(((prediction - y) ** 2).sum())
        power += float((y**2).sum())
    return error / max(power, 1e-12)


def main() -> None:
    domains = {name: load_domain(name) for name in ("UMa", "UMi")}
    seed_rows = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        np.random.seed(seed)
        train = [CSIWindows(domains[name]["train"], True, seed) for name in ("UMa", "UMi")]
        validation = [CSIWindows(domains[name]["validation"], False) for name in ("UMa", "UMi")]
        test = [CSIWindows(domains[name]["test"], False) for name in ("UMa", "UMi")]
        dual_train = torch.utils.data.DataLoader(
            DualWindows(*train), batch_size=BATCH, shuffle=True, num_workers=0
        )
        dual_validation = torch.utils.data.DataLoader(
            DualWindows(*validation), batch_size=BATCH, num_workers=0
        )
        dual_test = [
            torch.utils.data.DataLoader(
                DualWindows(test[index], test[index]), batch_size=BATCH, num_workers=0
            )
            for index in range(2)
        ]

        # Shared / shared+private
        for label, model in (
            ("shared", SharedCSI().cuda()),
            ("shared_private", SharedPrivateCSI().cuda()),
        ):
            train_model(model, dual_train)
            scores = []
            for index, name in enumerate(("UMa", "UMi")):
                loader = torch.utils.data.DataLoader(
                    _DomainWrapper(test[index], index), batch_size=BATCH, num_workers=0
                )
                scores.append(evaluate(model, loader))
            seed_rows.append({"seed": seed, "model": label, "UMa": scores[0], "UMi": scores[1]})
            print(label, seed, [round(value, 5) for value in scores])

        # Independent and recurrent baselines: one model per domain
        for label in ("independent", "LSTM", "GRU"):
            scores = []
            for index, name in enumerate(("UMa", "UMi")):
                model = (
                    IndependentCSI().cuda()
                    if label == "independent"
                    else RecurrentCSI(label).cuda()
                )
                single_train = torch.utils.data.DataLoader(
                    _DomainWrapper(train[index], index), batch_size=BATCH, shuffle=True
                )
                train_model(model, single_train)
                loader = torch.utils.data.DataLoader(
                    _DomainWrapper(test[index], index), batch_size=BATCH
                )
                scores.append(evaluate(model, loader))
            seed_rows.append({"seed": seed, "model": label, "UMa": scores[0], "UMi": scores[1]})
            print(label, seed, [round(value, 5) for value in scores])

    summary = {}
    for label in ("independent", "shared", "shared_private", "LSTM", "GRU"):
        entries = [row for row in seed_rows if row["model"] == label]
        summary[label] = {
            "UMa_mean": float(np.mean([row["UMa"] for row in entries])),
            "UMa_std": float(np.std([row["UMa"] for row in entries])),
            "UMi_mean": float(np.mean([row["UMi"] for row in entries])),
            "UMi_std": float(np.std([row["UMi"] for row in entries])),
            "seeds": len(entries),
        }
    OUT.write_text(json.dumps({"summary": summary, "rows": seed_rows}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("written", OUT)


class _DomainWrapper(torch.utils.data.Dataset):
    def __init__(self, dataset: CSIWindows, domain: int) -> None:
        self.dataset = dataset
        self.domain = domain

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        x, y = self.dataset[index]
        return x, y, self.domain


if __name__ == "__main__":
    main()
