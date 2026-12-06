"""冒烟测试：数据结构、全部模型前向、物理损失、训练引擎与 main 阶段端到端。

运行::

    python -m unittest sp_mlswm.tests.test_smoke -v
"""

from __future__ import annotations

import json
import shutil
import unittest
import uuid
from pathlib import Path

import numpy as np
import torch

from sp_mlswm.config import load_config
from sp_mlswm.data import (
    EpisodeDataset,
    LinkMaskView,
    MissingView,
    NoisyView,
    build_dataset,
    filter_scenarios,
    split_indices,
    target_stats,
)
from sp_mlswm.experiments import pipeline
from sp_mlswm.losses import gaussian_nll, physics_components, physics_loss, physics_weights
from sp_mlswm.metrics import (
    best_simplex_weights,
    cascade_metrics,
    paired_difference,
    simplex_weights,
)
from sp_mlswm.models import BASELINES, MODEL_SPECS, build_baseline, build_model, build_named_model
from sp_mlswm.runtime import make_loader, move, resolve_device
from sp_mlswm.trainer import evaluate, run_epoch, set_trainable, train

QUICK_OVERRIDES = {
    "data": {"episodes_per_scenario": 20},
    "training": {"seeds": [42], "epochs": 1, "patience": 1},
    "physics": {"warmup_epochs": 1, "private_epochs": 1, "patience": 1},
}

WORKSPACE = Path(__file__).resolve().parents[2]


class SPMLSWMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.runs = WORKSPACE / f"sp_mlswm_test_{uuid.uuid4().hex[:8]}"
        cls.runs.mkdir(parents=True, exist_ok=True)
        cls.config = load_config(overrides=QUICK_OVERRIDES, runs=cls.runs)
        cls.data = build_dataset(cls.config)
        cls.split = split_indices(cls.data, cls.config)
        cls.device = resolve_device(cls.config)
        cls.stats = target_stats(cls.data, cls.split.train, cls.device)
        cls.batch = next(
            iter(
                make_loader(
                    EpisodeDataset(cls.data, cls.split.test[:4]), 4
                )
            )
        )

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.runs, ignore_errors=True)

    # ---------- 数据 ----------
    def test_data_contract(self) -> None:
        self.assertEqual(tuple(self.data.values.shape), (120, 5, 12, 8))
        self.assertEqual(tuple(self.data.targets.shape), (120, 5, 3, 4))
        self.assertEqual(tuple(self.data.physics["snr_db"].shape), (120, 5, 12))
        self.assertEqual(tuple(self.data.adjacency.shape), (120, 5, 5))
        counts = self.split.counts()
        self.assertEqual(counts, {"train": 84, "validation": 18, "test": 18})
        np.testing.assert_array_equal(
            np.intersect1d(self.split.train, self.split.test), np.asarray([], dtype=np.int64)
        )

    def test_physics_fields_are_finite(self) -> None:
        for name, field in self.data.physics.items():
            self.assertTrue(torch.isfinite(field).all(), name)
        self.assertTrue(torch.all(self.data.physics["packet_loss"] >= 0))
        self.assertTrue(torch.all(self.data.physics["packet_loss"] <= 1))

    def test_scenario_filter(self) -> None:
        selected = filter_scenarios(self.split.test, self.data.scenario, [0, 1])
        labels = self.data.scenario[torch.from_numpy(selected)].tolist()
        self.assertTrue(set(labels).issubset({0, 1}))

    # ---------- 模型 ----------
    def test_every_model_forward(self) -> None:
        batch = move(self.batch, self.device)
        for name in MODEL_SPECS:
            model = build_named_model(name, self.config).to(self.device)
            output = model(batch)
            self.assertEqual(tuple(output["links"]["fiber"]["mean"].shape), (4, 3, 4))
            self.assertEqual(tuple(output["shared_representation"].shape), (4, 5, 32))
            if MODEL_SPECS[name].get("physics"):
                self.assertEqual(tuple(output["links"]["fiber"]["physics"]["mean"].shape), (4, 3, 5))
        for name in BASELINES:
            output = build_baseline(name, self.config).to(self.device)(batch)
            self.assertEqual(tuple(output["links"]["mesh"]["mean"].shape), (4, 3, 4))

    def test_shared_representation_ignores_private_inputs(self) -> None:
        model = build_named_model("sp_gated", self.config).to(self.device).eval()
        batch = move(self.batch, self.device)
        base = model(batch)["shared_representation"]
        changed = {**batch, "values": batch["values"].clone()}
        changed["values"][..., 4:] = changed["values"][..., 4:] * 2 - 0.5
        self.assertTrue(torch.allclose(base, model(changed)["shared_representation"], atol=1e-6))

    def test_graph_gates_bounded(self) -> None:
        model = build_named_model("sp_gated", self.config).to(self.device).eval()
        gates = model(move(self.batch, self.device))["graph_gates"]
        self.assertEqual(tuple(gates.shape), (2, 4, 5))
        self.assertTrue(torch.all(gates >= 0) and torch.all(gates <= 1))

    def test_no_graph_has_no_gates(self) -> None:
        model = build_named_model("independent", self.config).to(self.device)
        output = model(move(self.batch, self.device))
        self.assertEqual(output["graph_gates"].numel(), 0)

    def test_pooling_variants(self) -> None:
        batch = move(self.batch, self.device)
        for pooling in ("mean", "last", "mean_last", "attention"):
            config = load_config(
                overrides={"model": {"pooling": pooling}}, runs=self.runs
            )
            model = build_model(config, variant="sp_gated").to(self.device)
            output = model(batch)
            self.assertEqual(tuple(output["links"]["fiber"]["mean"].shape), (4, 3, 4))

    def test_ct_routed_to_shared_encoder(self) -> None:
        """c_t（第 5 列）进共享编码器后：共享表征对私有输入不变、对 c_t 敏感。"""
        config = load_config(
            overrides={
                "model": {
                    "shared_feature_indices": [5],
                    "private_feature_indices": [0, 1, 2, 3, 4, 6, 7],
                }
            },
            runs=self.runs,
        )
        model = build_model(config, variant="sp_gated").to(self.device).eval()
        batch = move(self.batch, self.device)
        base = model(batch)["shared_representation"]

        changed_private = {**batch, "values": batch["values"].clone()}
        changed_private["values"][..., [0, 1, 2, 3, 4, 6, 7]] = 0.123
        self.assertTrue(
            torch.allclose(
                base, model(changed_private)["shared_representation"], atol=1e-6
            )
        )

        changed_common = {**batch, "values": batch["values"].clone()}
        changed_common["values"][..., 5] = changed_common["values"][..., 5] * 2 + 0.1
        self.assertFalse(
            torch.allclose(
                base, model(changed_common)["shared_representation"], atol=1e-6
            )
        )

    def test_predictive_metrics(self) -> None:
        from sp_mlswm.metrics import crps_gaussian, picp, predictive_metrics

        mean = torch.zeros(4, 3, 4)
        logvar = torch.zeros(4, 3, 4)
        target = torch.zeros(4, 3, 4)
        self.assertLess(float(crps_gaussian(mean, logvar, target).mean()), 0.8)
        self.assertGreaterEqual(float(crps_gaussian(mean, logvar, target + 1.0).mean()), 0.0)
        self.assertEqual(float(picp(mean, logvar, target).mean()), 1.0)

        model = build_named_model("sp_gated", self.config).to(self.device)
        loader = make_loader(EpisodeDataset(self.data, self.split.test[:8]), 8)
        metrics = predictive_metrics(model, loader, self.device)
        for key in (
            "average_nmse",
            "average_mae",
            "average_rmse",
            "average_picp90",
            "average_crps",
        ):
            self.assertIsNotNone(metrics[key])
        self.assertGreaterEqual(metrics["average_picp90"], 0.0)
        self.assertLessEqual(metrics["average_picp90"], 1.0)

    def test_auprc(self) -> None:
        from sp_mlswm.metrics import auprc

        probabilities = torch.tensor([0.9, 0.8, 0.2, 0.1])
        labels = torch.tensor([1, 1, 0, 0], dtype=torch.bool)
        self.assertAlmostEqual(float(auprc(probabilities, labels)), 1.0, places=5)

    def test_ablation_switches(self) -> None:
        """A3（无链路嵌入）与 A5（无环境输入）可构造并前向。"""
        batch = move(self.batch, self.device)
        for overrides in (
            {"use_link_embedding": False},
            {"use_environment": False},
            {"use_link_embedding": False, "use_environment": False},
        ):
            config = load_config(overrides={"model": overrides}, runs=self.runs)
            model = build_model(config, variant="sp_gated").to(self.device)
            output = model(batch)
            self.assertEqual(tuple(output["links"]["fiber"]["mean"].shape), (4, 3, 4))

    def test_missing_view(self) -> None:
        base = EpisodeDataset(self.data, self.split.test[:3])
        for rate in (0.1, 0.3, 0.5):
            missing = MissingView(base, rate, seed=0)[0]
            clean = base[0]
            zero_fraction = float((missing["values"] == 0).float().mean())
            self.assertGreaterEqual(zero_fraction, rate * 0.5)
            self.assertTrue(torch.equal(missing["targets"], clean["targets"]))

    def test_link_output_affine(self) -> None:
        config = load_config(
            overrides={"model": {"link_output_affine": True}}, runs=self.runs
        )
        model = build_model(config, variant="sp_gated").to(self.device)
        self.assertTrue(torch.equal(model.output_scale, torch.ones_like(model.output_scale)))
        self.assertTrue(torch.equal(model.output_bias, torch.zeros_like(model.output_bias)))
        output = model(move(self.batch, self.device))
        self.assertEqual(tuple(output["links"]["fiber"]["mean"].shape), (4, 3, 4))

    def test_private_residual_starts_at_zero(self) -> None:
        model = build_named_model("sp_gated_physics", self.config)
        for decoder in model.residual_decoders.values():
            self.assertTrue(torch.all(decoder.task_mean.weight == 0))
            self.assertTrue(torch.all(decoder.task_logvar.weight == 0))

    # ---------- 损失 ----------
    def test_gaussian_nll_and_physics_loss(self) -> None:
        model = build_named_model("sp_gated_physics", self.config).to(self.device)
        batch = move(self.batch, self.device)
        output = model(batch)
        losses = gaussian_nll(output, batch["targets"], *self.stats)
        self.assertEqual(tuple(losses.shape), (5,))
        self.assertTrue(torch.isfinite(losses).all())

        weights = physics_weights(self.config)
        components = physics_components(output, batch)
        self.assertEqual(tuple(components["supervision"].shape), (5,))
        terms = physics_loss(output, batch, weights)
        self.assertTrue(torch.isfinite(terms["total"]))
        terms["total"].backward()
        self.assertTrue(any(p.grad is not None for p in model.parameters()))

        subset = physics_loss(output, batch, weights, links=[0, 2])
        self.assertEqual(tuple(physics_components(output, batch, [0, 2])["capacity"].shape), (2,))
        self.assertTrue(torch.isfinite(subset["total"]))

    # ---------- 训练引擎 ----------
    def test_train_epoch_and_evaluate(self) -> None:
        model = build_named_model("sp_gated_physics", self.config).to(self.device)
        weights = physics_weights(self.config)
        train_loader = make_loader(
            EpisodeDataset(self.data, self.split.train), 64, shuffle=True, seed=42
        )
        validation_loader = make_loader(EpisodeDataset(self.data, self.split.validation), 64)
        history = train(
            model,
            train_loader,
            validation_loader,
            device=self.device,
            stats=self.stats,
            epochs=1,
            patience=1,
            weights=weights,
        )
        self.assertEqual(len(history), 1)
        self.assertGreater(history[0]["validation_loss"], 0)

        metrics = evaluate(
            model, make_loader(EpisodeDataset(self.data, self.split.test), 64), self.device, weights=weights
        )
        self.assertEqual(len(metrics["links"]), 5)
        self.assertIsNotNone(metrics["average_nmse"])
        for link in self.config.links:
            self.assertIn("physical_residual", metrics["links"][link])

    def test_link_subset_and_trainable_helper(self) -> None:
        model = build_named_model("sp_gated_physics", self.config).to(self.device)
        trainable = set_trainable(
            model, [model.residual_decoders, model.residual_gates]
        )
        self.assertEqual({p.requires_grad for p in model.parameters()}, {False, True})
        self.assertTrue(all(p.requires_grad for p in trainable))
        loss, per_link = run_epoch(
            model,
            make_loader(EpisodeDataset(self.data, self.split.test[:2]), 2),
            self.device,
            self.stats,
            links=[3],
        )
        self.assertGreater(loss, 0)
        self.assertEqual(per_link[0], 0.0)
        self.assertGreater(per_link[3], 0.0)

    # ---------- 视图 ----------
    def test_noisy_and_masked_views(self) -> None:
        base = EpisodeDataset(self.data, self.split.test[:3])
        clean = base[0]
        noisy = NoisyView(base, 5, 7)[0]
        self.assertFalse(torch.allclose(clean["values"], noisy["values"]))
        self.assertTrue(torch.equal(clean["targets"], noisy["targets"]))
        masked = LinkMaskView(base, 2)[0]
        self.assertEqual(float(masked["values"][2].abs().sum()), 0.0)
        self.assertGreater(float(clean["values"][2].abs().sum()), 0.0)

    # ---------- 指标 ----------
    def test_metrics_helpers(self) -> None:
        candidates = simplex_weights(4, 4)
        self.assertTrue(all(abs(float(c.sum()) - 1.0) < 1e-9 for c in candidates))
        predictions = np.random.default_rng(0).normal(size=(6, 2, 3, 4))
        target = np.random.default_rng(1).normal(size=(6, 2, 3))
        weights, loss = best_simplex_weights(predictions, target, candidates)
        self.assertEqual(weights.shape, (4,))
        self.assertGreaterEqual(loss, 0)

        model = build_named_model("sp_gated", self.config).to(self.device)
        scenario = self.data.scenario.numpy()
        coupled = self.split.test[scenario[self.split.test] == 5]
        loader = make_loader(EpisodeDataset(self.data, coupled), 64)
        metrics = cascade_metrics(model, loader, self.device)
        self.assertIn("auroc", metrics)
        self.assertIn("mean_cross_link_risk_correlation", metrics)

    def test_paired_difference(self) -> None:
        sp = np.array([0.10, 0.11, 0.09, 0.12, 0.10])
        base = np.array([0.12, 0.13, 0.10, 0.13, 0.11])
        stats = paired_difference(sp, base)
        self.assertLess(stats["mean_diff"], 0)
        self.assertEqual((stats["wins"], stats["losses"]), (5, 0))
        self.assertAlmostEqual(stats["p_value"], 2 / 32)  # 5 个种子全同向
        self.assertLessEqual(stats["ci_low"], stats["mean_diff"])
        self.assertGreaterEqual(stats["ci_high"], stats["mean_diff"])
        self.assertEqual(len(stats["differences"]), 5)

    def test_comparison_analysis(self) -> None:
        from sp_mlswm.experiments import comparison

        config = self.config
        seeds = [42, 43]
        rows = []
        for offset, model in enumerate([comparison.SP_NAME, *BASELINES]):
            for seed in seeds:
                nmse = 0.10 + 0.01 * offset + 0.001 * seed
                rows.append(
                    {
                        "model": model,
                        "tag": model,
                        "seed": seed,
                        "parameters": 100 + offset,
                        "average_nmse": nmse,
                        "average_mae": nmse / 4.0,
                        "links": {
                            link: {
                                "nmse": nmse + 0.001 * index,
                                "mae": (nmse + 0.001 * index) / 4.0,
                            }
                            for index, link in enumerate(config.links)
                        },
                        "scenarios": {scenario: nmse for scenario in config.scenarios},
                    }
                )
        payload = comparison.analyze(rows, config)
        self.assertEqual(payload["summary"][comparison.SP_NAME]["rank"], 1)
        self.assertLess(payload["comparisons"]["LSTM"]["overall"]["mean_diff"], 0)
        self.assertEqual(payload["summary"][comparison.SP_NAME]["runs"], 2)
        markdown = comparison.build_markdown(payload, config)
        self.assertIn("SP-MLSWM", markdown)
        self.assertIn("配对", markdown)

    # ---------- 端到端（只跑 main 阶段） ----------
    def test_main_stage_writes_outputs(self) -> None:
        payload = pipeline.run_stages(self.config, ["main"])["main"]
        self.assertEqual(set(payload["summary"]), {"independent", "shared_decoder", "sp_gated"})
        for variant in payload["summary"]:
            self.assertIsNotNone(payload["summary"][variant]["mean_nmse"])
            self.assertTrue(self.config.path("checkpoints", f"{variant}_seed42.pt").is_file())
        stored = json.loads(self.config.path("main.json").read_text(encoding="utf-8"))
        self.assertIn("rows", stored)


if __name__ == "__main__":
    unittest.main()
