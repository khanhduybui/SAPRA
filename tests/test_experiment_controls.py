import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from spara_loss import spara_loss
from adapter.spara import SapraAdapter, SapraConfig
from dkasc.train_dkasc import load_training_checkpoint, save_training_checkpoint
from metrics import compute_solar_metrics
from utils import (
    apply_physical_projection,
    comparison_metrics,
    solar_night_mask,
    solar_night_masks_for_windows,
)


class SolarNightMaskTest(unittest.TestCase):
    def test_mask_uses_location_and_season(self):
        site_vn = np.array(
            ["2025-01-01T00:00", "2025-01-01T12:00", "2025-06-21T18:00"],
            dtype="datetime64[m]",
        )
        dkasc = np.array(
            ["2025-06-21T18:00", "2025-12-21T19:00"],
            dtype="datetime64[m]",
        )

        tn_mask = solar_night_mask(site_vn, 11.64, 108.94, 7.0)
        dk_mask = solar_night_mask(dkasc, -23.762, 133.874, 9.5)

        np.testing.assert_array_equal(tn_mask, np.array([True, False, False]))
        np.testing.assert_array_equal(dk_mask, np.array([True, False]))

    def test_projection_is_identical_for_any_forecast_source(self):
        forecast = torch.tensor([[[-2.0], [3.0], [4.0]]])
        night = torch.tensor([[[False], [False], [True]]])

        projected = apply_physical_projection(forecast, night)

        torch.testing.assert_close(projected, torch.tensor([[[0.0], [3.0], [0.0]]]))

    def test_window_masks_begin_at_the_first_forecast_target(self):
        timestamps = np.arange(
            np.datetime64("2025-01-01T00:00"),
            np.datetime64("2025-01-02T00:00"),
            np.timedelta64(1, "h"),
        )

        masks = solar_night_masks_for_windows(
            timestamps,
            starts=np.array([0, 1]),
            lookback=6,
            horizon=2,
            latitude_deg=11.64,
            longitude_deg=108.94,
            utc_offset_hours=7.0,
        )

        self.assertEqual(masks.shape, (2, 2, 1))
        np.testing.assert_array_equal(masks[0, :, 0], np.array([True, False]))
        target_indices = np.array([[6, 7], [7, 8]])
        direct = solar_night_mask(timestamps[target_indices], 11.64, 108.94, 7.0)
        np.testing.assert_array_equal(masks[:, :, 0], direct)

    def test_adapter_accepts_the_same_explicit_night_mask(self):
        adapter = SapraAdapter(SapraConfig(horizon=24, target_dim=1))
        raw = torch.tensor([[[-2.0], [3.0], [4.0]]])
        x = torch.zeros((1, 24, 29))
        night = torch.tensor([[[False], [False], [True]]])

        projected, returned_mask = adapter._physical_projection(raw, x, night)

        torch.testing.assert_close(projected, torch.tensor([[[0.0], [3.0], [0.0]]]))
        torch.testing.assert_close(returned_mask.bool(), night)


class LossMaskTest(unittest.TestCase):
    def test_loss_uses_explicit_causal_night_mask(self):
        y_raw = torch.tensor([[[2.0], [2.0]]])
        y = torch.tensor([[[1.0], [0.0]]])
        y_base = torch.zeros_like(y)
        gate = torch.zeros((1, 1, 1))
        x_scada = torch.zeros((1, 2, 29))
        night = torch.tensor([[[False], [True]]])

        _, y_hat, _ = spara_loss(
            y_raw,
            y,
            y_base,
            gate,
            x_scada,
            Ppeak=10.0,
            tau=0.5,
            night_mask=night,
        )

        torch.testing.assert_close(y_hat, torch.tensor([[[2.0], [0.0]]]))


class ComparisonMetricsTest(unittest.TestCase):
    def test_solar_metrics_use_strict_positive_target_percentile(self):
        target = torch.tensor([[[0.0], [10.0], [20.0], [30.0]]])
        prediction = target + 4.0
        scada = torch.zeros((1, 1, 29))

        metrics = compute_solar_metrics(prediction, target, scada)
        self.assertEqual(metrics["peak_mae"], 4.0)

        tied = torch.tensor([[[0.0], [10.0], [20.0], [20.0]]])
        self.assertNotIn("peak_mae", compute_solar_metrics(tied, tied, scada))

    def test_metrics_separate_physics_from_learned_correction(self):
        y = torch.tensor([[0.0, 1.0, 2.0, 3.0, 4.0]])
        base = torch.tensor([[2.0, -1.0, 1.0, 2.0, 3.0]])
        sapra = y.clone()
        night = torch.tensor([[True, False, False, False, False]])

        metrics = comparison_metrics(y, sapra, base, night)

        self.assertAlmostEqual(metrics["mae_base"], 1.4, places=6)
        self.assertAlmostEqual(metrics["mae_base_phys"], 0.8, places=6)
        self.assertAlmostEqual(metrics["mae"], 0.0, places=6)
        self.assertAlmostEqual(metrics["peak_mae_base_phys"], 1.0, places=6)
        self.assertAlmostEqual(metrics["day_mae"], 0.0, places=6)


class TrainingCheckpointTest(unittest.TestCase):
    def test_adapter_training_checkpoint_round_trip(self):
        model = torch.nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=5)
        best_state = {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        }
        with TemporaryDirectory() as temporary:
            path = Path(temporary) / "state.pt"
            save_training_checkpoint(
                path, 3, model, optimizer, scheduler, 1.25, best_state, 2
            )
            with torch.no_grad():
                model.weight.add_(10.0)
            next_epoch, best, restored_best, patience = load_training_checkpoint(
                path, model, optimizer, scheduler, torch.device("cpu")
            )

        self.assertEqual(next_epoch, 4)
        self.assertEqual(best, 1.25)
        self.assertEqual(patience, 2)
        self.assertTrue(torch.equal(restored_best["weight"], best_state["weight"]))
        self.assertTrue(torch.equal(model.weight, best_state["weight"]))


if __name__ == "__main__":
    unittest.main()
