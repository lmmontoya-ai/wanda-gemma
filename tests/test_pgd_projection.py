import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed")
class PGDProjectionTests(unittest.TestCase):
    def test_pgd_zero_clamp_and_adam_state_masking(self):
        from wanda_gemma.pruning.masks import apply_masks, total_mask_violations
        from wanda_gemma.training.pgd import projected_optimizer_step

        model = torch.nn.Sequential()
        model.add_module("proj", torch.nn.Linear(3, 1, bias=False))
        mask = {"proj": torch.tensor([[1, 0, 1]], dtype=torch.bool)}
        apply_masks(model, mask)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
        x = torch.tensor([[1.0, 5.0, -1.0]])
        loss = model.proj(x).sum()
        loss.backward()
        projected_optimizer_step(model, optimizer, mask)

        self.assertEqual(total_mask_violations(model, mask), 0)
        state = optimizer.state[model.proj.weight]
        for key in ("exp_avg", "exp_avg_sq"):
            self.assertEqual(float(state[key][0, 1]), 0.0)

    def test_optimizer_state_masking_clears_nan(self):
        from wanda_gemma.training.pgd import apply_optimizer_state_masks

        model = torch.nn.Sequential()
        model.add_module("proj", torch.nn.Linear(2, 1, bias=False))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
        optimizer.state[model.proj.weight]["exp_avg"] = torch.tensor([[0.0, float("nan")]])
        mask = {"proj": torch.tensor([[1, 0]], dtype=torch.bool)}
        apply_optimizer_state_masks(optimizer, model, mask)

        self.assertEqual(float(optimizer.state[model.proj.weight]["exp_avg"][0, 1]), 0.0)

    def test_freezes_non_mask_parameters(self):
        from wanda_gemma.training.pgd import freeze_non_mask_parameters

        model = torch.nn.Sequential()
        model.add_module("masked", torch.nn.Linear(2, 2, bias=False))
        model.add_module("other", torch.nn.Linear(2, 2, bias=False))
        freeze_non_mask_parameters(model, {"masked": torch.ones_like(model.masked.weight, dtype=torch.bool)})

        self.assertTrue(model.masked.weight.requires_grad)
        self.assertFalse(model.other.weight.requires_grad)

    def test_pgd_raises_before_nonfinite_step(self):
        from wanda_gemma.training.pgd import FixedMaskPGDTrainer

        model = torch.nn.Sequential()
        model.add_module("proj", torch.nn.Linear(2, 1, bias=False))
        original = model.proj.weight.detach().clone()
        mask = {"proj": torch.ones_like(model.proj.weight, dtype=torch.bool)}
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.1)
        trainer = FixedMaskPGDTrainer(
            model=model,
            optimizer=optimizer,
            masks=mask,
            loss_fn=lambda _model, _batch: torch.tensor(float("nan"), requires_grad=True),
        )

        with self.assertRaises(FloatingPointError):
            trainer.train_step({})
        self.assertTrue(torch.equal(model.proj.weight, original))


if __name__ == "__main__":
    unittest.main()
