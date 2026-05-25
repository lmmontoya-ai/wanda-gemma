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


if __name__ == "__main__":
    unittest.main()
