import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed")
class MaskTests(unittest.TestCase):
    def test_mask_idempotence(self):
        from wanda_gemma.pruning.masks import apply_masks

        model = torch.nn.Sequential()
        model.add_module("proj", torch.nn.Linear(4, 2, bias=False))
        with torch.no_grad():
            model.proj.weight.copy_(torch.arange(8, dtype=torch.float32).reshape(2, 4))
        mask = {"proj": torch.tensor([[1, 0, 1, 0], [0, 1, 0, 1]], dtype=torch.bool)}
        apply_masks(model, mask)
        once = model.proj.weight.detach().clone()
        apply_masks(model, mask)
        self.assertTrue(torch.equal(model.proj.weight.detach(), once))

    def test_mask_violation_count(self):
        from wanda_gemma.pruning.masks import apply_masks, total_mask_violations

        model = torch.nn.Sequential()
        model.add_module("proj", torch.nn.Linear(2, 1, bias=False))
        mask = {"proj": torch.tensor([[1, 0]], dtype=torch.bool)}
        apply_masks(model, mask)
        self.assertEqual(total_mask_violations(model, mask), 0)

    def test_apply_mask_clears_masked_nan(self):
        from wanda_gemma.pruning.masks import apply_masks, total_mask_violations

        model = torch.nn.Sequential()
        model.add_module("proj", torch.nn.Linear(2, 1, bias=False))
        model.proj.weight.data[0, 1] = float("nan")
        mask = {"proj": torch.tensor([[1, 0]], dtype=torch.bool)}
        apply_masks(model, mask)

        self.assertEqual(float(model.proj.weight.data[0, 1]), 0.0)
        self.assertEqual(total_mask_violations(model, mask), 0)


if __name__ == "__main__":
    unittest.main()
