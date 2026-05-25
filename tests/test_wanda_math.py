import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed")
class WANDAMathTests(unittest.TestCase):
    def test_synthetic_wanda_correctness(self):
        from wanda_gemma.pruning.wanda import build_wanda_mask

        weight = torch.tensor([[1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 2.0, 1.0]])
        activations = torch.tensor([[1.0, 0.0, 0.0, 2.0], [0.0, 3.0, 0.0, 0.0]])
        activation_norm = torch.sqrt((activations * activations).sum(dim=0))
        mask = build_wanda_mask(weight, activation_norm, sparsity=0.5)
        expected = torch.tensor([[False, True, False, True], [True, True, False, False]])
        self.assertTrue(torch.equal(mask.cpu(), expected))

    def test_per_row_pruning_exact_count(self):
        from wanda_gemma.pruning.wanda import make_per_row_mask

        score = torch.arange(15, dtype=torch.float32).reshape(3, 5)
        mask = make_per_row_mask(score, sparsity=0.4)
        self.assertTrue(torch.equal(mask.sum(dim=1), torch.tensor([3, 3, 3])))

    def test_prune_count_matches_wanda_floor_rule(self):
        from wanda_gemma.pruning.wanda import make_per_row_mask

        score = torch.arange(10, dtype=torch.float32).reshape(2, 5)
        mask = make_per_row_mask(score, sparsity=0.5)
        # Official Wanda uses int(C_in * sparsity): int(5 * 0.5) == 2 pruned.
        self.assertTrue(torch.equal(mask.sum(dim=1), torch.tensor([3, 3])))


if __name__ == "__main__":
    unittest.main()
