import unittest

try:
    import torch
except ModuleNotFoundError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed")
class GemmaAdapterTests(unittest.TestCase):
    def test_adapter_enumerates_expected_targets(self):
        from wanda_gemma.adapters.gemma import GemmaAdapter

        class Attention(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.q_proj = torch.nn.Linear(4, 4)
                self.k_proj = torch.nn.Linear(4, 4)
                self.v_proj = torch.nn.Linear(4, 4)
                self.o_proj = torch.nn.Linear(4, 4)

        class MLP(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.gate_proj = torch.nn.Linear(4, 8)
                self.up_proj = torch.nn.Linear(4, 8)
                self.down_proj = torch.nn.Linear(8, 4)

        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = Attention()
                self.mlp = MLP()
                self.input_layernorm = torch.nn.LayerNorm(4)

        class Inner(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.layers = torch.nn.ModuleList([Block()])
                self.embed_tokens = torch.nn.Embedding(8, 4)

        class FakeGemma(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = Inner()
                self.lm_head = torch.nn.Linear(4, 8)

        found = [item.name for item in GemmaAdapter().iter_prunable_linears(FakeGemma())]
        self.assertEqual(len(found), 7)
        self.assertTrue(all(not name.endswith("lm_head") for name in found))
        self.assertIn("model.layers.0.self_attn.q_proj", found)
        self.assertIn("model.layers.0.mlp.down_proj", found)

    def test_adapter_skips_gemma3_vision_tower(self):
        from wanda_gemma.adapters.gemma import GemmaAdapter

        class VisionLayer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = torch.nn.Module()
                self.self_attn.q_proj = torch.nn.Linear(4, 4)

        class LanguageLayer(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = torch.nn.Module()
                self.self_attn.q_proj = torch.nn.Linear(4, 4)

        class FakeGemma3(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = torch.nn.Module()
                self.model.vision_tower = torch.nn.Module()
                self.model.vision_tower.vision_model = torch.nn.Module()
                self.model.vision_tower.vision_model.encoder = torch.nn.Module()
                self.model.vision_tower.vision_model.encoder.layers = torch.nn.ModuleList([VisionLayer()])
                self.model.language_model = torch.nn.Module()
                self.model.language_model.layers = torch.nn.ModuleList([LanguageLayer()])

        found = [item.name for item in GemmaAdapter().iter_prunable_linears(FakeGemma3())]
        self.assertEqual(found, ["model.language_model.layers.0.self_attn.q_proj"])


if __name__ == "__main__":
    unittest.main()
