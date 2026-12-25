"""Small synthetic CPU inference checks. No dataset or checkpoint access."""
import unittest
from unittest.mock import Mock

import torch
from torch import nn
from torch.nn import functional as F
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5TextModel, Qwen3_5TextConfig

from train_model import CachedModel, GridResidual, _compact_rows


class Checks(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        cfg = Qwen3_5TextConfig(
            hidden_size=32, intermediate_size=64, num_attention_heads=2,
            num_key_value_heads=1, head_dim=16, vocab_size=24, num_hidden_layers=2,
            layer_types=["linear_attention", "full_attention"], linear_key_head_dim=8,
            linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=2,
            rope_parameters=dict(rope_type="default", rope_theta=10000,
                                 partial_rotary_factor=1.0, mrope_section=[4, 2, 2]))
        self.model = CachedModel(Qwen3_5TextModel(cfg), nn.Linear(32, 24, bias=False),
                                 20, 21, channels=8, text_rows=22).eval()
        self.ids = torch.tensor([[1, 20, 20, 2, 3, 4, 0], [1, 21, 2, 21, 2, 5, 4]])
        self.pos = torch.arange(7).view(1, 1, -1).expand(4, 2, -1).clone()
        self.pos[1:, 0, 2:] -= 1
        self.pos[3, 0, 2] += 1
        self.x = [torch.randn(2, 32), torch.randn(2, 32)]
        self.args = (self.ids, self.ids.ne(0), self.pos, self.x, [(1, 2, 4), (2, 2, 2)])

    def test_grid(self):
        with torch.device("meta"):
            pair = nn.ModuleList([GridResidual(4096, flag) for flag in (True, False)])
        self.assertTrue(15_000_000 < sum(p.numel() for p in pair.parameters()) < 16_000_000)
        raw = self.model.embed(*self.args, bypass=True)
        self.assertTrue(torch.equal(raw[0, 1:3], self.x[0]))
        self.assertTrue(torch.equal(raw[1, [1, 3]], self.x[1]))
        adapted = self.model.embed(*self.args)
        text = self.ids < 20
        self.assertTrue(torch.equal(raw[text], adapted[text]))
        self.assertTrue(0 < (adapted - raw).abs().max() < 0.1)
        self.x[0].zero_()
        self.assertTrue(torch.equal(adapted[1], self.model.embed(*self.args)[1]))
        self.x[0] = torch.zeros(1, 32)
        with self.assertRaises(ValueError):
            self.model.embed(*self.args)

    def test_scoring(self):
        labels = torch.full_like(self.ids, -100)
        labels[0, 4:6], labels[1, 5:] = self.ids[0, 4:6], self.ids[1, 5:]
        result = self.model(*self.args, labels)
        out = self.model.decoder(inputs_embeds=self.model.embed(*self.args),
                                 attention_mask=self.args[1], position_ids=self.pos, use_cache=False)
        logits = self.model.head(out.last_hidden_state)
        selected, targets = self.model.target_logits(*self.args, labels)
        mask = labels[:, 1:] != -100
        torch.testing.assert_close(selected, logits[:, :-1][mask])
        torch.testing.assert_close(targets, labels[:, 1:][mask])
        expected = F.cross_entropy(logits[:, :-1].reshape(-1, 24), labels[:, 1:].reshape(-1))
        torch.testing.assert_close(result, expected)

    def test_history_dropout_changes_only_eligible_training_inputs(self):
        labels = torch.full_like(self.ids, -100)
        labels[0, 4:6], labels[1, 5:] = self.ids[0, 4:6], self.ids[1, 5:]
        rates = torch.tensor([1., 0.])
        reference = self.model(*self.args, labels)
        torch.testing.assert_close(self.model(*self.args, labels, history_dropout=rates),
                                   reference, rtol=0, atol=0)
        before = self.model.embed(*self.args).detach()
        seen = []
        def inspect(module, args, kwargs):
            seen.append(kwargs["inputs_embeds"].detach())
        handle = self.model.decoder.register_forward_pre_hook(inspect, with_kwargs=True)
        try:
            self.model.train()
            _, targets = self.model.target_logits(*self.args, labels, history_dropout=rates)
        finally:
            handle.remove()
        expected = before.clone()
        expected[0, 4] = 0
        torch.testing.assert_close(seen[0], expected, rtol=0, atol=0)
        torch.testing.assert_close(targets, labels[labels != -100])

    def test_decode(self):
        prompt = (self.ids[:1, :4], self.args[1][:1, :4], self.pos[:, :1, :4],
                  self.x[:1], self.args[-1][:1])
        generated = self.model.generate(*prompt, [22, 23], max_new_tokens=3)
        x = self.model.embed(*prompt)
        pos = prompt[2]
        for token in generated:
            out = self.model.decoder(inputs_embeds=x, position_ids=pos, use_cache=False)
            logits = self.model.head(out.last_hidden_state[:, -1])
            self.assertEqual(token, logits[:, :22].argmax().item())
            x = torch.cat([x, self.model.lookup(torch.tensor([[token]]))], 1)
            pos = torch.cat([pos, pos[..., -1:] + 1], -1)
        self.assertEqual(len(generated), 3)
        self.assertEqual(self.model.generate(*prompt, [generated[0], 23]), [])

    @torch.no_grad()
    def test_decode_guards(self):
        prompt = (self.ids[:1, :4], self.ids[:1, :4].ne(0), self.pos[:, :1, :4],
                  self.x[:1], self.args[-1][:1])
        guard = Mock(side_effect=[None, MemoryError("reserve")])
        with self.assertRaisesRegex(MemoryError, "reserve"):
            self.model.generate(*prompt, [22, 23], max_new_tokens=3, guard=guard)
        self.assertEqual(guard.call_count, 2)
        self.model.head.weight[0].fill_(float("nan"))
        with self.assertRaisesRegex(FloatingPointError, "generation logits"):
            self.model.generate(*prompt, [22, 23], max_new_tokens=1)

    @torch.no_grad()
    def test_recovery(self):
        saved = self.model.trainable_state()
        delta = [k for k in saved if k.startswith("decoder.")]
        self.assertEqual(len(delta), 4)
        self.assertTrue(all(".self_attn." in k and ".base." not in k for k in delta))
        self.model.spatial.up.weight.zero_()
        self.model.restore_trainable(saved)
        torch.testing.assert_close(self.model.spatial.up.weight, saved["spatial.up.weight"])
        with self.assertRaises(ValueError):
            self.model.restore_trainable({})
        table = torch.randn(30, 32).bfloat16()
        rows = torch.tensor([12, 1, 19])
        torch.testing.assert_close(_compact_rows(table, rows, "cpu"), table[rows])


if __name__ == "__main__":
    with torch.no_grad():
        unittest.main()
