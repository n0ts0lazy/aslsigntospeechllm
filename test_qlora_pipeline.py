"""Small CPU fixtures. No training, model loads, real data or device allocations."""
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
import threading
import unittest

import torch

from qlora_memory import InputRows, Residency
from qlora_pipeline import Alignment, VisualPrefixes, window_pipeline
from train_data import training_io
from pilot_preload import lookahead


class Pipeline(unittest.TestCase):
    def test_prompt_cache(self):
        tok = Mock()
        tok.encode.side_effect = lambda text, **kwargs: [ord(c) for c in text]
        cached = VisualPrefixes(tok)
        def get(text):
            return cached.encode(text, add_special_tokens=False)
        prompt = "<1.0 seconds><|vision_start|>x<|vision_end|>"
        expected = get(prompt)
        get(prompt).append(-1)
        self.assertEqual(expected, get(prompt))
        self.assertNotEqual(expected, get(prompt.replace("1.0","1.1")))
        get("answer").append(-1)
        get("answer")
        self.assertEqual(tok.encode.call_count,4)
        self.assertEqual(cached.prefix.cache_info().hits,2)
        cached("offsets")
        tok.assert_called_once_with("offsets")

    def test_prefetch_order_and_first_occurrence(self):
        row = NS(index=7)
        window = [NS(features=range(784),row=row,grid=(16,14,14)) for _ in range(2)]
        window.extend(NS(features=range(49),row=NS(index=i+8)) for i in range(14))
        calls = []
        started = threading.Event()
        def batch(group, *, with_target=True):
            calls.extend(map(id,group))
            started.set()
            return len(group)
        align = object.__new__(Alignment)
        def prepare(draw):
            self.assertTrue(started.wait(2))
            align.anchors = {7: draw[0]}
            align.selected = {7: "other"}
        align.prepare = prepare
        run = NS(step=0, alignment=align, resources=NS(batch_free=lambda:8),
                 cfg=NS(readers=4),prompt=NS(batch=batch))
        with training_io(), patch("grounding.GroundedAlignment.negative",
                                  side_effect=lambda g: 1 if g[0] is window[0] else None) as neg:
            with window_pipeline(run, window, 4, True) as (groups,prompt):
                results = list(lookahead(groups,lambda g:(prompt.batch(g),align.negative(g))))
        self.assertEqual(calls,list(map(id,window)))
        self.assertEqual([n for n,_ in results],[1,1,4,4,4,2])
        self.assertEqual([p for _,p in results],[1,None,None,None,None,None])
        self.assertEqual(sum(a.args[0][0] is window[0] for a in neg.call_args_list),1)
        self.assertIsNone(align.pending)

    def test_drain_on_prepare_failure(self):
        done = threading.Event()
        def batch(group):
            done.set()
        def fail(draw):
            self.assertTrue(done.wait(2))
            raise ValueError("window cancelled")
        align = NS(prepare=fail)
        run = NS(step=0, alignment=align, resources=NS(batch_free=lambda:8),
                 cfg=NS(readers=4),prompt=NS(batch=batch))
        with training_io(), self.assertRaisesRegex(ValueError,"cancelled"):
            with window_pipeline(run,[NS(features=[0])],1,True):
                self.fail("consumer must not run")
        self.assertIsNone(align.pending)

    def test_lookup_cold_hot_overflow_and_switch(self):
        weights = torch.arange(32,dtype=torch.bfloat16).view(8,4)
        host = torch.nn.Embedding.from_pretrained(weights,freeze=True)
        with patch("qlora_memory.ROW_WIDTH",4), patch("qlora_memory.SIZE",8):
            table = InputRows(host,"cpu",3)
            for step in ([2,2,1],[1,2],[3,4],[0,1,2,3]):
                ids = torch.tensor([step])
                self.assertTrue(torch.equal(table(ids),host(ids)))
            self.assertEqual((table.resets,table.host_fallbacks,table.refills),(1,1,2))
            self.assertEqual(table.begin_validation(NS(batch_free=lambda:1)),"cuda-bf16")
            self.assertTrue(torch.equal(table(ids),host(ids)))
            table.begin_training()
            self.assertEqual(table.used,0)

    def test_capacity(self):
        policy = Residency(16,True,40960)
        with patch("torch.cuda.memory_allocated",return_value=0), patch("qlora_memory.keep_activations"):
            for gib, want in ((14,16),(12,12),(10,8),(14,16)):
                policy.choose(None, NS(batch_free=lambda:gib))
                self.assertEqual(policy.current,want)
