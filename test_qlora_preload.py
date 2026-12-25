"""Offline assembly tests using native Prompt and RoPE code, no model or data files."""
from contextlib import closing
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch
import random
import re
import threading
import unittest

import torch

from qlora_pipeline import VisualPrefixes, window_pipeline
from qlora_preload import PreparedPrompt, assemble, preload_stats as stats, training_windows
from train_data import Clip, Prompt, Row, training_io
from train_pilot import microbatches


class Tokens:
    """Minimal deterministic vocabulary with real visual placeholder boundaries."""
    eos_token_id, pad_token_id, model_max_length = 1, 0, 4096
    ids = {"<|image_pad|>":2, "<|video_pad|>":3, "<|im_end|>":4}
    all_special_ids = (0,1,2,3,4)

    def convert_tokens_to_ids(self, token):
        return self.ids[token]

    def apply_chat_template(self, msg, **kwargs):
        kind = msg[0]["content"][0]["type"]
        return f"ASL <|vision_start|><|{kind}_pad|><|vision_end|> answer"

    def encode(self, text, *, add_special_tokens):
        return [self.ids.get(token,5+ord(token[0])) for token in
                re.findall(r"<\|(?:video|image)_pad\|>|.",text)]


def prompt():
    obj = Prompt(Tokens())
    obj.tok = VisualPrefixes(obj.tok)
    obj.sentence_history_dropout = .10
    return obj


def fixture(i):
    task, t = (("sentences",16),("words",8),("alphabet",1),("sentences",6),
               ("words",3),("alphabet",1),("words",1),("sentences",16))[i%8]
    row = Row(task,"train",i,{}, "hello " + "x"*(i%11))
    times = tuple(j/25 for j in range(1 if task=="alphabet" else 2*t))
    return Clip(row,torch.full((t*49,1),i,dtype=torch.bfloat16),(t,14,14),times)


def windows(n, host, results, depth=lambda:64):
    return training_windows(range(n),fixture,4,16,depth,host,results,pin=False)


class Preload(unittest.TestCase):
    def equal(self, expected, actual):
        self.assertEqual(set(expected),set(actual))
        for k,v in expected.items():
            if k=="features":
                for a,b in zip(v,actual[k],strict=True):
                    self.assertIs(a,b)
            elif torch.is_tensor(v):
                self.assertEqual(v.dtype,actual[k].dtype)
                self.assertTrue(torch.equal(v,actual[k]),k)
            else:
                self.assertEqual(v,actual[k])

    def test_exact_native_positions_masks_targets_and_probes(self):
        window = tuple(fixture(i) for i in range(16))
        # A repeated row is still a distinct draw.
        window[-1].row = window[0].row
        live = prompt()
        cpu,py = torch.get_rng_state(), random.getstate()
        prepared = assemble(window,prompt(),pin=False)
        for cap,free in ((1,8),(2,8),(4,8),(4,4.5),(4,3)):
            wrapper = PreparedPrompt(live,prepared)
            for group in microbatches(window,cap,lambda: free):
                self.equal(live.batch(group),wrapper.batch(group))
            self.assertEqual(wrapper.offset,16)
            self.equal(live.batch([window[0]],with_target=False),
                       wrapper.batch([window[0]],with_target=False))
        self.assertTrue(torch.equal(cpu,torch.get_rng_state()))
        self.assertEqual(py,random.getstate())

    def test_slow_future_read_does_not_hold_first_update(self):
        release = threading.Event()
        def read(i):
            if i == 16 and not release.wait(3):
                raise AssertionError("current update blocked by a future read")
            return fixture(i)
        with training_io(), closing(training_windows(range(32),read,4,16,lambda:64,
                                                     prompt(),stats(),pin=False)) as stream:
            try:
                self.assertEqual(next(stream)[0][0].row.index,0)
            finally:
                release.set()
            self.assertEqual(next(stream)[0][0].row.index,16)

    def test_pin_path_references_the_copied_features(self):
        # Substitute ordinary host storage for pinning in this CPU-only test.
        original = tuple(fixture(i) for i in range(16))
        with patch.object(torch.Tensor,"pin_memory",lambda x:x.clone()):
            staged = assemble(original,prompt())
        for a,b in zip(original,staged.window,strict=True):
            self.assertIs(a.row,b.row)
            self.assertIsNot(a.features,b.features)
            self.assertTrue(torch.equal(a.features,b.features))
        for clip,feature in zip(staged.ordered,staged.tensors["features"],strict=True):
            self.assertIs(clip.features,feature)

    def test_only_one_future_and_resume_at_next_draw(self):
        observed, built = [], threading.Event()
        source = prompt()
        def build(clips):
            value = source.batch(clips)
            observed.append(sorted(c.row.index for c in clips))
            built.set()
            return value
        results = stats()
        with training_io(), closing(windows(48,NS(batch=build),results)) as stream:
            first,_,batch = next(stream)
            self.assertIsNone(batch)
            self.assertEqual([c.row.index for c in first],list(range(16)))
            self.assertTrue(built.wait(30))
            self.assertEqual(observed,[list(range(16,32))])
            second,_,batch = next(stream)
            self.assertIs(second,batch.window)
            self.assertEqual([c.row.index for c in second],list(range(16,32)))
            self.assertEqual(results["cpu_windows"],1)
        # Discard any speculative third batch and regenerate from committed cursor.
        with training_io(), closing(training_windows(range(32,48),fixture,4,16,lambda:64,
                                                     prompt(),stats(),pin=False)) as stream:
            last,_,_ = next(stream)
            self.assertEqual([c.row.index for c in last],list(range(32,48)))
            self.assertIsNone(next(stream,None))

    def test_prepared_consumption_and_negative_timing(self):
        align = Mock()
        live = prompt()
        run = NS(step=1,alignment=align,cfg=NS(readers=4),prompt=live,resources=NS(batch_free=lambda:6))
        with training_io(), closing(windows(32,prompt(),stats())) as stream:
            next(stream)
            window,_,prepared = next(stream)
            align.prepare.assert_not_called()
            for _ in range(2):
                with window_pipeline(run,window,4,True,prepared) as (groups,wrapper):
                    align.prepare.assert_called_with(window)
                    for group in groups:
                        self.equal(live.batch(group),wrapper.batch(group))
            self.assertEqual(align.fetch.call_count,2)
            self.assertIsNone(align.pending)
            with self.assertRaisesRegex(ValueError,"fully consumed"):
                with window_pipeline(run,window,4,True,prepared):
                    pass
            with self.assertRaisesRegex(ValueError,"order"):
                PreparedPrompt(live,prepared).batch([fixture(0)])

    def test_shrinking_memory_and_reference_mode(self):
        for host,depth in ((None,lambda:64),(prompt(),lambda:2)):
            results = stats()
            with training_io(), closing(windows(48,host,results,depth)) as stream:
                items = list(stream)
            self.assertTrue(all(batch is None for _,_,batch in items))
            self.assertEqual([c.row.index for draw,_,_ in items for c in draw],list(range(48)))
            self.assertEqual(results["cpu_windows"],0)
        results = stats()
        free = [64]
        with training_io(), closing(windows(64,prompt(),results,lambda:free[0])) as stream:
            self.assertIsNone(next(stream)[2])
            free[0] = 3
            self.assertIsNotNone(next(stream)[2])
            free[0] = 64
            self.assertIsNone(next(stream)[2])
            self.assertIsNotNone(next(stream)[2])
            self.assertIsNone(next(stream,None))
        self.assertEqual(results["cpu_windows"],2)

    def test_close_waits_for_inflight_preparation_and_failure_propagates(self):
        entered, done = threading.Event(), threading.Event()
        host = prompt()
        def build(clips):
            entered.set()
            try:
                return host.batch(clips)
            finally:
                done.set()
        with training_io():
            with closing(windows(32,NS(batch=build),stats())) as stream:
                next(stream)
                self.assertTrue(entered.wait(5))
            self.assertTrue(done.is_set())
            with closing(windows(32,NS(batch=Mock(side_effect=ValueError("bad prompt"))),stats())) as stream:
                next(stream)
                with self.assertRaisesRegex(ValueError,"bad prompt"):
                    next(stream)

    def test_guards(self):
        bad = fixture(0)
        bad.row = Row("sentences","val",0,{},"unused")
        with self.assertRaisesRegex(ValueError,"training clips"):
            assemble((bad,),prompt(),pin=False)
        with self.assertRaisesRegex(ValueError,"Incomplete"):
            next(windows(17,prompt(),stats()))


if __name__ == "__main__":
    unittest.main()
