"""Regression checks for the continuation, without cache or GPU access."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase

import torch
from torch.nn import functional as F
from grounding import (GroundedAlignment, combined_positions, distinctive_weights, loop_at, loop_batch, starts_third,
                       negative_loss, penalty_positions, rerank)
from grounding_panel import paired_panel
from test_video_alignment import row
from video_alignment import Partners, POLICY, paired_backward


class GroundingTests(TestCase):
    def test_word_endings_gold_stops_and_offset_mismatch(self):
        class Words:
            all_special_ids = [99]

            def decode(self, ids, **kw):
                return " ".join(map(str, ids))

            def __call__(self, text, **kw):
                import re
                return dict(input_ids=[int(x) for x in text.split()],
                            offset_mapping=[m.span() for m in re.finditer(r"\S+", text)])

        seq = [1,2,3,4,5,1,2,3,4,6,1,2,3,4]
        tok = Words()
        self.assertEqual(penalty_positions(seq, [], []), [])
        self.assertEqual(combined_positions(seq, [], [], tok), [13])
        self.assertEqual(combined_positions(seq, [1,2,3,4], [], tok), [])
        self.assertEqual(combined_positions(seq, [], [4], tok), [])
        self.assertEqual(combined_positions(seq + [99], [], [], tok), [])
        self.assertEqual(combined_positions([1,2,3,4,5]*12, [], [], tok), list(range(14,22)))
        tok.decode = lambda ids, **kw: "1 2 3 4"
        self.assertEqual(combined_positions(seq, [], [], tok), [])
        self.assertEqual(combined_positions([1,2,3,4,5]*3, [], [], tok), [14])

    def test_trigger_reference_and_eos_protection(self):
        phrase = [1,2,3,4,5]
        seq = phrase * 3
        self.assertFalse(loop_at(seq[:9],5))
        self.assertTrue(loop_at(seq[:-1],5))
        self.assertFalse(loop_at(phrase+[7]*42+seq[5:-1],5))
        self.assertEqual(penalty_positions(seq, phrase, [0]), [])
        self.assertEqual(penalty_positions(seq, [], [5]), [])
        self.assertEqual(penalty_positions(seq, [], [0]), [14])
        scores = torch.tensor([3.,0.,0.,0.,0.,4.])
        self.assertEqual(rerank(seq[:-1],5,scores),0)
        self.assertEqual(scores[5].item(),4)
        self.assertTrue(starts_third(phrase * 2,1))
        self.assertFalse(starts_third(phrase,1))
        self.assertFalse(starts_third(phrase * 2,3))
        self.assertEqual(rerank(phrase*2,1,torch.tensor([3.,50.,1.])),0)

    def test_negative_loss_finite_and_causal(self):
        logits = torch.tensor([[0.,1100.,0.]],requires_grad=True)
        loss = negative_loss(logits,torch.tensor([1]))
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(logits.grad[0,1].item(),0.)
        batch = dict(input_ids=torch.tensor([[5,6]]),attention_mask=torch.ones(1,2),
                     position_ids=torch.tensor([[[0,1]],[[0,2]],[[0,2]],[[0,2]]]))
        z = loop_batch(batch,[10,11,12,13],[1,2])
        self.assertEqual(z["labels"].tolist(),[[-100,-100,-100,11,12]])
        self.assertEqual(z["position_ids"][:,:,-1].flatten().tolist(),[4,5,5,5])
        self.assertEqual(z["input_ids"].shape,z["attention_mask"].shape)

    def test_grounding_weighted_gradient(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.projection = torch.nn.Linear(3,5)
            def target_logits(self, features, labels):
                return self.projection(features[0]), labels
        model = Model()
        x,y = torch.randn(2,4,3)
        target = torch.tensor([1,4,0,2])
        weights = torch.tensor([.25,.5,.25,0.])
        def ce(z):
            return F.cross_entropy(model.projection(z),target,reduction="none")
        p,n = ce(x),ce(y)
        t = POLICY['temperature']
        loss = p.mean() + POLICY['weight']*t*F.softplus((p-n).dot(weights)/t)
        (4*loss).backward()
        ref = model.projection.weight.grad.clone()
        model.zero_grad(set_to_none=True)
        ordinary,stats = paired_backward(model,dict(features=[x],labels=target),y,4,POLICY,weights)
        torch.testing.assert_close(ordinary,p.mean())
        torch.testing.assert_close(ref,model.projection.weight.grad)
        self.assertEqual(stats[-1],0.)

    def test_content_and_split(self):
        a,b = row(1,"the red cup"),row(2,"my blue cup")
        def tokenize(text,**kw):
            return dict(input_ids=[5,6,7],offset_mapping=[(0,3),(4,7),(8,11)])
        prompt=SimpleNamespace(tok=tokenize,eos=42)
        labels=torch.tensor([[-100,5,6,7,42]])
        w=distinctive_weights(a,b,prompt,labels)
        torch.testing.assert_close(w,torch.tensor([.25,.5,.25,0.]))
        with self.assertRaises(ValueError):
            distinctive_weights(a,replace(b,split='val'),prompt,labels)
        with self.assertRaises(ValueError):
            paired_panel([replace(a,split='test')])

    def test_long_anchors_alternate_without_adding_pairs(self):
        def h(i,text,n):
            a=row(i,text,domain="how2sign")
            return replace(a,record=dict(a.record,frames=n))
        a,b = h(1,"the red house fits",100),h(2,"a bottle of wine",250)
        c,d = h(3,"buy more green apples",101),h(4,"choose four new books",251)
        p=Partners(dict(how2sign=[a,b,c,d],openasl=[]),POLICY)
        job=GroundedAlignment(p,Path("."),Path("."),4,1)
        clips=[SimpleNamespace(row=r) for r in (a,b)]
        job.prepare(clips)
        self.assertEqual(job.selected,{2:d})
        job.prepare(clips)
        self.assertEqual(job.selected,{1:c})
        with self.assertRaises(ValueError):
            job.prepare([SimpleNamespace(row=replace(a,split='val'))])
