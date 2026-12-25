"""Decision and indexing checks only. No models, real feature files or training."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from full_data import VAL
from qlora_base import choose
from qlora_pipeline import Alignment
from qlora_targets import cue_words, proposal, visual_match
from train_data import Clip, Row
from video_alignment import Partners, POLICY


def records():
    return [(i,"signature","name","sha",json.dumps(dict(
        chrf=18. if i==15 else 17.,val_loss=2.,step=1000*i,
        domains={k:dict(count=n,chrf=18. if i==15 else 17.) for k,n in VAL.items()})))
        for i in range(1,19)]


def sentence(i, text, split="train", source="speaker"):
    return Row("sentences",split,i,dict(dataset="how2sign",source=source,
                frames=190,id=str(i),sha256=f"sha-{i}"),text)


def clip(row, pattern):
    value = torch.tensor(pattern,dtype=torch.float32).expand(784,-1).clone()
    return Clip(row,value,(16,14,14),())


class Selection(unittest.TestCase):
    def test_strict_final_winner_and_explicit_fallback(self):
        rows = records()
        self.assertEqual(choose(rows)[0],15)
        for epoch,score,answer in [(18,18.,15),(18,18.00001,18),(17,19.,15)]:
            entry = rows[epoch-1]
            values = json.loads(entry[-1])
            values["chrf"] = score
            for v in values["domains"].values():
                v["chrf"] = score
            rows[epoch-1] = (*entry[:-1],json.dumps(values))
            self.assertEqual(choose(rows)[0],answer)

    def test_incomplete_run_and_invalid_macro_rejected(self):
        rows = records()
        with self.assertRaises(ValueError):
            choose(rows[:-1])
        bad = dict(json.loads(rows[-1][-1]),chrf=99)
        with self.assertRaises(ValueError):
            choose(rows[:-1]+[(*rows[-1][:-1],json.dumps(bad))])


class TrainingTargets(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.row = sentence(1,"First open the blue cabinet then lift the bowl")
        self.donor = sentence(2,"Birds fly across distant mountains during spring")
        self.candidate = sentence(3,"Close the yellow cabinet after washing plates")
        self.partners = Partners({"how2sign":[self.row,self.donor,self.candidate],"openasl":[]},POLICY)
        self.positive = clip(self.row,[1,0])
        self.negative = clip(self.donor,[0,1])
        self.alignment = Alignment(self.partners,self.folder,self.folder,1,1,word_loops=True)

    def test_temporal_reversal_preserves_spatial_grid_and_positive(self):
        x = torch.arange(784).view(784,1)
        self.positive.features = x
        self.alignment.prepare([self.positive])
        changed = self.alignment.negative([self.positive])
        self.assertTrue(torch.equal(changed[:49],x[-49:]))
        self.assertTrue(torch.equal(changed[-49:],x[:49]))
        self.assertEqual(self.positive.features[0].item(),0)
        self.assertIs(self.alignment.probe,self.positive)
        self.assertFalse(cue_words(sentence(0,"do not open this cabinet")))
        self.assertFalse(cue_words(sentence(0,"open and close the cabinet")))

    def test_earlier_repeat_probe_with_control(self):
        self.alignment.windows = 8
        self.alignment.prepare([self.positive])
        self.assertIs(self.alignment.probe,self.positive)
        self.alignment.targeted = False
        self.alignment.windows = 8
        self.alignment.prepare([self.positive])
        self.assertIsNone(self.alignment.probe)
        self.assertIsNone(self.alignment.temporal)

    def test_semantic_requires_shared_context_and_closer_features(self):
        self.assertEqual(proposal(self.partners,self.row,self.donor), self.candidate)
        self.alignment.windows = 1
        self.alignment.prepare([self.positive])
        better = clip(self.candidate,[1,.1])
        with patch("video_alignment.read_clip",return_value=self.negative), \
                patch("qlora_targets.read_clip",return_value=better):
            self.assertIs(self.alignment.negative([self.positive]),better.features)
        self.assertEqual(self.alignment.chosen[self.row.index],self.candidate)
        self.assertFalse(visual_match(self.positive.features,better.features,self.negative.features))
        with self.assertRaises(ValueError):
            proposal(self.partners,sentence(8,"invalid input","val"),self.donor)

    def test_different_source_and_repeated_draw(self):
        bad = sentence(4,"Close the yellow cabinet after washing plates",source="another")
        index = Partners({"how2sign":[self.row,self.donor,bad],"openasl":[]},POLICY)
        self.assertIsNone(proposal(index,self.row,self.donor))
        other = clip(self.row,[1,0])
        self.alignment.prepare([self.positive,other])
        self.assertIsNone(self.alignment.negative([other]))


if __name__ == "__main__":
    unittest.main()
