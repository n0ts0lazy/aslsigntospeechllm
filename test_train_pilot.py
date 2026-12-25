"""CPU pilot integration checks. No job launches, CUDA, optimizer updates or G: reads."""
import json
import random
from collections import Counter
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from filelock import FileLock
from safetensors.torch import save_file
import torch

from download_qwen import DEST, REV
from storage_paths import SELECTION
from train_data import (Row, PROMPTS, PILOT, VALIDATION, Prompt, pilot, prefetch,
                        read_clip, select, checked_clip)
from train_launch import completed_cache
from train_pilot import Pilot, Settings, fingerprint, learning_rate_factor, microbatches, translation_scores
from train_vocab import MAP_PATH, prepare_vocab


def example(task="sentences", index=32):
    source = {"sentences": "how2sign", "words": "wlasl", "alphabet": "asl-alphabet"}[task]
    return Row(task, "train", index, {"id": "sample", "dataset": source, "sha256": "abc"},
               "Sample answer." if task == "sentences" else "A")


def clip(task="sentences", t=2):
    times = [0.] if task == "alphabet" else [i * .5 for i in range(2*t)]
    features = torch.zeros((49*t, 4096), dtype=torch.bfloat16)
    return checked_clip(example(task), features, [t, 14, 14], list(range(len(times))), times)


class PilotTests(unittest.TestCase):
    def test_memory_failures_not_desktop_reserves(self):
        from train_pilot import memory_exit, Resources, MEMORY_EXIT
        resources = Resources.__new__(Resources)
        resources.available = resources.free = Mock(return_value=.1)
        resources.check()
        journal = Mock()
        for error in [torch.OutOfMemoryError("CUDA out of memory"), MemoryError(),
                      RuntimeError("DefaultCPUAllocator: can't allocate memory")]:
            with self.assertRaises(SystemExit) as caught, memory_exit(journal):
                raise error
            self.assertEqual(caught.exception.code, MEMORY_EXIT)
        with self.assertRaisesRegex(RuntimeError, "bad shape"), memory_exit(journal):
            raise RuntimeError("bad shape")
        self.assertEqual(journal.record.call_count, 3)

    def test_read(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            row = example()
            x = clip()
            meta = [[row.task, row.source, "sample", "abc", x.grid, [0, 4, 8, 12], x.times]]
            save_file({"0": x.features}, folder / "sentences-000001.safetensors",
                      metadata=dict(rows=json.dumps(meta), revision=REV))
            self.assertEqual(read_clip(folder, row).grid, x.grid)
            with self.assertRaises(ValueError):
                read_clip(folder, replace(row, split="val"))
            with self.assertRaises(ValueError):
                read_clip(folder, replace(row, record={**row.record, "sha256": "wrong"}))
            with self.assertRaises(ValueError):
                checked_clip(row, x.features, x.grid, [0, 1, 2, 3], [0, 1, .3, 2])
            with self.assertRaises(ValueError):
                select("test", 42, folder)

    def test_launch_gate(self):
        with TemporaryDirectory() as tmp:
            run = Path(tmp)
            folder = run / "cache"
            folder.mkdir()
            path = folder / "progress.json"
            for done in (0, 2):
                path.write_text(json.dumps(dict(completed=done, total=2, output="matched")))
                with self.assertRaises(RuntimeError):
                    completed_cache(Path("changed"), run)
                if done == 0:
                    with self.assertRaises(RuntimeError):
                        completed_cache(Path("matched"), run)
            with FileLock(str(folder)+".lock"):
                with self.assertRaises(RuntimeError):
                    completed_cache(Path("matched"), run)
            self.assertEqual(completed_cache(Path("matched"), run)["completed"], 2)

    def test_bounded_prefetch_and_batches(self):
        self.assertEqual(list(prefetch(range(10), lambda i: 2*i, 4, lambda: 2)), list(range(0, 20, 2)))
        items = [clip("alphabet", 1)] * 6 + [clip("words", 8)] * 2 + [clip(t=16)]
        batches = list(microbatches(items, 4, lambda: 6, first=True))
        self.assertEqual(list(map(len, batches)), [1, 2, 4, 2])
        self.assertEqual(len(list(microbatches(items, 4, lambda: 3))), len(items))

    def test_scores(self):
        pairs = {"how2sign": [("hello", "hello")]*4, "openasl": [("", "answer")]}
        scores = translation_scores(pairs)
        self.assertAlmostEqual(scores["chrf"], 50.)
        self.assertEqual(scores["domains"]["openasl"]["empty"], 1)
        with self.assertRaises(ValueError):
            translation_scores({"how2sign": pairs["how2sign"]})

    def test_warmup(self):
        rates = [learning_rate_factor(i, 66, .05) for i in range(67)]
        self.assertGreater(rates[0], 0)
        self.assertEqual(rates[3], 1)
        self.assertGreater(rates[-2], 0)
        self.assertEqual(rates[-1], 0)


@unittest.skipUnless(MAP_PATH.is_file() and (DEST/"tokenizer.json").is_file(), "Local Qwen artifacts required")
class LocalIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import AutoProcessor
        cls.vocab = prepare_vocab()
        cls.processor = AutoProcessor.from_pretrained(cls.vocab, local_files_only=True)
        cls.prompt = Prompt(cls.processor.tokenizer)

    @unittest.skipUnless((SELECTION / "classifier.json").is_file(), "Selected manifests required")
    def test_manifests_and_signature(self):
        train, val = pilot(42)
        self.assertEqual(Counter(x.source for x in train), PILOT)
        self.assertEqual(Counter(x.source for x in val), VALIDATION)
        self.assertFalse({x.record["sha256"] for x in train} & {x.record["sha256"] for x in val})
        baseline, _ = fingerprint(Settings(), "abc", self.vocab)
        self.assertNotEqual(baseline, fingerprint(Settings(seed=12), "abc", self.vocab)[0])
        self.assertNotEqual(baseline, fingerprint(Settings(), "changed", self.vocab)[0])

    def test_prompt_matches_processor_and_hides_reference(self):
        for task in PROMPTS:
            still = task == "alphabet"
            item = clip(task, 1 if still else 2)
            media = "image" if still else "video"
            messages = [{"role": "user", "content": [{"type": media}, {"type": "text", "text": PROMPTS[task]}]}]
            text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                       enable_thinking=False)
            data = (dict(images=[torch.zeros((3, 224, 224), dtype=torch.uint8)]) if still else
                    dict(videos=[torch.zeros((4, 3, 224, 224), dtype=torch.uint8)],
                         video_metadata=[dict(fps=8, total_num_frames=16, frames_indices=[0, 4, 8, 12])],
                         do_sample_frames=False, cap_pixels_per_frame=False))
            ref = self.processor(text=[text], do_resize=False, return_tensors="pt", **data)
            encoded = self.prompt.batch([item], with_target=False)
            self.assertNotIn("labels", encoded)
            self.assertTrue(torch.equal(ref.input_ids, encoded["input_ids"]), task)
            other = replace(item, row=replace(item.row, target="Different answer"))
            self.assertTrue(torch.equal(encoded["input_ids"], self.prompt.batch(
                [other], with_target=False)["input_ids"]))
            train = self.prompt.batch([item])
            n = encoded["input_ids"].size(1)
            self.assertTrue(torch.equal(encoded["position_ids"], train["position_ids"][:, :, :n]))
            self.assertTrue(train["labels"][0, :n].eq(-100).all())
            self.assertEqual(train["labels"][0, -1].item(), self.prompt.eos)

    def test_history_mask_is_sentence_training_only(self):
        p = Prompt(self.processor.tokenizer)
        p.sentence_history_dropout = .1
        first = clip()
        val = replace(first, row=replace(first.row, split="val"))
        mixed = [first, clip("words"), clip("alphabet", 1)]
        data = p.batch(mixed)
        torch.testing.assert_close(data["history_dropout"], torch.tensor([.1, 0., 0.]))
        torch.testing.assert_close(data["labels"], self.prompt.batch(mixed)["labels"])
        self.assertNotIn("history_dropout", p.batch([val]))
        self.assertNotIn("history_dropout", p.batch([first], with_target=False))

    def test_padding_and_eos(self):
        batch = self.prompt.batch([clip(), clip("alphabet", 1)])
        self.assertEqual(batch["position_ids"].shape[:2], (4, 2))
        self.assertTrue(batch["labels"][batch["attention_mask"] == 0].eq(-100).all())
        self.assertEqual((batch["labels"] == self.prompt.eos).sum().item(), 2)

    @unittest.skipUnless((SELECTION / "classifier.json").is_file(), "Selected manifests required")
    def test_checkpoint_payload(self):
        # Use a tiny stand-in for the adapter state. Never initialize CUDA or run an update.
        run = Pilot.__new__(Pilot)
        _, run.spec = fingerprint(Settings(), "fixture", self.vocab)
        run.model, run.resources = Mock(), Mock()
        run.model.trainable_state.return_value = {"adapter": torch.ones(1)}
        run.sampler = random.Random(42)
        run.optim = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))])
        run.scheduler = torch.optim.lr_scheduler.LambdaLR(run.optim, lambda _: 1)
        run.step, run.stale, run.best = 5, 0, 24.
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "state"
            with path.open("wb") as stream, patch("torch.cuda.get_rng_state", return_value=torch.zeros(2)):
                run.save(stream)
            run.step = 0
            with patch("torch.cuda.set_rng_state") as restore:
                run.restore(path)
                restore.assert_called_once()
            run.model.restore_trainable.assert_called_once()
            self.assertEqual(run.step, 5)
            payload = torch.load(path, map_location="cpu", weights_only=True)
            self.assertIn("classifier.json", payload["interface"])
            self.assertIn("old_to_new.json", payload["interface"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
