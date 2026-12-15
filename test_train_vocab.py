"""Offline CPU checks. Uses local tokenizer files and tiny synthetic tensors only."""
import json
import unittest

import torch
from transformers import AutoConfig, AutoProcessor, GenerationConfig, SuppressTokensLogitsProcessor

from train_vocab import (DEST, MAP_PATH, SIZE, ORIGINAL_SIZE, TEXT_ROWS, VocabMap, gather_rows,
                         load_map, prepare_vocab, remap_metadata)


class VocabTests(unittest.TestCase):
    def test_metadata(self):
        mapping = VocabMap((0, 2, 4), (0, -1, 1, -1, 2))
        full = dict(text_config=dict(vocab_size=5, eos_token_id=[0, 4]),
                    bad_words_ids=[[4, 2]], stop_token_ids=[4], suppress_tokens=[2],
                    forced_decoder_ids=[[4, 2]], sequence_bias=[[[4], 2.0]], max_length=4)
        compact = remap_metadata(full, mapping)
        self.assertEqual(compact, dict(text_config=dict(vocab_size=3, eos_token_id=[0, 2]),
                         bad_words_ids=[[2, 1]], stop_token_ids=[2], suppress_tokens=[1],
                         forced_decoder_ids=[[4, 1]], sequence_bias=[[[2], 2.0]], max_length=4))
        with self.assertRaises(ValueError):
            remap_metadata(compact, mapping)
        for invalid in (-1, 1, 5, False):
            with self.assertRaises(ValueError):
                mapping.compact(invalid)
        with self.assertRaises(ValueError):
            mapping.original(-1)
        with self.assertRaises(ValueError):
            remap_metadata(dict(eos_token_id=3), mapping)

    def test_untied_weights_and_logits(self):
        mapping = load_map() if MAP_PATH.is_file() else VocabMap((0, 2, 4), (0, -1, 1, -1, 2))
        embedding = torch.arange(len(mapping.old_to_new) * 2, dtype=torch.float32).reshape(-1, 2)
        output = embedding.flip(0)
        ids = torch.tensor(mapping.new_to_old)
        inputs = gather_rows(embedding, mapping)
        head = gather_rows(output, mapping)
        self.assertTrue(torch.equal(inputs, embedding[ids]))
        self.assertTrue(torch.equal(head, output[ids]))
        hidden = torch.tensor([[0.5, 1.0], [-1.0, 2.0]])
        self.assertTrue(torch.equal(hidden @ head.T, (hidden @ output.T)[:, ids]))
        with self.assertRaises(ValueError):
            gather_rows(head, mapping)


@unittest.skipUnless(MAP_PATH.is_file() and (DEST / "tokenizer.json").is_file(),
                     "Requires local Qwen tokenizer and audited vocabulary")
class LocalProcessorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = prepare_vocab()
        cls.mapping = load_map()
        cls.base = AutoProcessor.from_pretrained(DEST, local_files_only=True)
        cls.small = AutoProcessor.from_pretrained(cls.folder, local_files_only=True)

    def test_bundle(self):
        self.assertEqual(self.folder, prepare_vocab())
        for name in ("old_to_new", "new_to_old"):
            self.assertEqual(tuple(json.loads((self.folder / (name + ".json")).read_bytes())),
                             getattr(self.mapping, name))
        self.assertEqual(self.mapping.old_to_new.count(-1), ORIGINAL_SIZE - SIZE)
        config = AutoConfig.from_pretrained(self.folder, local_files_only=True)
        self.assertEqual(config.text_config.vocab_size, SIZE)
        self.assertEqual(len(self.small.tokenizer), TEXT_ROWS)
        for field in ("image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id"):
            self.assertEqual(getattr(self.small, field), getattr(config, field))
            self.assertEqual(self.mapping.original(getattr(config, field)), getattr(self.base, field))
        for old, token in self.base.tokenizer.added_tokens_decoder.items():
            new = self.mapping.compact(old)
            self.assertEqual(self.small.tokenizer.encode(token.content, add_special_tokens=False), [new])
        generation = GenerationConfig.from_pretrained(self.folder, local_files_only=True)
        self.assertEqual(generation.eos_token_id, config.text_config.eos_token_id)
        self.assertEqual(generation.pad_token_id, self.small.tokenizer.pad_token_id)
        self.assertEqual(generation.suppress_tokens, list(range(TEXT_ROWS, SIZE)))
        mask = SuppressTokensLogitsProcessor(generation.suppress_tokens)
        scores = mask(torch.zeros((1, 1), dtype=torch.long), torch.zeros((1, SIZE)))
        self.assertTrue(scores[:, :TEXT_ROWS].isfinite().all())
        self.assertTrue(scores[:, TEXT_ROWS:].isneginf().all())

    def test_chat_and_video(self):
        messages = [{"role": "user", "content": "Is it 21?"},
                    {"role": "assistant", "content": "No."},
                    {"role": "user", "content": [{"type": "video"}, {"type": "text", "text": "Translate."}]}]
        options = dict(tokenize=False, add_generation_prompt=True, enable_thinking=True,
                       tools=[{"type": "function", "function": {"name": "translate", "parameters": {}}}])
        text = self.base.tokenizer.apply_chat_template(messages, **options)
        self.assertEqual(text, self.small.apply_chat_template(messages, **options))
        self.assertIn("<think>", text)
        self.assertIn("<tools>", text)

        def process(processor):
            return processor(text=[text], videos=[torch.zeros((4, 3, 224, 224), dtype=torch.uint8)],
                             video_metadata=[dict(fps=8, total_num_frames=16, frames_indices=[0, 4, 8, 12])],
                             do_sample_frames=False, do_resize=False, cap_pixels_per_frame=False, return_tensors="pt")
        full, small = process(self.base), process(self.small)
        self.assertEqual(small.video_grid_thw.tolist(), [[2, 14, 14]])
        self.assertTrue(torch.equal(full.video_grid_thw, small.video_grid_thw))
        ids = small.input_ids[0].tolist()
        self.assertEqual(ids.count(self.small.video_token_id), 98)
        self.assertEqual([self.mapping.original(i) for i in ids], full.input_ids[0].tolist())
        self.assertIn("<0.2 seconds>", self.small.tokenizer.decode(ids))
        self.assertIn("<1.2 seconds>", self.small.tokenizer.decode(ids))

    @unittest.skipUnless((DEST / "model.safetensors.index.json").exists(), "Requires local weight index")
    def test_sampled_checkpoint_rows(self):
        # Only read six rows per matrix. No model load, device transfer or full conversion.
        from safetensors import safe_open
        from train_model import _compact_rows
        files = json.loads((DEST / "model.safetensors.index.json").read_bytes())["weight_map"]
        compact_ids = [0, 40000, 90000, self.small.video_token_id, TEXT_ROWS - 1, SIZE - 1]
        rows = torch.tensor([self.mapping.original(i) for i in compact_ids])
        hidden = torch.linspace(-1, 1, 4096)
        for key in ("model.language_model.embed_tokens.weight", "lm_head.weight"):
            with safe_open(DEST / files[key], framework="pt", device="cpu") as reader:
                source = reader.get_tensor(key)  # safetensors memory mapping
                self.assertEqual(tuple(source.shape), (ORIGINAL_SIZE, 4096))
                selected = _compact_rows(source, rows, "cpu")
                expected = torch.stack([source[i] for i in rows.tolist()])
                self.assertTrue(torch.equal(selected, expected))
                self.assertTrue(torch.equal(selected.float() @ hidden, expected.float() @ hidden))

    def test_text(self):
        for text in ("Renée didn't sign 123.45", "def f(a): return a + 2", "A: no. B: yes. " * 512):
            ids = self.small.tokenizer.encode(text)
            self.assertEqual([self.mapping.original(i) for i in ids], self.base.tokenizer.encode(text))
        for text in ("Olá, नमस्ते, 你好! 👋", "বাংলা এবং English"):
            self.assertEqual(self.small.tokenizer.decode(self.small.tokenizer.encode(text)), text)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
