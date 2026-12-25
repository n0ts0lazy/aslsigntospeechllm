"""Epoch 3 continuation. Auxiliary training uses only the current training window."""
import csv
import re

import torch
from torch.nn import functional as F

from control import now
from video_alignment import Alignment, paired_backward, words


CORRECTION = dict(version=1, long_frames=176, prefer_every=2, content_boost=2.,
                  rollout_every=16, rollout_length=64, unlikelihood=0.5,
                  max_penalties=8, ngram=5, window=48, occurrences=3, rerank_cost=2.)
WORD_LOOPS = dict(version=1, words=4, occurrences=3, protect_reference=True)

FUNCTION_WORDS = set("""the a an and so as it but if or of on in for from to then that
    this at with by is am are were was be been being will would should can could
    have had has do does did i we he she you they me him her them my your their
    our its here there very just really like going want""".split())


def distinctive_weights(row, other, prompt, labels):
    """Double the weight of distinguishing words in the comparison only."""
    if any(r.split != "train" or r.task != "sentences" for r in (row, other)):
        raise ValueError("Expected training sentences only")
    encoded = prompt.tok(row.target, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    if [*ids, prompt.eos] != labels[labels != -100].tolist():
        raise ValueError("Token offsets do not match the supervised answer")
    excluded = FUNCTION_WORDS | words(other)
    marked = set()
    for match in re.finditer(r"\w+", row.target):
        if match.group().casefold() not in excluded:
            marked.update(range(*match.span()))
    weights = [CORRECTION["content_boost"] if any(j in marked for j in range(a, b)) else 1.
               for a, b in encoded["offset_mapping"]]
    result = torch.tensor(weights + [0.], dtype=torch.float32)
    return result / result.sum()


def loop_at(tokens, candidate):
    """Only generated tokens participate. Overlapping occurrences count."""
    n = CORRECTION["ngram"]
    tail = tokens[-(CORRECTION["window"] - 1):]
    if len(tail) < n:
        return False
    target = [*tail[-(n-1):], candidate]
    return sum(tail[i:i+n] == target for i in range(len(tail)-n+1)) >= CORRECTION["occurrences"]-1


def starts_third(tokens, candidate):
    """Catch an adjacent phrase before the third copy is already underway."""
    return any(tokens[-n] == candidate and tokens[-n:] == tokens[-2*n:-n]
               for n in range(4, min(len(tokens), CORRECTION["window"])//2 + 1))


def rerank(tokens, candidate, logits):
    adjacent = starts_third(tokens, candidate)
    if not adjacent and not loop_at(tokens, candidate):
        return candidate
    adjusted = logits.float().clone()
    if adjacent:
        adjusted[candidate] = -torch.inf
    else:
        adjusted[candidate] -= CORRECTION["rerank_cost"]
    return adjusted.argmax().item()


def penalty_positions(tokens, answer, stops):
    n = CORRECTION["ngram"]
    allowed = {tuple(answer[i:i+n]) for i in range(len(answer)-n+1)}
    return [j for j, token in enumerate(tokens)
            if token not in stops and loop_at(tokens[:j], token)
            and tuple(tokens[j-n+1:j+1]) not in allowed][:CORRECTION["max_penalties"]]


def combined_positions(tokens, answer, stops, tokenizer):
    """Add repeated four-word endings only when their actual token offsets are known."""
    if set(tokens).intersection(tokenizer.all_special_ids) or not tokens:
        return []
    positions = set(penalty_positions(tokens, answer, stops))
    if len(positions) == CORRECTION["max_penalties"]:
        return sorted(positions)
    text = tokenizer.decode(tokens, clean_up_tokenization_spaces=False)
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    if encoded["input_ids"] != tokens:
        # Decoding is not one-to-one for all byte sequences. Keep known token hits only.
        return sorted(positions)
    gold = tokenizer.decode(answer, clean_up_tokenization_spaces=False).lower().split()
    width = WORD_LOOPS["words"]
    protected = {tuple(gold[i:i+width]) for i in range(len(gold)-width+1)}
    nt = CORRECTION["ngram"]
    allowed = {tuple(answer[i:i+nt]) for i in range(len(answer)-nt+1)}
    words, counts = [], {}
    offsets = encoded["offset_mapping"]
    for match in re.finditer(r"\S+", text):
        words.append(match.group().lower())
        if len(words) < width:
            continue
        phrase = tuple(words[-width:])
        counts[phrase] = counts.get(phrase, 0) + 1
        if counts[phrase] < WORD_LOOPS["occurrences"] or phrase in protected:
            continue
        j = next((j for j, (start, end) in enumerate(offsets) if start < match.end() == end), None)
        if (j is not None and tokens[j] not in stops and tokens[:j+1] != answer[:j+1]
                and tuple(tokens[max(0, j-nt+1):j+1]) not in allowed):
            positions.add(j)
            if len(positions) == CORRECTION["max_penalties"]:
                break
    return sorted(positions)


def negative_loss(logits, targets):
    """Sum -log(1-p) in fp32 without subtracting nearly equal probabilities."""
    logits = logits.float()
    col = targets[:, None]
    wrong = logits.gather(1, col).squeeze(1)
    alternative = logits.scatter(1, col, -torch.inf).logsumexp(1)
    return F.softplus(wrong - alternative).sum()


def loop_batch(inputs, tokens, positions):
    # Include only the causal prefix through the last penalized token.
    ids = inputs["input_ids"]
    tail = ids.new_tensor([tokens[:positions[-1]+1]])
    length = tail.size(1)
    pos = inputs["position_ids"]
    ext = pos[..., -1:] + torch.arange(1, length+1, device=pos.device)
    labels = torch.full_like(tail, -100)
    labels[:, positions] = tail[:, positions]
    return dict(inputs, input_ids=torch.cat((ids, tail), 1),
                position_ids=torch.cat((pos, ext), -1),
                attention_mask=F.pad(inputs["attention_mask"], (0, length), value=1),
                labels=F.pad(labels, (ids.size(1), 0), value=-100))


def long_how(row):
    return (row.task == "sentences" and row.source == "how2sign"
            and row.record["frames"] >= CORRECTION["long_frames"])


class GroundedAlignment(Alignment):
    def __init__(self, *args, word_loops=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.word_loops = word_loops
        self.windows = self.long_pairs = self.rollouts = self.penalties = 0
        self.ul_sum = 0.

    def prepare(self, window):
        if any(c.row.split != "train" for c in window):
            raise ValueError("Training windows only")
        self.probe = None
        self.ul = self.npen = self.decoded = 0
        self.token_hits = self.added_hits = 0
        priority = self.windows % CORRECTION["prefer_every"] == 0
        if self.windows % CORRECTION["rollout_every"] == 0:
            self.probe = next((c for c in window if long_how(c.row)), None)
        anchors = sorted(window, key=lambda c: not long_how(c.row)) if priority else window
        super().prepare(anchors)
        self.long_pair = int(any(long_how(c.row) and c.row.index in self.selected for c in window))
        self.long_pairs += self.long_pair
        self.windows += 1

    def token_weights(self, row, prompt, batch):
        return distinctive_weights(row, self.selected[row.index], prompt, batch["labels"])

    def backward(self, model, batch, wrong, count):
        weights = batch.pop("contrast_weights")
        loss, stats = paired_backward(model, batch, wrong, count, self.partners.policy, weights)
        self.stats.append(stats)
        return loss

    def penalize_loop(self, model, prompt):
        from train_pilot import transfer
        clip = self.probe
        if clip is None:
            return
        if clip.row.split != "train" or not model.training:
            raise ValueError("Unlikelihood requires a training clip")
        inputs = transfer(prompt.batch([clip], with_target=False))
        # Keep subsequent adapter dropout draws identical with or without this branch.
        with torch.random.fork_rng(devices=[inputs["input_ids"].device.index]):
            try:
                model.eval()
                with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                    tokens = model.generate(**inputs, eos_token_id=prompt.stops,
                                            max_new_tokens=CORRECTION["rollout_length"])
            finally:
                model.train()
            self.rollouts += 1
            self.decoded = len(tokens)
            if set(tokens).intersection(prompt.tok.all_special_ids):
                return
            answer = prompt.tok.encode(clip.row.target, add_special_tokens=False)
            positions = penalty_positions(tokens, answer, prompt.stops)
            if self.word_loops:
                baseline = set(positions)
                self.token_hits = len(baseline)
                positions = combined_positions(tokens, answer, prompt.stops, prompt.tok)
                self.added_hits = len(set(positions) - baseline)
            if not positions:
                return
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits, targets = model.target_logits(**loop_batch(inputs, tokens, positions))
                penalty = CORRECTION["unlikelihood"] * negative_loss(logits, targets)
            if not torch.isfinite(penalty):
                raise FloatingPointError("Non-finite repetition penalty")
            # pilot_step divides all accumulated gradients by the same target count.
            penalty.backward()
            self.npen = len(positions)
            self.penalties += self.npen
            self.ul = penalty.detach().item()
            self.ul_sum += self.ul

    def record(self, step, tokens, loss):
        super().record(step, tokens, loss)
        row = dict(timestamp=now(), epoch=self.epoch, attempt=self.attempt, step=step,
                   long_pair=self.long_pair, rollout=int(self.probe is not None),
                   decoded=self.decoded, penalties=self.npen, unlikelihood=self.ul/tokens)
        with self.path.with_name("grounding.csv").open("a", newline="", encoding="utf8") as out:
            writer = csv.DictWriter(out, fieldnames=list(row))
            if out.tell() == 0:
                writer.writeheader()
            writer.writerow(row)
        if self.word_loops and self.probe is not None:
            audit = dict(epoch=self.epoch, attempt=self.attempt, step=step, index=self.probe.row.index,
                         decoded=self.decoded, token_hits=self.token_hits,
                         added_word_hits=self.added_hits, penalties=self.npen)
            with self.path.with_name("word_loops.csv").open("a", newline="", encoding="utf8") as out:
                writer = csv.DictWriter(out, fieldnames=list(audit))
                if out.tell() == 0:
                    writer.writeheader()
                writer.writerow(audit)

    def summary(self, tokens):
        return dict(super().summary(tokens), long_pairs=self.long_pairs, rollouts=self.rollouts,
                    penalties=self.penalties, unlikelihood=self.ul_sum/tokens)
