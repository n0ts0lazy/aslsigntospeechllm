"""Training-only contrasts for order, meaning and long-form repetition."""
from bisect import bisect_left, bisect_right
from dataclasses import replace
import math

import torch

from grounding import GroundedAlignment, FUNCTION_WORDS, distinctive_weights, long_how
from train_data import read_clip
from video_alignment import source, words

TARGETS = dict(version=1, rollout_every=8, temporal_every=4, semantic_every=2,
               semantic_overlap_limit=.60, min_shared_chars=4)
# Restrict order controls to directional actions or explicit ordered sequences.
DIRECTIONS = (("open","close"), ("push","pull"), ("enter","exit"), ("add","remove"),
              ("lift","lower"), ("raise","drop"), ("increase","decrease"),
              ("insert","extract"), ("arrive","leave"), ("attach","detach"))


def cue_words(row):
    tokens = words(row)
    if tokens & {"not","never","don","cannot","without","repeat","again","alternating"}:
        return set()
    cues = set()
    for a,b in DIRECTIONS:
        if a in tokens and b in tokens:
            return set()
        cues.update(tokens & {a,b})
    if "then" in tokens and "first" in tokens:
        cues.update(("first","then"))
    return cues


def proposal(partners, row, original):
    """Find a same-recording candidate with shared context and distinct content."""
    key, n = source(row), row.record["frames"]
    group, cfg = partners.groups[key], partners.policy
    radius = int(n * cfg["frame_tolerance"])
    lo = bisect_left(group,(n-radius,))
    hi = bisect_right(group,(n+radius,math.inf))
    a = words(row) - FUNCTION_WORDS
    best = None
    for frames, index, other in group[lo:hi]:
        if (index in (row.index,original.index) or frames < cfg["frames"]
                or other.record["sha256"] == row.record["sha256"]
                or other.record["id"] == row.record["id"] or source(other) != key):
            continue
        b = words(other) - FUNCTION_WORDS
        shared = a & b
        if (not a-b or not b-a or len(words(other)) < cfg["min_words"]
                or not any(len(x) >= TARGETS["min_shared_chars"] for x in shared)):
            continue
        overlap = len(shared) / len(a | b)
        if overlap > TARGETS["semantic_overlap_limit"]:
            continue
        rank = (-overlap,abs(n-frames),index)
        if best is None or rank < best[0]:
            best = rank,other
    return best[1] if best else None


def visual_match(anchor, donor, candidate):
    # Score on CPU, outside the GPU forward pass. This is a visual proxy.
    vectors = [x.float().mean(0) for x in (anchor,donor,candidate)]
    a,b,c = torch.nn.functional.normalize(torch.stack(vectors),dim=1)
    return bool(torch.dot(a,c) > torch.dot(a,b))


class TargetAlignment(GroundedAlignment):
    temporal = semantic = None

    def __init__(self, *args, targeted=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.targeted = targeted
        self.focus = dict(temporal=0,semantic=0,proposals=0)

    def prepare(self, window):
        index = self.windows
        super().prepare(window)
        self.temporal = self.semantic = None
        self.chosen = {}
        if not self.targeted:
            return
        if index % TARGETS["rollout_every"] == 0:
            self.probe = next((c for c in window if long_how(c.row)), None)
        # Replace at most one existing negative. Preserve both translation
        # draws and per-domain pair counts, including on repeated source rows.
        if index % TARGETS["temporal_every"] == 0:
            for clip in self.anchors.values():
                if clip.grid == (16,14,14) and cue_words(clip.row):
                    self.temporal = clip
                    return
        elif index % TARGETS["semantic_every"] == 1:
            for clip in self.anchors.values():
                candidate = proposal(self.partners,clip.row,self.selected[clip.row.index])
                if candidate is not None:
                    self.semantic = (clip,candidate)
                    return

    def negative(self, group):
        if len(group) == 1 and group[0] is self.temporal:
            # Reverse the 16 merged temporal slices, preserving all 49 spatial
            # tokens within a slice. No assumption about motion inside a pair.
            x = group[0].features
            return x.reshape(16,49,-1).flip(0).reshape_as(x)
        donor = super().negative(group)
        if self.semantic and len(group)==1 and group[0] is self.semantic[0]:
            clip, row = self.semantic
            other = read_clip(self.cache, row)
            if clip.grid != other.grid or donor is None or clip.grid != (16,14,14):
                raise ValueError("Invalid semantic training candidate")
            if visual_match(clip.features,donor,other.features):
                self.chosen[clip.row.index] = row
                return other.features
        return donor

    def token_weights(self, row, prompt, batch):
        if self.temporal is not None and self.temporal.row is row:
            # Only the contrast weights see this exclusion set. The label
            # sequence and ordinary translation loss are never rewritten.
            excluded = words(row) - cue_words(row)
            other = replace(row,target=" ".join(sorted(excluded)))
        else:
            other = self.chosen.get(row.index,self.selected[row.index])
        return distinctive_weights(row,other,prompt,batch["labels"])

    def record(self, step, tokens, loss):
        super().record(step,tokens,loss)
        self.focus["temporal"] += int(self.temporal is not None)
        self.focus["proposals"] += int(self.semantic is not None)
        self.focus["semantic"] += len(self.chosen)

    def summary(self, tokens):
        return dict(super().summary(tokens),targeted=dict(self.focus))
