"""Visit smaller BF16 datasets first without changing feature keys or batches."""
import itertools
from collections import defaultdict


# Increasing projected BF16 payload, using the training split frame census.
ORDER = ('ms-asl', 'asl-alphabet', 'wlasl', 'asl-citizen', 'how2sign', 'openasl')


def owner(items):
    # A boundary shard belongs to whichever source is scheduled first.
    return min({row['dataset'] for _, row in items}, key=ORDER.index)


def schedule(rows, block):
    groups = defaultdict(list)
    for task in ('sentences','words','alphabet'):
        for idx,items in enumerate(itertools.batched(rows(task),block)):
            groups[owner(items)].append((task,idx,items))
    for name in ORDER:
        # Write the shards shared with another source last in each stage.
        yield from sorted(groups.pop(name, []), key=lambda work:
                          any(r['dataset'] != name for _,r in work[2]))
