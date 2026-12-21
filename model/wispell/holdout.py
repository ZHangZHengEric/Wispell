"""Fixed block-level holdout for this run, without copying the packed cache."""
from pathlib import Path
import json
from wispell.data import PackedTokenDataset

class BlockSplit(PackedTokenDataset):
    def __init__(self, dataset, indices, *, training):
        self.source = dataset
        self.training = training
        self.indices = indices
        self.train_size = len(dataset) - len(indices)
        held = set(indices)
        if len(held) != len(indices) or min(held) < 0 or max(held) >= len(dataset):
            raise ValueError("Invalid holdout indices")
        # Fill holes in the training prefix with unreserved blocks from its tail.
        holes = sorted(i for i in held if i < self.train_size)
        tail = [i for i in range(self.train_size, len(dataset)) if i not in held]
        self.remap = dict(zip(holes, tail, strict=True))

    def __len__(self):
        return self.train_size if self.training else len(self.indices)

    def _sample(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        idx = self.remap.get(index, index) if self.training else self.indices[index]
        return self.source._sample(idx)

def split_blocks(dataset, path):
    indices = json.loads(Path(path).read_text())
    if not isinstance(indices, list) or not all(type(i) is int for i in indices):
        raise ValueError('Expected integer block indices')
    if (len(indices) != 96 or not isinstance(dataset, PackedTokenDataset)
            or dataset._length != 8192 or len(dataset) <= len(indices)):
        raise ValueError("Expected the fixed 96-block, 8K split")
    return BlockSplit(dataset, indices, training=True), BlockSplit(dataset, indices, training=False)
