"""The same epochs with PyTorch's DataLoader, over the x and y columns of the same .nld file.

python loader_torch.py <path.nld> <memory|memmap> <batch> <shuffle 0|1> <workers> <epochs> <max_batches>

memory: torch.utils.data.TensorDataset over tensors read into memory first (load time not counted), with the
        default per-row indexing and collation, the usual way.
memmap: x and y as numpy.memmap views of the .nld file's columns, one fancy-index per batch through a BatchSampler,
        the usual fast way for memory-mapped arrays.
Prints the same lines as loader.nls.
"""

import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import BatchSampler, DataLoader, Dataset, RandomSampler, SequentialSampler, TensorDataset

sys.path.insert(0, __file__.rsplit("/", 1)[0])
import nld  # noqa: E402


class Batches(Dataset):
    """A file, or a directory of shards; a batch of row numbers is gathered with one fancy index per shard."""

    def __init__(self, path):
        self.paths = (
            sorted(os.path.join(path, f) for f in os.listdir(path) if f.endswith(".nld"))
            if os.path.isdir(path)
            else [path]
        )
        counts = [nld.columns(p)["y"][3] for p in self.paths]
        self.starts = np.cumsum([0] + counts)
        self.n = int(self.starts[-1])
        self.x = self.y = None

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        if self.x is None:  # opened in each worker
            self.x = [nld.memmap(p, "x") for p in self.paths]
            self.y = [nld.memmap(p, "y") for p in self.paths]
        idx = np.asarray(idx)
        if len(self.paths) == 1:
            return torch.from_numpy(self.x[0][idx]), torch.from_numpy(self.y[0][idx])
        shard = np.searchsorted(self.starts, idx, side="right") - 1
        xb = np.empty((len(idx), *self.x[0].shape[1:]), dtype=self.x[0].dtype)
        yb = np.empty(len(idx), dtype=np.int64)
        for k in np.unique(shard):
            m = shard == k
            local = idx[m] - self.starts[k]
            xb[m], yb[m] = self.x[k][local], self.y[k][local]
        return torch.from_numpy(xb), torch.from_numpy(yb)


def main():
    path, kind = sys.argv[1], sys.argv[2]
    bs, shuffle, workers, epochs, maxb = (int(v) for v in sys.argv[3:8])
    g = torch.Generator().manual_seed(1)
    if kind == "memory":
        x = torch.from_numpy(np.array(nld.memmap(path, "x")))
        y = torch.from_numpy(np.array(nld.memmap(path, "y")))
        dl = DataLoader(
            TensorDataset(x, y),
            batch_size=bs,
            shuffle=bool(shuffle),
            num_workers=workers,
            generator=g,
            persistent_workers=workers > 0,
        )
    else:
        ds = Batches(path)
        sampler = RandomSampler(ds, generator=g) if shuffle else SequentialSampler(ds)
        dl = DataLoader(
            ds,
            sampler=BatchSampler(sampler, bs, drop_last=False),
            batch_size=None,
            num_workers=workers,
            persistent_workers=workers > 0,
        )
    for epoch in range(epochs):
        t0 = time.perf_counter()
        rows = ysum = 0
        for i, (xb, yb) in enumerate(dl):
            if maxb and i == maxb:
                break
            ysum += int(yb.sum())
            rows += xb.shape[0]
        print("epoch", epoch, (time.perf_counter() - t0) * 1000, rows, ysum)


if __name__ == "__main__":
    main()
