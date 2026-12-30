"""FIFO training data. Each stored step's frames (all cameras, uint8) are one zstd-compressed blob,
compressed by the rollout worker that recorded them; a sample decompresses its rows on a thread
pool (`CGPL_DECODE_THREADS`, default 8) and returns the same arrays a dense buffer would.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import zstandard

from cgpl.opd.student import SIZE

FIELDS = ("prop", "priv", "label")


class Buffer:
    def __init__(self, cap: int, prop_dim: int, priv_dim: int, n_cams: int, act_dim: int):
        self.shape = (n_cams, 3, SIZE, SIZE)
        self.frame_bytes = int(np.prod(self.shape))
        self.img: list[bytes | None] = [None] * cap
        self.prop = np.empty((cap, prop_dim), np.float32)
        self.priv = np.empty((cap, priv_dim), np.float32)
        self.label = np.empty((cap, act_dim), np.float32)
        self.cap, self.n, self.i = cap, 0, 0
        self.workers = max(1, int(os.environ.get("CGPL_DECODE_THREADS", "8")))
        self.pool = ThreadPoolExecutor(self.workers) if self.workers > 1 else None

    def add(self, e: dict) -> None:
        k = len(e["label"])
        idx = (np.arange(k) + self.i) % self.cap
        for j, slot in enumerate(idx):
            self.img[slot] = e["img"][j]
        for name in FIELDS:
            getattr(self, name)[idx] = e[name]
        self.i = (self.i + k) % self.cap
        self.n = min(self.n + k, self.cap)

    def sample(self, b: int, rng):
        j = np.sort(rng.integers(0, self.n, b))
        img = np.empty((b, *self.shape), np.uint8)

        def decode(lo: int, hi: int) -> None:
            dec = zstandard.ZstdDecompressor()   # a context is not shared between threads
            for row in range(lo, hi):
                raw = dec.decompress(self.img[j[row]], max_output_size=self.frame_bytes)
                if len(raw) != self.frame_bytes:
                    raise ValueError(f"stored frame has {len(raw)} bytes, expected {self.frame_bytes}")
                img[row] = np.frombuffer(raw, np.uint8).reshape(self.shape)

        if self.pool and b >= 64:
            edges = np.linspace(0, b, self.workers + 1, dtype=int)
            list(self.pool.map(decode, edges[:-1], edges[1:]))
        else:
            decode(0, b)
        return (img, *(getattr(self, name)[j] for name in FIELDS))

    def close(self) -> None:
        if self.pool:
            self.pool.shutdown(wait=True)
