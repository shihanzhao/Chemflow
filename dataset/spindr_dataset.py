#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import pickle
import lmdb
from torch.utils.data import Dataset


class LmdbRecordDataset(Dataset):
    def __init__(self, lmdb_path, transform=None):
        self.path = lmdb_path
        self.transform = transform
        self.db = None
        self.keys = None

    def _connect(self):
        self.db = lmdb.open(
            self.path, map_size=100 * (1024 ** 3),
            create=False, subdir=False, readonly=True,
            lock=False, readahead=False, meminit=False,
        )
        with self.db.begin() as txn:
            keys = list(txn.cursor().iternext(values=False))

        self.keys = sorted(keys, key=lambda k: int(k.decode()))

    def __len__(self):
        if self.db is None:
            self._connect()
        return len(self.keys)

    def __getitem__(self, idx):
        if self.db is None:
            self._connect()
        d = pickle.loads(self.db.begin().get(self.keys[idx]))
        if self.transform is not None:
            d = self.transform(d)
        return d
