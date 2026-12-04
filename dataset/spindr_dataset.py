#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""通用 LMDB record 数据集（§1.36）：读 build_spindr_lmdb 产出的 LMDB，
返回与 CrossDocked 完全相同 schema 的样本，可直接进 collate_atomspace / ConcatDataset。

键约定：build_spindr_lmdb 用 str(0..N-1) 当 LMDB key + spindr_split.pt 记同样的整数。
本类**按数字排序** keys，保证 __getitem__(i) 取到的就是 key=str(i) 的 record →
spindr_split 里的整数 key 等于这里的位置 idx，ConcatDataset 偏移后一一对应。
"""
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
        # 按数字排序，保证 idx == 整数 key（与 spindr_split 对齐）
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
