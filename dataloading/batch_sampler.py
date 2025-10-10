import torch
import numpy as np
from torch.utils.data import Dataset, DataLoader

def split_given_size(a, size):
    return np.split(a, np.arange(size,len(a),size))

class RandomBagBatchSampler:
    def __init__(self, dataset, bag_sizes, batch_size, seed=1996, shuffle=True):
        self.len_dataset = len(dataset)
        self.bag_sizes = bag_sizes
        self.batch_size = batch_size
        self.rs_bagsize = np.random.RandomState(seed=seed//2)
        self.rs_bags = np.random.RandomState(seed=seed)
        self.shuffle = shuffle
        self.bag_indices = np.arange(0, self.len_dataset//len(self.bag_sizes))

    def __iter__(self):
        if self.shuffle:
            for _ in range(self.len_dataset // self.batch_size + 1):
                bag_size_idx = self.rs_bagsize.randint(len(self.bag_sizes), size=1)[0]
                #print(self.bag_sizes[bag_size_idx])
                idx_offset = self.len_dataset//len(self.bag_sizes) * bag_size_idx
                bag_idxs = self.rs_bags.choice(self.bag_indices, size=self.batch_size, replace=False) + idx_offset
                yield bag_idxs
        else:
            bag_idxs_batches = split_given_size(self.bag_indices, self.batch_size)
            for bag_size_i in range(len(self.bag_sizes)):
                idx_offset = self.len_dataset//len(self.bag_sizes) * bag_size_i
                for bag_idxs in bag_idxs_batches:
                    yield bag_idxs + idx_offset

    def __len__(self):
        return self.len_dataset // self.batch_size