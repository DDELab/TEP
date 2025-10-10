import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)
import jpegio as jio
import pandas as pd
import numpy as np
import pickle
import random
import cv2
import binascii
from itertools import compress
import os
import dataloading.decoders
from torch.utils.data import Dataset, DataLoader
import torch
import sys
from tools.jpeg_utils import *

class TrainRetriever(Dataset):

    def __init__(self, idxs=[], stego_pickle='', cover_pickle='', fv='v8', cover_entropy='', \
                 stego_entropy='', return_name=False, shuffle_features=False):
        super().__init__()
        self.fv = fv
        
        if fv == 'v7':
            stego_ds = pd.read_pickle(stego_pickle)
            stego_ds = stego_ds.loc[(stego_ds.bag_id >= idxs[0]) & (stego_ds.bag_id < idxs[1])].reset_index(drop=True)

            cover_ds = pd.read_pickle(cover_pickle)
            cover_feat = cover_ds.set_index('filename').reindex(stego_ds.filename).features.values

            stego_ds['features_cover'] = cover_feat
        elif fv == 'v8' or fv == 'v10':
            stego_ds = pd.read_pickle(stego_pickle)
            stego_ds = stego_ds.loc[(stego_ds.bag_id >= idxs[0]) & (stego_ds.bag_id < idxs[1])].reset_index(drop=True)

            cover_ds = pd.read_pickle(cover_pickle)
            cover_feat = cover_ds.set_index('filename').reindex(stego_ds.filename).features.values

            cover_entropy_ds = pd.read_csv(cover_entropy, dtype={'filename':str})
            cover_entropy_ds = cover_entropy_ds.loc[(cover_entropy_ds.bag_id >= idxs[0]) & (cover_entropy_ds.bag_id < idxs[1])].reset_index(drop=True)
            stego_entropy_ds = pd.read_csv(stego_entropy, dtype={'filename':str})
            stego_entropy_ds = stego_entropy_ds.loc[(stego_entropy_ds.bag_id >= idxs[0]) & (stego_entropy_ds.bag_id < idxs[1])].reset_index(drop=True)

            stego_ds['features_cover'] = cover_feat
            stego_ds['cover_entropy'] = cover_entropy_ds.emb.values/256/256
            stego_ds['stego_entropy'] = stego_entropy_ds.emb.values/256/256
        else:
            raise Exception(f'Unknown feature vector {fv}')

        self.ds = stego_ds
        self.total_size = (idxs[1] - idxs[0])*2
        self.index_offset = idxs[0]
        self.return_name = return_name
        self.shuffle_features = shuffle_features

    def __getitem__(self, index: int):

        label = index%2
        real_index = index//2 + self.index_offset

        stego_features = np.array(self.ds.loc[self.ds.bag_id == real_index].features.values.tolist())
        cover_features = np.array(self.ds.loc[self.ds.bag_id == real_index].features_cover.values.tolist())
        stego_entropies = np.array(self.ds.loc[self.ds.bag_id == real_index].stego_entropy.values.tolist())
        if self.fv == 'v8':
            stego_features = np.concatenate([stego_features, stego_entropies[:,None].astype(np.float32)], axis=1)
            cover_features = np.concatenate([cover_features, stego_entropies[:,None].astype(np.float32)], axis=1)
        elif self.fv == 'v10':
            stego_entropies[:] = np.mean(stego_entropies)
            stego_features = np.concatenate([stego_features, stego_entropies[:,None].astype(np.float32)], axis=1)
            cover_features = np.concatenate([cover_features, stego_entropies[:,None].astype(np.float32)], axis=1)

        filenames = np.array(self.ds.loc[self.ds.bag_id == real_index].filename.values)
        filenames = [dataloading.decoders.encode_string(x) for x in filenames]

        if label:
            features = cover_features
        else:
            features = stego_features

        ### TODO: add random shuffle
        if self.shuffle_features:
            idx_shuffle = np.arange(0, features.shape[0])
            np.random.shuffle(idx_shuffle)
            features = features[idx_shuffle, :]

        if self.return_name:
            return torch.as_tensor(features), torch.as_tensor(label), \
                torch.as_tensor(real_index), torch.as_tensor(filenames)
        else:
            return torch.as_tensor(features), torch.as_tensor(label)

    def __len__(self) -> int:
        return self.total_size

class TrainRetrieverVB(Dataset):

    def __init__(self, idxs=[], bag_sizes=[], stego_pickles=[], cover_pickle='',\
                 cover_entropies=[], stego_entropies=[], fv='v7',
                 return_name=False, shuffle_features=False):
        super().__init__()
        self.storage = {}
        self.bag_sizes = list(bag_sizes)
        self.fv = fv
        
        if fv == 'v7':
            for bag_size, stego_pickle in zip(bag_sizes, stego_pickles):
                stego_ds = pd.read_pickle(stego_pickle)
                stego_ds = stego_ds.loc[(stego_ds.bag_id >= idxs[0]) & (stego_ds.bag_id < idxs[1])].reset_index(drop=True)

                cover_ds = pd.read_pickle(cover_pickle)
                cover_feat = cover_ds.set_index('filename').reindex(stego_ds.filename).features.values
                stego_ds['features_cover'] = cover_feat
                self.storage[bag_size] = stego_ds
        elif fv == 'v8' or fv == 'v10':
            for bag_size, stego_pickle, cover_entropy, stego_entropy in \
                    zip(bag_sizes, stego_pickles, cover_entropies, stego_entropies):
                stego_ds = pd.read_pickle(stego_pickle)
                stego_ds = stego_ds.loc[(stego_ds.bag_id >= idxs[0]) & (stego_ds.bag_id < idxs[1])].reset_index(drop=True)

                cover_ds = pd.read_pickle(cover_pickle)
                cover_entropy_ds = pd.read_csv(cover_entropy, dtype={'filename':str})
                cover_entropy_ds = cover_entropy_ds.loc[(cover_entropy_ds.bag_id >= idxs[0]) & (cover_entropy_ds.bag_id < idxs[1])].reset_index(drop=True)

                stego_entropy_ds = pd.read_csv(stego_entropy, dtype={'filename':str})
                stego_entropy_ds = stego_entropy_ds.loc[(stego_entropy_ds.bag_id >= idxs[0]) & (stego_entropy_ds.bag_id < idxs[1])].reset_index(drop=True)

                cover_feat = cover_ds.set_index('filename').reindex(stego_ds.filename).features.values
                stego_ds['features_cover'] = cover_feat
                stego_ds['cover_entropy'] = cover_entropy_ds.emb.values/256/256
                stego_ds['stego_entropy'] = stego_entropy_ds.emb.values/256/256
                self.storage[bag_size] = stego_ds
                #print(self.storage[bag_size])
        else:
            raise Exception(f'Unknown feature vector {fv}')

        self.total_size = (idxs[1] - idxs[0])*2*len(self.bag_sizes)
        self.size_per_bagsize = self.total_size//len(self.bag_sizes)
        self.index_offset = idxs[0]
        self.return_name = return_name
        self.shuffle_features = shuffle_features

    def __getitem__(self, index: int):

        #print('index', index)
        bag_size = self.bag_sizes[index//self.size_per_bagsize]
        #print('bag_size', bag_size)
        index = index%self.size_per_bagsize
        real_index = index//2 + self.index_offset
        label = index%2

        stego_features = np.array(self.storage[bag_size].loc[self.storage[bag_size].bag_id == real_index].features.values.tolist())
        cover_features = np.array(self.storage[bag_size].loc[self.storage[bag_size].bag_id == real_index].features_cover.values.tolist())
        stego_entropies = np.array(self.storage[bag_size].loc[self.storage[bag_size].bag_id == real_index].stego_entropy.values.tolist())
        if self.fv == 'v8':
            stego_features = np.concatenate([stego_features, stego_entropies[:,None].astype(np.float32)], axis=1)
            cover_features = np.concatenate([cover_features, stego_entropies[:,None].astype(np.float32)], axis=1)
        elif self.fv == 'v10':
            stego_entropies[:] = np.mean(stego_entropies)
            stego_features = np.concatenate([stego_features, stego_entropies[:,None].astype(np.float32)], axis=1)
            cover_features = np.concatenate([cover_features, stego_entropies[:,None].astype(np.float32)], axis=1)

        filenames = np.array(self.storage[bag_size].loc[self.storage[bag_size].bag_id == real_index].filename.values)
        filenames = [dataloading.decoders.encode_string(x) for x in filenames]

        if label:
            features = cover_features
        else:
            features = stego_features

        if self.shuffle_features:
            idx_shuffle = np.arange(0, features.shape[0])
            np.random.shuffle(idx_shuffle)
            features = features[idx_shuffle, :]

        if self.return_name:
            return torch.as_tensor(features), torch.as_tensor(label), torch.as_tensor(filenames)
        else:
            return torch.as_tensor(features), torch.as_tensor(label)

    def __len__(self) -> int:
        return self.total_size