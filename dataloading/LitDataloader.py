import os
import sys
import random
import pandas as pd
from typing import Optional, Generator, Union, IO, Dict, Callable
from pathlib import Path
from braceexpand import braceexpand
import argparse
import glob
import pytorch_lightning as pl
from dataloading.retriever import TrainRetrieverVB
from dataloading.batch_sampler import RandomBagBatchSampler
#from dataloading.augmentations import get_train_transforms, get_valid_transforms
from torch.utils.data import DataLoader
import torch

def cat_collate_fn(data): 
    # used for pair-constraint
    data = zip(*data)
    return tuple(torch.cat(x) for x in data)

class LitStegoDataModule(pl.LightningDataModule):

    def __init__(self, args) -> None:

        super().__init__()
        self.args = args
        # register in_chans
        self.in_chans = 1
        # register num_classes for later use
        self.num_classes = 2
        if 'fv' in self.args.dataset.keys():
            if args.dataset.fv == 'v8' or args.dataset.fv == 'v10':
                self.embedding_size = 513
            else:
                self.embedding_size = 512

    def prepare_data(self) -> None:
        # do smth if you need
        pass

    def setup(self, stage: Optional[str] = None):

        ## for backward compatibility
        fv = ''
        stego_entropies = ''
        cover_entropies = ''
        if 'fv' in self.args.dataset.keys():
            fv = self.args.dataset.fv
            if fv == 'v8' or fv == 'v10':
                stego_entropies = self.args.dataset.stego_entropies
                cover_entropies = self.args.dataset.cover_entropies
        else:
            fv = 'v7'
        ##

        self.train_dataset = TrainRetrieverVB(
            idxs=self.args.dataset.train_idx,
            bag_sizes=self.args.dataset.bag_sizes,
            cover_pickle=self.args.dataset.cover_pkl,
            stego_pickles=self.args.dataset.stego_pkls,
            fv=fv,
            cover_entropies=cover_entropies,
            stego_entropies=stego_entropies,
            shuffle_features=True
        )
        
        self.valid_dataset = TrainRetrieverVB(
            idxs=self.args.dataset.val_idx,
            bag_sizes=self.args.dataset.bag_sizes,
            cover_pickle=self.args.dataset.cover_pkl,
            stego_pickles=self.args.dataset.stego_pkls,
            fv=fv,
            cover_entropies=cover_entropies,
            stego_entropies=stego_entropies,
        )
        
    def train_dataloader(self):
        bsampler = RandomBagBatchSampler(self.train_dataset, self.args.dataset.bag_sizes,\
                                         self.args.training.batch_size, seed=1996, shuffle=True)
        loader = DataLoader(dataset=self.train_dataset, batch_sampler=bsampler, num_workers=self.args.dataset.num_workers)
        return loader

    def val_dataloader(self):
        bsampler = RandomBagBatchSampler(self.valid_dataset, self.args.dataset.bag_sizes,\
                                         self.args.training.batch_size, shuffle=False)
        loader = DataLoader(dataset=self.valid_dataset, batch_sampler=bsampler, num_workers=self.args.dataset.num_workers)
        return loader

    # add predict_dataloader(self) ??
