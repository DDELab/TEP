import numpy as np
import sys
import collections
import pandas as pd
import torch
from tqdm import tqdm

from sklearn.metrics import roc_curve
from sklearn.metrics import roc_auc_score
from sklearn.metrics import roc_curve, auc
from torch.utils.data import DataLoader
from pathlib import Path

from tools.options_utils import get_args_cli_yaml
from dataloading.retriever import TrainRetriever, TrainRetrieverVB
from models.models import get_net

def check_nans(*args):
    for ar in args:
        if np.isnan(ar).any():
            return True
    return False

def wauc(y_true, y_pred):
    """
    https://www.kaggle.com/anokas/weighted-auc-metric-updated
    """
    tpr_thresholds = [0.0, 0.4, 1.0]
    weights = [2, 1]
    fpr, tpr, thresholds = roc_curve(y_true, y_pred, pos_label=1, drop_intermediate=False)
    if check_nans(fpr, tpr):
        return np.nan
    areas = np.array(tpr_thresholds[1:]) - np.array(tpr_thresholds[:-1])
    normalization = np.dot(areas, weights)

    competition_metric = 0
    for idx, weight in enumerate(weights):
        y_min = tpr_thresholds[idx]
        y_max = tpr_thresholds[idx + 1]
        mask = (y_min < tpr) & (tpr < y_max)
        if mask.sum()==0:
            continue 
        x_padding = np.linspace(fpr[mask][-1], 1, 100)
        x = np.concatenate([fpr[mask], x_padding])
        y = np.concatenate([tpr[mask], [y_max] * len(x_padding)])
        y = y - y_min  
        score = auc(x, y)
        submetric = score * weight
        competition_metric += submetric

    return competition_metric/normalization

def pe(y_true, y_pred):
    fpr, tpr, thresholds = roc_curve(y_true, y_pred, pos_label=1, drop_intermediate=False)
    if check_nans(fpr, tpr):
        return np.nan
    P = 0.5*(fpr+(1-tpr))
    return min(P[P>0])

################################################################################

bag_sizes = [  2,    4,    8,   16,   32,   64]
payloads =  [0.8,  0.476,  0.283,  0.168,  0.1,  0.06]
test_idx = [10000, 15000]
stego_pkls = [
    '/media/bs_spat/bags/split2AB_cont_trans_v2/hill_0.8_bpp/ims/p_1_bs_2/features_q_1.pkl',
    '/media/bs_spat/bags/split2AB_cont_trans_v2/hill_0.476_bpp/ims/p_1_bs_4/features_q_1.pkl',
    '/media/bs_spat/bags/split2AB_cont_trans_v2/hill_0.283_bpp/ims/p_1_bs_8/features_q_1.pkl',
    '/media/bs_spat/bags/split2AB_cont_trans_v2/hill_0.168_bpp/ims/p_1_bs_16/features_q_1.pkl',
    '/media/bs_spat/bags/split2AB_cont_trans_v2/hill_0.1_bpp/ims/p_1_bs_32/features_q_1.pkl',
    '/media/bs_spat/bags/split2AB_cont_trans_v2/hill_0.06_bpp/ims/p_1_bs_64/features_q_1.pkl',
  ]

stego_entropies = [
    '/media/bs_spat/bags/split2AB_cont_trans_v2/hill_0.8_bpp/ims/p_1_bs_2/entropy_q_1.csv',
    '/media/bs_spat/bags/split2AB_cont_trans_v2/hill_0.476_bpp/ims/p_1_bs_4/entropy_q_1.csv',
    '/media/bs_spat/bags/split2AB_cont_trans_v2/hill_0.283_bpp/ims/p_1_bs_8/entropy_q_1.csv',
    '/media/bs_spat/bags/split2AB_cont_trans_v2/hill_0.168_bpp/ims/p_1_bs_16/entropy_q_1.csv',
    '/media/bs_spat/bags/split2AB_cont_trans_v2/hill_0.1_bpp/ims/p_1_bs_32/entropy_q_1.csv',
    '/media/bs_spat/bags/split2AB_cont_trans_v2/hill_0.06_bpp/ims/p_1_bs_64/entropy_q_1.csv',
]

################################################################################

ckpt = "/home/ekaziak1/LogFiles/pooler_transformer/simple_vit/expVb_vit_2_8bs_fv8/checkpoints/epoch52-val_wAUC0.9288.ckpt"

################################################################################

device = 'cuda:1'
params = "".join(ckpt.split('checkpoints')[0]) + "tensorboard/hparams.yaml"
args = get_args_cli_yaml(cfg_path=params)
print(f'pi_{args.logging.eid}.npy')

model = get_net(args.model.backbone, num_classes=2, in_chans=1,
                ckpt_path=ckpt, strict_loading=True, emb_size=513)
model.eval()
model.to(device)

for bag_size, payload, stego_pkl, stego_entropy in zip(bag_sizes, payloads, stego_pkls, stego_entropies):
    retriever = TrainRetriever(idxs=test_idx, \
        cover_pickle = args.dataset.cover_pkl,
        stego_pickle = stego_pkl,
        cover_entropy = stego_entropy,
        stego_entropy = stego_entropy,
        fv = 'v8',
        return_name = False,\
        shuffle_features=False)
    loader = DataLoader(dataset=retriever, batch_size=128, drop_last=False, num_workers=24)

    labels_arr, logits_arr = [], []
    for bags, label in tqdm(loader):
        labels_arr.extend(label.numpy())

        with torch.no_grad():
            logits = model.forward(bags.to(device)).cpu().numpy()[:,1]
        logits_arr.extend(logits)
    
    wauc_score, pe_score = wauc(labels_arr, logits_arr), pe(labels_arr, logits_arr)
    print(f'Bag size {bag_size}, payload {payload}, {np.round(wauc_score, 4)} wauc, {np.round(pe_score, 4)} pe')
    logit_data = {'y_test': labels_arr, 'X_test': [], 'y_test_pred': logits_arr}
    np.save(f'{Path(stego_pkl).parent}/pi_{args.logging.eid}.npy', logit_data)