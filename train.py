"""Step 4: train the Transformer Encoder Pooler.

    python train.py --config configs/default.yaml
    python train.py --config configs/default.yaml train.epochs=30 data.use_alpha=false

Uses bags with split == "train" for training and split == "val" for checkpoint
selection (best validation wAUC). Features come from data.features; if that file
doesn't exist, the frozen SRNet in extractor.weights is run once to create it.
"""
import argparse
import csv
import os
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from tep.config import load_config
from tep.data import (read_bags, load_or_build_features, extractor_id, BagPairs, collate_pairs,
                      SameSizeBatchSampler, autocast)
from tep.engine import predict
from tep.metrics import wauc, pe
from tep.pooler import TEP, save_tep
from tep.srnet import load_srnet


def make_loader(ds, tcfg, shuffle):
    if tcfg["same_size_batches"]:
        sampler = SameSizeBatchSampler(ds.sizes, tcfg["batch_size"], shuffle=shuffle, seed=tcfg["seed"])
        return DataLoader(ds, batch_sampler=sampler, collate_fn=collate_pairs,
                          num_workers=tcfg["num_workers"], persistent_workers=tcfg["num_workers"] > 0)
    return DataLoader(ds, batch_size=tcfg["batch_size"], shuffle=shuffle, collate_fn=collate_pairs,
                      num_workers=tcfg["num_workers"], persistent_workers=tcfg["num_workers"] > 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("overrides", nargs="*", help="key.sub=value")
    args = ap.parse_args()
    cfg = load_config(args.config, args.overrides)
    dcfg, ecfg, mcfg, tcfg = cfg["data"], cfg["extractor"], cfg["model"], cfg["train"]

    torch.manual_seed(tcfg["seed"]); np.random.seed(tcfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(tcfg["out_dir"], exist_ok=True)

    # --- data: features are extracted once by the frozen SRNet and cached
    df, labeled = read_bags(dcfg["bags"], need_split=True, need_alpha=dcfg["use_alpha"])
    if not labeled:
        raise SystemExit("training needs a bag table with cover and stego columns")
    feats = load_or_build_features(
        df, labeled, dcfg["features"],
        extractor_fn=lambda: load_srnet(ecfg["weights"], device=device),
        ext_id=extractor_id(ecfg["weights"]),
        root=dcfg["root"], batch_size=ecfg["batch_size"],
        num_workers=ecfg["num_workers"], device=device)
    train_df, val_df = df[df.split == "train"], df[df.split == "val"]
    if len(train_df) == 0 or len(val_df) == 0:
        raise SystemExit(f"need bags with split 'train' and 'val' (found splits: {sorted(df.split.unique())})")
    train_ds = BagPairs(train_df, feats, dcfg["use_alpha"])
    val_ds = BagPairs(val_df, feats, dcfg["use_alpha"])
    print(f"[tep] {len(train_ds)} train / {len(val_ds)} val bag pairs, "
          f"train bag sizes {sorted(set(train_ds.sizes))}, device {device}")
    train_loader = make_loader(train_ds, tcfg, shuffle=True)
    val_loader = make_loader(val_ds, tcfg, shuffle=False)

    # --- model
    dim = feats["cover"].shape[1] + int(dcfg["use_alpha"])
    model = TEP(dim=dim, **mcfg)
    model.to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"],
                            eps=tcfg["eps"])
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=tcfg["lr"], total_steps=tcfg["epochs"] * len(train_loader),
        pct_start=min(tcfg["warmup_epochs"] / tcfg["epochs"], 0.5), div_factor=25, final_div_factor=2)
    scaler = torch.amp.GradScaler("cuda", enabled=device == "cuda")
    extra = {"use_alpha": dcfg["use_alpha"], "extractor_weights": ecfg["weights"]}

    # --- loop
    best, log_path = -1.0, os.path.join(tcfg["out_dir"], "log.csv")
    with open(log_path, "w", newline="") as f:
        csv.writer(f).writerow(["epoch", "train_loss", "val_wauc", "val_pe"])
    for epoch in range(tcfg["epochs"]):
        model.train()
        losses = []
        for x, mask, y, _ in train_loader:
            x, mask, y = x.to(device), mask.to(device), y.to(device)
            with autocast(device):
                loss = F.binary_cross_entropy_with_logits(model(x, mask).float(), y.float())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            losses.append(loss.item())

        s, y, _, _ = predict(model, val_loader, device)
        val_wauc, val_pe = wauc(y, s), pe(y, s)
        print(f"epoch {epoch:3d}  loss {np.mean(losses):.4f}  val wAUC {val_wauc:.4f}  PE {val_pe:.4f}")
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, np.mean(losses), val_wauc, val_pe])
        save_tep(os.path.join(tcfg["out_dir"], "last.pt"), model, extra)
        if val_wauc > best:
            best = val_wauc
            save_tep(os.path.join(tcfg["out_dir"], "best.pt"), model, {**extra, "epoch": epoch,
                                                                      "val_wauc": val_wauc})
    print(f"[tep] best val wAUC {best:.4f} -> {tcfg['out_dir']}/best.pt")


if __name__ == "__main__":
    main()
