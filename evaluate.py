"""Step 5: run a trained pooler on new bags.

Single bag (no padding, no mask):
    python evaluate.py --ckpt runs/tep/best.pt --extractor weights/srnet.pt \
        --images img1.png img2.png img3.png --alphas 0.31 0.12 0.47

Many bags from a table (batched, padded + masked):
    python evaluate.py --ckpt runs/tep/best.pt --bags data/bags.csv --split test \
        --root data/ --extractor weights/srnet.pt --features data/features.npz --out scores.csv

With cover/stego columns the script reports wAUC / P_E / MD5 per (bag size, rate).
With an `image` column it only writes one score per bag.
"""
import argparse
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from tep.data import (read_bags, load_or_build_features, extractor_id, load_image, BagPairs, Bags,
                      collate_pairs, collate_bags)
from tep.engine import predict
from tep.metrics import wauc, pe, md5
from tep.pooler import load_tep
from tep.srnet import load_srnet


def score_single_bag(model, extra, args, device):
    if not args.extractor:
        raise SystemExit("single-bag mode needs --extractor (the SRNet weights used for training)")
    net = load_srnet(args.extractor, device=device)
    with torch.no_grad():                                    # per image: sizes may differ
        f = torch.cat([net.features(load_image(p)[None].to(device)) for p in args.images]).float()
    if extra.get("use_alpha"):
        if args.alphas is None or len(args.alphas) != len(args.images):
            raise SystemExit("this pooler was trained with payloads: pass one --alphas value per image")
        f = torch.cat([f, torch.tensor(args.alphas, dtype=f.dtype, device=device)[:, None]], dim=1)
    elif args.alphas:
        print("[tep] note: this pooler was trained without payloads; --alphas is ignored")
    s = model.to(device).score(f).item()                    # single bag: no mask
    print(f"bag of {len(args.images)} images: logit {s:.4f}, P(stego) {1 / (1 + np.exp(-s)):.4f}")


def score_table(model, extra, args, device):
    use_alpha = extra.get("use_alpha", False)
    df, labeled = read_bags(args.bags, need_split=bool(args.split), need_alpha=use_alpha)
    # features are cached for the whole table (train.py's cache can be reused), then a split is selected
    feats = load_or_build_features(
        df, labeled, args.features,
        extractor_fn=(lambda: load_srnet(args.extractor, device=device)) if args.extractor else None,
        ext_id=extractor_id(args.extractor) if args.extractor else None,
        root=args.root, device=device)
    if args.split:
        df = df[df.split == args.split]
        if len(df) == 0:
            raise SystemExit(f"no rows with split == '{args.split}'")
    if labeled:
        ds, collate = BagPairs(df, feats, use_alpha), collate_pairs
    else:
        ds, collate = Bags(df, feats, use_alpha), collate_bags
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    scores, labels, sizes, idx = predict(model.to(device), loader, device)

    bag_ids = np.asarray(ds.bag_ids, dtype=object)[idx]
    out = pd.DataFrame({"bag_id": bag_ids, "n": sizes, "score": scores})
    if labeled:
        out["label"] = labels                               # 0 = cover bag, 1 = stego bag
    if "rate" in df.columns:
        out["rate"] = df.groupby("bag_id", sort=False)["rate"].first().loc[bag_ids].to_numpy()
    out.to_csv(args.out, index=False)
    print(f"wrote {len(out)} bag scores to {args.out}")

    if labeled:
        keys = ["n", "rate"] if "rate" in out.columns else ["n"]
        rows = []
        for k, g in out.groupby(keys):
            k = k if isinstance(k, tuple) else (k,)
            rows.append({**dict(zip(keys, k)), "bags": len(g), "wAUC": wauc(g.label, g.score),
                         "PE": pe(g.label, g.score), "MD5": md5(g.label, g.score)})
        print(pd.DataFrame(rows).round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--extractor", help="SRNet weights (needed unless --features already exists)")
    ap.add_argument("--images", nargs="+", help="single-bag mode: image paths")
    ap.add_argument("--alphas", nargs="+", type=float, help="single-bag mode: per-image payloads")
    ap.add_argument("--bags", help="table mode: bag table csv")
    ap.add_argument("--split", default=None, help="only score bags with this split value")
    ap.add_argument("--root", default="")
    ap.add_argument("--features", default="eval_features.npz", help="feature cache for --bags")
    ap.add_argument("--out", default="scores.csv")
    ap.add_argument("--batch-size", type=int, default=128)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, extra = load_tep(args.ckpt)
    if args.images:
        score_single_bag(model, extra, args, device)
    elif args.bags:
        score_table(model, extra, args, device)
    else:
        ap.error("give --images (one bag) or --bags (a table of bags)")


if __name__ == "__main__":
    main()
