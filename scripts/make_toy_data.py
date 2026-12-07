"""Make a tiny synthetic dataset to check the pipeline end to end (minutes on a CPU).

    python scripts/make_toy_data.py --out toy/
    python train.py --config configs/default.yaml data.bags=toy/bags.csv data.root=toy/ \
        data.features=toy/features.npz extractor.weights=toy/srnet_random.pt \
        train.epochs=3 train.batch_size=8 train.num_workers=0 extractor.num_workers=0 train.out_dir=toy/run

Covers are random-texture images; "stego" adds +-1 noise to a fraction of pixels
proportional to each image's payload. SRNet is randomly initialized, so the numbers
are meaningless: this only checks that every step runs and the files fit together.
"""
import argparse
import os
import numpy as np
import pandas as pd
import torch
from PIL import Image
from PIL import ImageFilter
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from tep.srnet import SRNet  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="toy")
    ap.add_argument("--images", type=int, default=120)
    ap.add_argument("--size", type=int, default=64)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    os.makedirs(f"{args.out}/covers", exist_ok=True)

    covers = []
    for i in range(args.images):
        x = Image.fromarray(np.clip(rng.normal(128, 40, (args.size, args.size)), 0, 255).astype(np.uint8))
        p = f"covers/{i:05d}.png"
        x.filter(ImageFilter.GaussianBlur(rng.uniform(0.5, 3))).save(f"{args.out}/{p}")
        covers.append(p)

    # disjoint image pools for train, val and test bags
    pools = {"train": covers[:60], "val": covers[60:80], "test": covers[80:]}
    plan = [("train", n, 60) for n in (2, 4)] + [("val", n, 15) for n in (2, 4)] + \
           [("test", n, 15) for n in (2, 4, 8)]
    rows, bag_id, rate = [], 0, 0.4
    for split, n, count in plan:
        for _ in range(count):
            imgs = rng.choice(pools[split], n, replace=False)
            alphas = rng.dirichlet(np.ones(n)) * rate * n          # spread payload, sum = r*n
            alphas = np.minimum(alphas, np.log2(3))
            os.makedirs(f"{args.out}/stego/bag{bag_id}", exist_ok=True)
            for c, a in zip(imgs, alphas):
                x = np.asarray(Image.open(f"{args.out}/{c}")).astype(np.int16)
                change = rng.random(x.shape) < a / 2 * 0.3
                x = np.clip(x + change * rng.choice([-1, 1], x.shape), 0, 255).astype(np.uint8)
                s = f"stego/bag{bag_id}/{os.path.basename(c)}"
                Image.fromarray(x).save(f"{args.out}/{s}")
                rows.append(dict(bag_id=bag_id, split=split, cover=c, stego=s, alpha=round(a, 4), rate=rate))
            bag_id += 1

    pd.DataFrame(rows).to_csv(f"{args.out}/bags.csv", index=False)
    torch.save(SRNet().state_dict(), f"{args.out}/srnet_random.pt")
    print(f"{bag_id} bag pairs, {len(rows)} rows -> {args.out}/bags.csv")


if __name__ == "__main__":
    main()
