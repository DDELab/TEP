"""Step 3 (optional): extract per-image SRNet features for every image in a bag table.

train.py and evaluate.py call this automatically when the cache is missing, so you
only need to run it yourself to extract ahead of time or on a different machine.

    python extract_features.py --bags data/bags.csv --root data/ \
        --weights weights/srnet.pt --out data/features.npz
"""
import argparse
import torch
from tep.data import read_bags, build_feature_cache, extractor_id
from tep.srnet import load_srnet


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bags", required=True)
    ap.add_argument("--root", default="")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=4)
    # use the same --weights as extractor.weights in the training config, so train.py reuses this cache
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    df, labeled = read_bags(args.bags)
    net = load_srnet(args.weights, device=device)
    arrays = build_feature_cache(df, labeled, net, args.out, root=args.root,
                                 ext_id=extractor_id(args.weights), batch_size=args.batch_size,
                                 num_workers=args.num_workers, device=device)
    print(f"saved {args.out}: " + ", ".join(f"{k} {v.shape}" for k, v in arrays.items()))


if __name__ == "__main__":
    main()
