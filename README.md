# TEP: Transformer Encoder Pooler for pooled steganalysis

Code for [*Transformers for Pooled Steganalysis*](https://doi.org/10.2352/EI.2025.37.4.MWSF-299)
(E. Kaziakhmedov, J. Fridrich, Electronic Imaging 2025).

> **This is a ready-to-use version of TEP, not the research code used for the paper.**
> It was rewritten so you can train and run the pooler on your own data: a plain bag table
> instead of experiment-specific pickles, automatic feature extraction, and one command to
> score a bag. Bring your own
> trained SRNet (or any detector with a feature output) and train TEP on your bags.

A Warden intercepts a **bag** of images and has to decide whether any of them carry a secret.
TEP takes one feature vector per image (from a trained single-image detector, SRNet here),
lets the images attend to each other, averages, and outputs one score for the whole bag.
One trained model handles any bag size, including sizes never seen during training.

```
pip install -r requirements.txt
```

Run all commands from the repository root.

Pipeline:

1. [Organize your data](#1-organize-your-data)
2. [Train the single-image detector (SRNet)](#2-train-the-single-image-detector-srnet)
3. [Extract features](#3-extract-features) (automatic)
4. [Train TEP](#4-train-tep)
5. [Evaluate / run on new bags](#5-evaluate--run-on-new-bags)

```mermaid
flowchart LR
    subgraph P1["1 · Data preparation"]
        direction TB
        POOL[("Images")] --> SRNET["Train SRNet<br/>on cover/stego images"]
        POOL --> BAGS["Build cover/stego bag pairs<br/>→ bags.csv"]
    end

    subgraph P2["2 · Feature extraction"]
        direction TB
        FEAT["Frozen SRNet<br/>→ one feature per image"]
    end

    subgraph P3["3 · TEP training"]
        direction TB
        TRAIN["Train TEP on<br/>cover/stego bags"]
    end

    subgraph P4["4 · Evaluation"]
        direction TB
        EVAL["New bag → TEP<br/>→ stego score"]
    end

    SRNET --> FEAT
    BAGS --> FEAT
    FEAT --> TRAIN
    TRAIN --> EVAL
```

To check that everything runs before using real data:
`python scripts/make_toy_data.py --out toy/` builds a tiny synthetic dataset
(the command to train on it is at the top of that script).

---

## 1. Organize your data

### The idea

A training example is a **pair of bags made from the same images**:

- the **cover bag**: n cover images
- the **stego bag**: the same n images after embedding, with the total payload spread over
  the bag by your batch sender (we use the Image Merging Sender, IMS)

The model learns from the difference between the two, so both bags must use the same images.

**How the images are split.** Each image is used in exactly one place:

```mermaid
flowchart TB
    ALL[("All images")] --> A["Pool A"]
    ALL --> B["Pool B"]
    ALL --> C["Pool C"]

    A --> SR["Train SRNet<br/>(section 2)"]
    B --> TR["Training bags"]
    B --> VA["Validation bags"]
    C --> TE["Test bags"]

    TR --> TEP["Train TEP<br/>(section 4)"]
    VA -->|pick best checkpoint| TEP
    TE --> EV["Evaluate TEP<br/>(section 5)"]
```

SRNet never sees an image that later appears in a bag, and TEP is never tested on images
it was trained on.

**How one bag pair is built** (repeated for every bag in a pool):

```mermaid
flowchart LR
    PICK["Pick n images<br/>from the pool"] --> COVER["Cover bag<br/>the n images as they are"]
    PICK --> SEND["Batch sender splits<br/>the total payload<br/>into αᵢ per image"]
    SEND --> EMB["Embed αᵢ into<br/>each image"]
    EMB --> STEGO["Stego bag"]
    COVER --> ROW[/"rows in bags.csv<br/>with the same bag_id"/]
    STEGO --> ROW
```

### Rules

1. **Three disjoint image pools** (diagram above). Images used to train SRNet must never
   appear in any bag, and train/val bags and test bags come from different images.
2. **Stego images belong to a bag, not to an image.** With a content-adaptive sender the
   payload an image receives depends on the other images in its bag. So every bag gets its
   own stego files, even if an image appears in many bags. Cover files can be shared.
3. **Payloads (optional but recommended).** Column `alpha` is the payload of each image,
   estimated from the **cover**. The cover bag and the stego bag get the **same** value.
   Never set α = 0 for cover bags: that gives the answer away.
4. **Bag sizes.** Train on small bags, e.g. n = 2, 4, 8. TEP generalizes to larger bags
   (we test up to 64), and small bags are much cheaper to train on.
5. **Rates.** Train on the communication rates (or the rate schedule) you expect at test
   time. If the rate is unknown, draw it at random per bag from a range.
6. **How many.** Paper: 8,000 training pairs and 2,000 validation pairs per bag size, and
   5,000 test pairs per (size, rate) condition.

### File layout

```
data/
  covers/00017.png  covers/00433.png ...            # cover images (grayscale or RGB)
  stego/bag0/00017.png  stego/bag0/00433.png ...     # one folder of stego images per bag
  bags.csv
```

Images are 8-bit grayscale or RGB, in any format PIL reads (png, pgm, ...), or `.npy` arrays
with 0–255 values of shape (H, W) or (H, W, 3) (handy when embedding is simulated). All images
must be the same kind (grayscale or RGB) as the images SRNet was trained on; see
[section 2](#2-train-the-single-image-detector-srnet).

`bags.csv` has **one row per image**. Rows with the same `bag_id` form one cover/stego pair:

```csv
bag_id,split,cover,stego,alpha,rate
0,train,covers/00017.png,stego/bag0/00017.png,0.31,0.4
0,train,covers/00433.png,stego/bag0/00433.png,0.49,0.4
1,train,covers/00912.png,stego/bag1/00912.png,0.55,0.4
1,train,covers/00014.png,stego/bag1/00014.png,0.12,0.4
1,train,covers/03307.png,stego/bag1/03307.png,0.71,0.4
1,train,covers/19820.png,stego/bag1/19820.png,0.22,0.4
...
```

| column | meaning |
|---|---|
| `bag_id` | bag identifier; the number of rows with this id is the bag size |
| `split` | `train`, `val` or `test` |
| `cover`, `stego` | image paths relative to `data.root` |
| `alpha` | payload of this image in bpp, estimated from the cover (needed if `use_alpha: true`) |
| `rate` | communication rate of the bag (optional; used to group evaluation results) |

To score bags you don't have labels for, use one column `image` instead of `cover`/`stego`.

---

## 2. Train the single-image detector (SRNet)

```mermaid
flowchart LR
    A["Pool A<br/>cover images"] --> PAIRS["Cover/stego pairs<br/>random payload per image"]
    PAIRS --> TRAIN["Train SRNet as a<br/>cover/stego classifier"]
    TRAIN --> W[/"srnet.pt"/]
```

TEP doesn't look at pixels. It works on the 512-d feature SRNet computes for each image:
the global-average-pooled output of the last convolutional block, just before SRNet's
final FC layer.

**Why multiple payloads.** Inside a bag, the sender gives each image a different payload,
from almost nothing to a lot. The detector must respond across that whole range, so it is
trained on cover/stego pairs whose payload is drawn at random per image instead of one
fixed rate.

**How to train it.** Train SRNet on your own cover/stego images with
[DDELab/deepsteganalysis](https://github.com/DDELab/deepsteganalysis) (or your own training
code), using images from pool A only. For reference, the paper used:

- Data: ALASKA II grayscale (no final JPEG compression), pool A = 25,000 images
  (22,000 train / 1,000 val / 2,000 test)
- Embedding: HILL, payload per image drawn uniformly from
  {0.05, 0.1, 0.2, …, 1.4, 1.5} bpp
- Initialization: JIN-SRNet weights (Butora et al., 2021), then trained as a binary
  cover/stego classifier

**Plug it in.** Point `extractor.weights` in the config at your trained checkpoint. Images
are read as 8-bit and divided by 255 before SRNet, as in DDELab's training code.

`tep/srnet.py` is the SRNet class from
[DDELab/deepsteganalysis](https://github.com/DDELab/deepsteganalysis/blob/master/models/srnet.py)
with the same parameter names, so checkpoints trained with that repository load directly
(plain state dicts or Lightning checkpoints with a `net.` prefix). It doesn't depend on `timm`.

**Grayscale or RGB: SRNet must match your images.** The SRNet you supply has to be trained on
the same kind of images as your bags: grayscale images need an SRNet trained on grayscale
(1 input channel), RGB images need an SRNet trained on RGB (3 input channels). No conversion
is done. The channel count is read from the checkpoint, and if an image doesn't match,
feature extraction stops with an error naming the image. To work with RGB bags, train SRNet
on RGB first.

**Use your own detector:** any PyTorch model works if it has a method
`features(x) -> (batch, d)`. Replace `load_srnet` in `tep/srnet.py`, or pass `key_map` to
`load_srnet` if your weights use different parameter names.

---

## 3. Extract features

```mermaid
flowchart LR
    CSV[/"bags.csv"/] --> SR["Frozen SRNet"]
    W[/"srnet.pt"/] --> SR
    SR --> F["512-d feature per image<br/>(last layer before the classifier)"]
    F --> CACHE[/"features.npz"/]
```

SRNet stays **frozen**. Its features never change during training, so they are computed
once and cached in `data.features` (an `.npz` file). `train.py` and `evaluate.py` do this
automatically when the cache is missing, so you can skip this step.

To extract ahead of time (e.g. on another machine):

```bash
python extract_features.py --bags data/bags.csv --root data/ \
    --weights weights/srnet.pt --out data/features.npz
```

The cache records which `bags.csv` and SRNet weights it was built from. If either changes,
features are re-extracted instead of silently reused. When extracting ahead of time, use the
same `--weights` as `extractor.weights` in the training config so `train.py` picks up the cache.

---

## 4. Train TEP

```mermaid
flowchart LR
    CACHE[/"features.npz"/] --> BAG["Bag = features of its images<br/>+ payload αᵢ per image"]
    BAG --> TEP["TEP<br/>images attend to each other,<br/>then averaged"]
    TEP --> OUT["One logit per bag"]
    OUT --> LOSS["Compare with target<br/>0 = cover, 1 = stego"]
    LOSS -->|update TEP| TEP
    OUT -.->|validation bags| BEST[/"best.pt"/]
```

Edit paths in `configs/default.yaml` (or override them on the command line), then:

```bash
python train.py --config configs/default.yaml
python train.py --config configs/default.yaml train.epochs=30 data.use_alpha=false
```

- The model has **one output** per bag: an unbounded logit, trained with binary
  cross-entropy against targets **1 = stego bag, 0 = cover bag**. sigmoid(logit) is the
  probability that the bag is stego, so higher logits mean more likely stego.
- Bags with `split = train` are used for training. Bags with `split = val` choose the
  checkpoint with the best validation wAUC.
- Each batch holds cover/stego twins together. Bags of different sizes are padded to the
  same length, and a mask hides the padding (set `train.same_size_batches: true` to put
  one bag size per batch instead, as in the paper).
- Outputs go to `runs/tep/`: `best.pt`, `last.pt`, `log.csv`.

Default settings (paper): 6 encoder blocks, 8 heads × 64 dims, FC hidden size 2048,
dropout 0.1, AdamW (weight decay 1e-2), one-cycle LR with peak 1e-3, 60 epochs,
64 bag pairs per batch.

---

## 5. Evaluate / run on new bags

```mermaid
flowchart LR
    BAG["Bag of any size n"] --> SR["Frozen SRNet"]
    SR --> TEP["Trained TEP<br/>(best.pt)"]
    TEP --> S["Logit and P(stego)"]
    S --> M["With labels: wAUC, P_E, MD5<br/>per bag size and rate"]
```

**One bag** (images straight from disk; no padding, no mask):

```bash
python evaluate.py --ckpt runs/tep/best.pt --extractor weights/srnet.pt \
    --images a.png b.png c.png --alphas 0.31 0.12 0.47
# bag of 3 images: logit 1.8231, P(stego) 0.8609
```

`--alphas` is required only if the model was trained with `use_alpha: true`.

**Many bags** (a `bags.csv` table; batched with padding + mask):

```bash
python evaluate.py --ckpt runs/tep/best.pt --bags data/bags.csv --split test \
    --root data/ --extractor weights/srnet.pt --features data/features.npz --out scores.csv
```

`--features` can point to the cache made during training, so test features are not
extracted again. This writes one score per bag to `scores.csv` and prints wAUC, P_E and MD5 for each
(bag size, rate):

```
 n  rate  bags   wAUC     PE    MD5
 2   0.4  5000 ...
16   0.4  5000 ...
```

**From Python:**

```python
from tep import load_tep
model, info = load_tep("runs/tep/best.pt")
score = model.score(feats)   # feats: (n, d) tensor for one bag; d = 512 (+1 if info["use_alpha"])
```

The score is an unbounded logit (higher = more likely stego). sigmoid(score) gives the
probability that the bag is stego, in [0, 1].

---

## Tests

```bash
python -m pytest tests/
```

They check permutation invariance, that any bag size works, and that a padded, masked batch
gives the same scores as scoring each bag on its own.

## License

Copyright (c) 2026 DDE Lab, Binghamton University. Free to use, copy, modify and distribute
for educational, research and non-profit purposes; see [LICENSE](LICENSE).
`tep/srnet.py` is adapted from
[DDELab/deepsteganalysis](https://github.com/DDELab/deepsteganalysis) under the same license.

## Citation

Edgar Kaziakhmedov, Jessica Fridrich, "Transformers for Pooled Steganalysis," in *Electronic
Imaging*, 2025, pp. 299-1 – 299-10, https://doi.org/10.2352/EI.2025.37.4.MWSF-299

```bibtex
@inproceedings{kaziakhmedov2025tep,
  author    = {Kaziakhmedov, Edgar and Fridrich, Jessica},
  title     = {Transformers for Pooled Steganalysis},
  booktitle = {Electronic Imaging},
  year      = {2025},
  pages     = {299-1--299-10},
  doi       = {10.2352/EI.2025.37.4.MWSF-299}
}
```
