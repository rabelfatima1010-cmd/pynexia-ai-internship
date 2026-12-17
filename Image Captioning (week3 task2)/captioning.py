"""
Image Captioning: pre-trained ResNet-50 encoder + LSTM decoder (PyTorch)

Architecture ("Show and Tell" style):
    Image --> ResNet-50 (pre-trained on ImageNet, frozen) --> 2048-number feature
          --> sets the LSTM's starting memory and is fed in at every step
    LSTM decoder --> writes the caption one word at a time:
        <start> -> "a" -> "dog" -> "runs" -> ... -> <end>
    Each new word is predicted from the image and the words written so far.
    Decoding uses beam search (keeps the k most likely partial sentences).

Data: Flickr8k (8,091 photos, 5 human-written captions each), standard split
of 6,000 train / 1,000 validation / 1,000 test images.

Usage:
    python captioning.py prepare            build vocabulary + ResNet-50 features (once)
    python captioning.py train              train the LSTM decoder
    python captioning.py evaluate           BLEU-1..4 on the 1,000 test images
    python captioning.py caption photo.jpg  caption any image (shows it + saves photo_captioned.jpg)
    python captioning.py demo               caption public-domain sample images -> demo.png

Flickr8k and the trained model are not included in the repository (the dataset
is for research use and can't be re-shared); `prepare` + `train` rebuild them.
"""

import argparse
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
IMAGES = DATA / "Flicker8k_Dataset"          # (sic) folder name used by the dataset
FEATURES = DATA / "features_resnet50.npz"
MODEL_DIR = HERE / "models"
CHECKPOINT = MODEL_DIR / "caption_resnet50_lstm.pt"
PAD, START, END, UNK = "<pad>", "<start>", "<end>", "<unk>"
BANNED = [0, 1, 3]                           # ids of <pad>, <start>, <unk>: never generated
MAX_LEN = 30


# --------------------------------------------------------------------------
# Captions and vocabulary
# --------------------------------------------------------------------------
def tokenize(text):
    words = re.findall(r"[a-z]+", text.lower())
    return [w for w in words if len(w) > 1 or w == "a"]


def load_captions():
    """{image file: [5 tokenised captions]} and the official split lists."""
    caps = {}
    for line in (DATA / "Flickr8k.token.txt").read_text(encoding="utf-8").splitlines():
        if "\t" not in line:
            continue
        key, text = line.split("\t", 1)
        name = key.split("#")[0]
        if (IMAGES / name).exists():
            caps.setdefault(name, []).append(tokenize(text))
    split = {}
    for part, fname in (("train", "Flickr_8k.trainImages.txt"),
                        ("val", "Flickr_8k.devImages.txt"),
                        ("test", "Flickr_8k.testImages.txt")):
        names = (DATA / fname).read_text().split()
        split[part] = [n for n in names if n in caps]
    return caps, split


class Vocab:
    def __init__(self, words):
        self.itos = [PAD, START, END, UNK] + words
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    @classmethod
    def build(cls, caps, train_names, min_count=5):
        counts = Counter(w for n in train_names for c in caps[n] for w in c)
        return cls(sorted(w for w, k in counts.items() if k >= min_count))

    def encode(self, words):
        unk = self.stoi[UNK]
        return [self.stoi[START]] + [self.stoi.get(w, unk) for w in words][:MAX_LEN - 2] + \
               [self.stoi[END]]

    def decode(self, ids):
        out = []
        for i in ids:
            w = self.itos[i]
            if w == END:
                break
            if w not in (PAD, START):
                out.append(w)
        return out

    def __len__(self):
        return len(self.itos)


# --------------------------------------------------------------------------
# Encoder: pre-trained ResNet-50 (feature extractor)
# --------------------------------------------------------------------------
def load_encoder():
    import torch
    import torchvision
    from torchvision.models import ResNet50_Weights
    weights = ResNet50_Weights.IMAGENET1K_V2
    net = torchvision.models.resnet50(weights=weights)
    net.fc = torch.nn.Identity()                     # drop the ImageNet classifier
    net.eval()
    return net, weights.transforms()


def encode_images(paths, encoder=None, batch=32, verbose=False):
    import torch
    from PIL import Image
    net, tf = encoder or load_encoder()
    feats = []
    t0 = time.perf_counter()
    with torch.inference_mode():
        for k in range(0, len(paths), batch):
            imgs = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths[k:k + batch]])
            feats.append(net(imgs).numpy().astype(np.float16))
            if verbose and (k // batch) % 20 == 0:
                done = k + len(imgs)
                rate = done / (time.perf_counter() - t0)
                print(f"  {done}/{len(paths)} images ({rate:.1f}/s, "
                      f"~{(len(paths) - done) / rate / 60:.0f} min left)", flush=True)
    return np.concatenate(feats)


def prepare():
    import torch
    torch.set_num_threads(max(1, torch.get_num_threads()))
    caps, split = load_captions()
    print(f"Captions for {len(caps)} images; split train {len(split['train'])} / "
          f"val {len(split['val'])} / test {len(split['test'])}")
    if FEATURES.exists():
        print(f"Features already computed: {FEATURES.name}")
        return
    names = sorted(caps)
    print("Extracting ResNet-50 features (runs once)...")
    feats = encode_images([IMAGES / n for n in names], verbose=True)
    np.savez_compressed(FEATURES, names=np.array(names), feats=feats)
    print(f"Saved {feats.shape} features to {FEATURES}")


def load_features():
    d = np.load(FEATURES)
    return {n: i for i, n in enumerate(d["names"])}, d["feats"].astype(np.float32)


# --------------------------------------------------------------------------
# Decoder: LSTM that writes the caption word by word
# --------------------------------------------------------------------------
def build_model(vocab_size, feat_dim=2048, embed=256, img_dim=256, hidden=512, dropout=0.5):
    import torch
    import torch.nn as nn

    class CaptionDecoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.init_h = nn.Linear(feat_dim, hidden)
            self.init_c = nn.Linear(feat_dim, hidden)
            self.img = nn.Sequential(nn.Linear(feat_dim, img_dim), nn.ReLU())
            self.embed = nn.Embedding(vocab_size, embed, padding_idx=0)
            self.lstm = nn.LSTM(embed + img_dim, hidden, batch_first=True)
            self.drop = nn.Dropout(dropout)
            self.out = nn.Linear(hidden, vocab_size)

        def start(self, feats):
            feats = self.drop(feats)
            h = torch.tanh(self.init_h(feats)).unsqueeze(0)
            c = torch.tanh(self.init_c(feats)).unsqueeze(0)
            return (h, c), self.img(feats)

        def step(self, tokens, state, img):
            """tokens: (B, T) -> logits (B, T, V)"""
            x = self.drop(self.embed(tokens))
            x = torch.cat([x, img.unsqueeze(1).expand(-1, x.size(1), -1)], dim=2)
            y, state = self.lstm(x, state)
            return self.out(self.drop(y)), state

        def forward(self, feats, tokens):
            state, img = self.start(feats)
            return self.step(tokens, state, img)[0]

    return CaptionDecoder()


def greedy(model, feats, vocab, max_len=MAX_LEN):
    """Batched greedy decoding: always take the most likely next word."""
    import torch
    with torch.inference_mode():
        state, img = model.start(feats)
        tok = torch.full((feats.size(0), 1), vocab.stoi[START], dtype=torch.long)
        out = []
        for _ in range(max_len):
            logits, state = model.step(tok, state, img)
            last = logits[:, -1]
            last[:, BANNED] = -float("inf")              # never output <pad>/<start>/<unk>
            tok = last.argmax(-1, keepdim=True)
            out.append(tok)
        ids = torch.cat(out, 1).tolist()
    return [vocab.decode(r) for r in ids]


def beam_search(model, feat, vocab, beam=3, max_len=MAX_LEN, alpha=0.7):
    """Keep the `beam` most likely partial sentences at every step.
    alpha: length normalisation so short captions aren't unfairly favoured."""
    import torch
    with torch.inference_mode():
        state, img = model.start(feat.unsqueeze(0))
        beams = [(0.0, [vocab.stoi[START]], state)]
        done = []
        for _ in range(max_len):
            cand = []
            for score, seq, st in beams:
                logits, st2 = model.step(torch.tensor([[seq[-1]]]), st, img)
                logp = torch.log_softmax(logits[0, -1], -1)
                logp[BANNED] = -float("inf")             # never output <pad>/<start>/<unk>
                if len(seq) > 1:                         # no "large large", no repeated
                    logp[seq[-1]] = -float("inf")        # word pairs like "red shirt ...
                    for a, b in zip(seq, seq[1:]):       # ... red shirt"
                        if a == seq[-1] and b != vocab.stoi[END]:
                            logp[b] = -float("inf")
                    if len(seq) > 2 and seq[-1] == vocab.stoi.get("and"):
                        logp[seq[-2]] = -float("inf")    # no "white and white"
                top = torch.topk(logp, beam)
                for lp, idx in zip(top.values.tolist(), top.indices.tolist()):
                    cand.append((score + lp, seq + [idx], st2))
            cand.sort(key=lambda t: -t[0])
            beams = []
            for c in cand[:beam * 2]:
                (done if c[1][-1] == vocab.stoi[END] else beams).append(c)
                if len(beams) == beam:
                    break
            if len(done) >= beam or not beams:
                break
        done += beams
        best = max(done, key=lambda t: t[0] / (len(t[1]) ** alpha))
    return vocab.decode(best[1])


# --------------------------------------------------------------------------
# BLEU (corpus level, Papineni et al. 2002)
# --------------------------------------------------------------------------
def bleu(hypotheses, references, max_n=4):
    """hypotheses: [[words]], references: [[[words], ...]]. Returns BLEU-1..max_n."""
    clipped = [0] * max_n
    totals = [0] * max_n
    hyp_len = ref_len = 0
    for hyp, refs in zip(hypotheses, references):
        hyp_len += len(hyp)
        ref_len += min((abs(len(r) - len(hyp)), len(r)) for r in refs)[1]
        for n in range(1, max_n + 1):
            grams = Counter(tuple(hyp[i:i + n]) for i in range(len(hyp) - n + 1))
            best = Counter()
            for r in refs:
                for g, k in Counter(tuple(r[i:i + n]) for i in range(len(r) - n + 1)).items():
                    best[g] = max(best[g], k)
            clipped[n - 1] += sum(min(k, best[g]) for g, k in grams.items())
            totals[n - 1] += max(len(hyp) - n + 1, 0)
    bp = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / max(hyp_len, 1))
    scores, logs = [], 0.0
    for n in range(max_n):
        p = clipped[n] / totals[n] if totals[n] else 0.0
        logs += math.log(p) if p > 0 else -1e9
        scores.append(bp * math.exp(logs / (n + 1)))
    return scores


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def train(epochs=20, batch=64, lr=4e-4, patience=4, seed=0):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    caps, split = load_captions()
    vocab = Vocab.build(caps, split["train"])
    index, feats = load_features()
    F = torch.from_numpy(feats)
    pairs = [(index[n], vocab.encode(c)) for n in split["train"] for c in caps[n]]
    val_names = split["val"]
    val_feats = F[[index[n] for n in val_names]]
    val_refs = [caps[n] for n in val_names]
    print(f"Vocabulary: {len(vocab)} words | training captions: {len(pairs)}")

    model = build_model(len(vocab))
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=5, gamma=0.7)
    loss_fn = nn.CrossEntropyLoss(ignore_index=0)
    MODEL_DIR.mkdir(exist_ok=True)
    best, since_best, history = -1.0, 0, []
    for epoch in range(1, epochs + 1):
        model.train()
        t0, total, count = time.perf_counter(), 0.0, 0
        order = rng.permutation(len(pairs))
        for k in range(0, len(order), batch):
            chunk = [pairs[i] for i in order[k:k + batch]]
            L = max(len(c) for _, c in chunk)
            seq = torch.zeros(len(chunk), L, dtype=torch.long)
            for r, (_, c) in enumerate(chunk):
                seq[r, :len(c)] = torch.tensor(c)
            x = F[[i for i, _ in chunk]]
            logits = model(x, seq[:, :-1])                    # predict the next word
            loss = loss_fn(logits.reshape(-1, logits.size(-1)), seq[:, 1:].reshape(-1))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            total += loss.item() * len(chunk)
            count += len(chunk)
        sched.step()
        model.eval()
        hyps = greedy(model, val_feats, vocab)
        b = bleu(hyps, val_refs)
        history.append({"epoch": epoch, "train_loss": total / count, "val_bleu4": b[3]})
        (MODEL_DIR / "history.json").write_text(json.dumps(history, indent=1))
        print(f"epoch {epoch:2d}  loss {total / count:.3f}  val BLEU-1 {b[0]:.3f}  "
              f"BLEU-4 {b[3]:.3f}  ({time.perf_counter() - t0:.0f} s)  "
              f"e.g. '{' '.join(hyps[0])}'", flush=True)
        if b[3] > best:
            best, since_best = b[3], 0
            torch.save({"state": model.state_dict(), "vocab": vocab.itos[4:],
                        "history": history}, CHECKPOINT)
        else:
            since_best += 1
            if since_best >= patience:
                print(f"No improvement for {patience} epochs - stopping early.")
                break
    print(f"Best validation BLEU-4 {best:.3f}; model saved to {CHECKPOINT}")


def load_model():
    import torch
    if not CHECKPOINT.exists():
        sys.exit("No trained model yet: run `python captioning.py prepare` then `train`.")
    ck = torch.load(CHECKPOINT, map_location="cpu")
    vocab = Vocab(ck["vocab"])
    model = build_model(len(vocab))
    model.load_state_dict(ck["state"])
    model.eval()
    return model, vocab, ck.get("history", [])


# --------------------------------------------------------------------------
# Evaluation and captioning
# --------------------------------------------------------------------------
def evaluate(beam=3, examples=5):
    import torch
    model, vocab, _ = load_model()
    caps, split = load_captions()
    index, feats = load_features()
    names = split["test"]
    F = torch.from_numpy(feats[[index[n] for n in names]])
    refs = [caps[n] for n in names]
    t0 = time.perf_counter()
    g = greedy(model, F, vocab)
    bs = [beam_search(model, f, vocab, beam) for f in F]
    rows = {"greedy": bleu(g, refs), f"beam search (k={beam})": bleu(bs, refs)}
    print(f"\nBLEU on {len(names)} test images ({time.perf_counter() - t0:.0f} s):")
    print(f"{'decoding':<22}" + "".join(f"BLEU-{n:<6}" for n in range(1, 5)))
    for k, v in rows.items():
        print(f"{k:<22}" + "".join(f"{x:<11.3f}" for x in v))
    vocab_used = len({w for c in bs for w in c})
    print(f"Distinct words used in test captions: {vocab_used} of {len(vocab) - 4}")
    print("\nExamples (generated vs. one human caption):")
    for n, cap, ref in list(zip(names, bs, refs))[:examples]:
        print(f"  {n}\n    model: {' '.join(cap)}\n    human: {' '.join(ref[0])}")
    return rows


def caption_images(paths, beam=3):
    import torch
    model, vocab, _ = load_model()
    feats = torch.from_numpy(encode_images(paths).astype(np.float32))
    return [" ".join(beam_search(model, f, vocab, beam)).capitalize() + "." for f in feats]


def show_captioned(path, caption, save_to=None, show=True):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    img = Image.open(path).convert("RGB")
    fig, ax = plt.subplots(figsize=(7, 7 * img.height / img.width + 0.8))
    ax.imshow(img)
    ax.axis("off")
    ax.set_title(caption, fontsize=13, wrap=True)
    fig.tight_layout()
    if save_to:
        fig.savefig(save_to, dpi=110)
    if show:
        plt.show()
    plt.close(fig)


def demo_gallery(save_to=HERE / "demo.png"):
    """Caption public-domain images that ship with scikit-image / matplotlib
    (not from Flickr8k), so the result can be shared."""
    import matplotlib
    if "ipykernel" not in sys.modules:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image
    candidates = []
    try:
        import skimage
        d = Path(skimage.__file__).parent / "data"
        candidates += [d / f for f in ("astronaut.png", "chelsea.png", "coffee.png",
                                       "rocket.jpg", "motorcycle_left.png")]
    except ImportError:
        pass
    try:
        from matplotlib import cbook
        candidates.append(Path(cbook.get_sample_data("grace_hopper.jpg", asfileobj=False)))
    except Exception:
        pass
    paths = [p for p in candidates if p.exists()]
    if not paths:
        sys.exit("No sample images found (needs scikit-image or matplotlib).")
    caps = caption_images(paths)
    cols = 3
    rows = math.ceil(len(paths) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.6 * rows))
    for ax in np.ravel(axes):
        ax.axis("off")
    for ax, p, c in zip(np.ravel(axes), paths, caps):
        ax.imshow(Image.open(p).convert("RGB"))
        ax.set_title(c, fontsize=11, wrap=True)
    fig.suptitle("Generated captions (ResNet-50 + LSTM, beam search)", fontsize=14, weight="bold")
    fig.tight_layout()
    fig.savefig(save_to, dpi=100)
    plt.close(fig)
    for p, c in zip(paths, caps):
        print(f"  {p.name:<22}{c}")
    print(f"Saved {save_to}")


def training_curve(save_to=HERE / "training_curve.png"):
    """Training loss and validation BLEU-4 per epoch (from the saved model)."""
    import matplotlib
    if "ipykernel" not in sys.modules:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    path = MODEL_DIR / "history.json"                 # every epoch (the checkpoint only
    hist = json.loads(path.read_text()) if path.exists() else load_model()[2]  # has up to the best)
    ep = [h["epoch"] for h in hist]
    best = max(hist, key=lambda h: h["val_bleu4"])
    fig, ax1 = plt.subplots(figsize=(8, 4.4))
    l1 = ax1.plot(ep, [h["train_loss"] for h in hist], "o-", color="#C44E52", label="training loss")
    ax1.set(xlabel="epoch", ylabel="cross-entropy loss", xticks=ep)
    ax2 = ax1.twinx()
    l2 = ax2.plot(ep, [h["val_bleu4"] for h in hist], "s-", color="#4C72B0",
                  label="validation BLEU-4")
    ax2.axvline(best["epoch"], color="grey", ls=":")
    ax2.annotate(f"best model (epoch {best['epoch']})", (best["epoch"], best["val_bleu4"]),
                 xytext=(8, -18), textcoords="offset points", fontsize=9, color="grey")
    ax2.set_ylabel("BLEU-4 (greedy)")
    ax1.legend(l1 + l2, [l.get_label() for l in l1 + l2], loc="center right")
    ax1.set_title("Training the LSTM decoder (ResNet-50 features, Flickr8k)")
    fig.tight_layout()
    fig.savefig(save_to, dpi=110)
    plt.close(fig)
    print(f"Saved {save_to}")


def test_examples(n=6, seed=3, save_to=HERE / "test_examples.png"):
    """Random test-set photos with the model's caption and a human caption.
    (Flickr8k photos belong to their Flickr owners: keep this image private.)"""
    import matplotlib
    if "ipykernel" not in sys.modules:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch
    from PIL import Image
    model, vocab, _ = load_model()
    caps, split = load_captions()
    index, feats = load_features()
    names = list(np.random.default_rng(seed).choice(split["test"], n, replace=False))
    cols = 3
    fig, axes = plt.subplots(math.ceil(n / cols), cols, figsize=(5.2 * cols, 4.8 * math.ceil(n / cols)))
    for ax, name in zip(np.ravel(axes), names):
        cap = " ".join(beam_search(model, torch.from_numpy(feats[index[name]]), vocab))
        ax.imshow(Image.open(IMAGES / name).convert("RGB"))
        ax.set_title(f"Model: {cap}\nHuman: {' '.join(caps[name][0])}", fontsize=10, wrap=True)
        ax.axis("off")
        print(f"  model: {cap}\n  human: {' '.join(caps[name][0])}\n")
    fig.suptitle("Flickr8k test images (never seen in training)", fontsize=14, weight="bold")
    fig.tight_layout()
    fig.savefig(save_to, dpi=100)
    plt.close(fig)
    print(f"Saved {save_to}")


def main():
    parser = argparse.ArgumentParser(description="Image captioning: ResNet-50 + LSTM")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare", help="vocabulary + ResNet-50 features (run once)")
    t = sub.add_parser("train", help="train the LSTM decoder")
    t.add_argument("--epochs", type=int, default=20)
    e = sub.add_parser("evaluate", help="BLEU scores on the test images")
    e.add_argument("--beam", type=int, default=3)
    c = sub.add_parser("caption", help="caption your own images")
    c.add_argument("images", nargs="+")
    c.add_argument("--beam", type=int, default=3)
    c.add_argument("--no-show", action="store_true")
    sub.add_parser("demo", help="caption public-domain sample images -> demo.png")
    sub.add_parser("examples", help="test-set photos with model vs human captions")
    args = parser.parse_args()

    if args.cmd == "prepare":
        prepare()
    elif args.cmd == "train":
        train(args.epochs)
    elif args.cmd == "evaluate":
        evaluate(args.beam)
        training_curve()
    elif args.cmd == "caption":
        caps = caption_images([Path(p) for p in args.images], args.beam)
        for p, cap in zip(args.images, caps):
            print(f"{p}: {cap}")
            out = Path(p).with_name(Path(p).stem + "_captioned.jpg")
            show_captioned(p, cap, save_to=out, show=not args.no_show)
            print(f"  saved {out}")
    elif args.cmd == "demo":
        demo_gallery()
    elif args.cmd == "examples":
        test_examples()


if __name__ == "__main__":
    main()
