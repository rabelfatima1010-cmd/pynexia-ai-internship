"""
Train, evaluate and save the Big-5 personality model.

    python train_model.py            # train on 4,000 synthetic resumes, test on 1,000 more

Evaluation
  1. Held-out synthetic resumes (a different random seed, so new people and new
     phrase combinations): Pearson r, mean absolute error and high/low accuracy
     per trait, compared with a no-skill baseline and with the text-only and
     features-only versions of the model (ablation).
  2. Five hand-written resumes (sample_resumes.py) in a different style,
     read from real PDF / DOCX / TXT files: does each trait the resume was
     written to show come out on the right side of average?

Writes models/personality_model.joblib and examples/evaluation.md + .png.
"""
import sys
import time
from pathlib import Path

import numpy as np

from personality_engine import MODEL_PATH, PersonalityModel, read_resume
from sample_resumes import EXPECTED, write_samples
from synthetic_resumes import TRAITS, make_corpus

HERE = Path(__file__).resolve().parent
EXAMPLES = HERE / "examples"


def metrics(y, p):
    out = {}
    for i, t in enumerate(TRAITS):
        r = np.corrcoef(y[:, i], p[:, i])[0, 1]
        mae = np.abs(y[:, i] - p[:, i]).mean()
        acc = ((y[:, i] >= 50) == (p[:, i] >= 50)).mean()
        out[t] = (r, mae, acc)
    return out


def check_samples(model, folder):
    rows, passed, total = [], 0, 0
    for name, expect in EXPECTED.items():
        path = folder / name
        text = read_resume(path.name, path.read_bytes())
        scores = dict(zip(TRAITS, model.predict([text])[0]))
        for trait, want in expect.items():
            ok = scores[trait] > 50 if want == "H" else scores[trait] < 50
            passed += ok; total += 1
            rows.append((name, trait, "high" if want == "H" else "low", scores[trait], ok))
    return rows, passed, total


def plot(results, y, p, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 6, figsize=(19, 3.6), gridspec_kw={"width_ratios": [1.5, 1, 1, 1, 1, 1]})
    names = list(results)
    x = np.arange(len(TRAITS))
    w = 0.8 / len(names)
    colors = ["#c9ccd4", "#8fb3e8", "#f2b179", "#2f6fdb"]
    for k, n in enumerate(names):
        axes[0].bar(x + k * w - 0.4 + w / 2, [results[n][t][0] for t in TRAITS], w, label=n, color=colors[k])
    axes[0].set_xticks(x, [t.replace(" ", "\n") for t in TRAITS], fontsize=8)
    axes[0].set_ylim(0, 1); axes[0].set_title("Pearson r on held-out resumes", fontsize=10)
    axes[0].legend(fontsize=7, loc="lower right"); axes[0].grid(axis="y", alpha=.3)
    for i, t in enumerate(TRAITS):
        ax = axes[i + 1]
        ax.scatter(y[:, i], p[:, i], s=4, alpha=.25, color="#2f6fdb")
        ax.plot([0, 100], [0, 100], color="#888", lw=1, ls="--")
        ax.set_xlim(0, 100); ax.set_ylim(0, 100)
        ax.set_title(f"{t}\nr = {results[names[-1]][t][0]:.2f}", fontsize=9)
        ax.set_xlabel("true percentile", fontsize=8)
        if i == 0:
            ax.set_ylabel("predicted", fontsize=8)
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(n_train=4000, n_test=1000):
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    print(f"Generating {n_train} training and {n_test} test resumes ...")
    X_tr, y_tr = make_corpus(n_train, seed=7)
    X_te, y_te = make_corpus(n_test, seed=2024)

    variants = {
        "Text only (TF-IDF)": PersonalityModel(use_features=False),
        "Features only": PersonalityModel(use_text=False),
        "Full model": PersonalityModel(),
    }
    results = {"No-skill baseline": {t: (0.0, np.abs(y_te[:, i] - y_tr[:, i].mean()).mean(),
                                         ((y_te[:, i] >= 50) == (y_tr[:, i].mean() >= 50)).mean())
                                     for i, t in enumerate(TRAITS)}}
    for name, m in variants.items():
        m.fit(X_tr, y_tr)
        pred = m.predict(X_te)
        results[name] = metrics(y_te, pred)
        avg = np.mean([v[0] for v in results[name].values()])
        print(f"  {name:<20} mean r = {avg:.3f}")
    model = variants["Full model"]
    pred = model.predict(X_te)
    model.save(MODEL_PATH)
    print(f"Saved {MODEL_PATH.relative_to(HERE)}  ({time.time() - t0:.0f}s)")

    folder = write_samples()
    rows, passed, total = check_samples(model, folder)
    print(f"Hand-written resumes: {passed}/{total} expected traits on the right side of average")
    for name, trait, want, score, ok in rows:
        print(f"  {'OK ' if ok else 'MISS'} {name:<36} {trait:<20} expected {want:<4} got {score:5.1f}")

    EXAMPLES.mkdir(exist_ok=True)
    plot(results, y_te, pred, EXAMPLES / "evaluation.png")
    L = ["# Model evaluation", "",
         f"Trained on {n_train} synthetic resumes, tested on {n_test} new ones (different seed). "
         "Pearson r / mean absolute error (percentile points) / high-vs-low accuracy.", "",
         "| Model | " + " | ".join(TRAITS) + " | Mean r |", "|---" * (len(TRAITS) + 2) + "|"]
    for name, res in results.items():
        cells = [f"{res[t][0]:.2f} / {res[t][1]:.1f} / {res[t][2]:.0%}" for t in TRAITS]
        L.append(f"| {name} | " + " | ".join(cells) + f" | {np.mean([res[t][0] for t in TRAITS]):.2f} |")
    alphas = getattr(model.ridge, "alpha_", None)
    if alphas is not None:
        L += ["", "Ridge alpha chosen per trait (RidgeCV): " +
              ", ".join(f"{t} {a:g}" for t, a in zip(TRAITS, np.atleast_1d(alphas)))]
    L += ["", f"## Hand-written resumes ({passed}/{total} expected traits correct)", "",
          "| Resume | Trait | Written to be | Predicted |", "|---|---|---|---|"]
    L += [f"| {n} | {t} | {w} | {s:.0f} {'✓' if ok else '✗'} |" for n, t, w, s, ok in rows]
    L += ["", "![evaluation](evaluation.png)", "",
          "*Limits: the labels come from the generator, so held-out scores show how well the model "
          "recovers personality cues from resume language, not agreement with a validated "
          "psychometric test. The hand-written resumes check that it generalises beyond the templates.*"]
    (EXAMPLES / "evaluation.md").write_text("\n".join(L), encoding="utf-8")
    print("Wrote examples/evaluation.md and examples/evaluation.png")
    return results, rows


if __name__ == "__main__":
    main()
