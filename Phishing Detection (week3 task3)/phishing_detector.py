"""
AI-Based Phishing URL Detection

Pipeline:
    1. Data       PhiUSIIL Phishing URL Dataset (UCI, CC BY 4.0): 235,795 URLs,
                  134,850 legitimate and 100,945 verified phishing.
    2. Clean-up   duplicates removed; each URL reduced to its hostname for
                  training (see "dataset shortcut" below); train/test split by
                  hostname so no website appears in both.
    3. Features   lexical    length, digits, hyphens, entropy, vowels, ...
                  structural subdomain depth, IP host, port, punycode,
                             path / query / '@' / '//' redirect (reported only)
                  domain     top-level domain risk, free-hosting platforms,
                             brand names outside the real domain, phishing words
    4. Models     logistic regression, random forest, gradient boosting and a
                  character n-gram text model, compared with accuracy,
                  precision, recall, F1 and ROC-AUC.
    5. Predict    check any URL: SAFE / PHISHING, probability and the reasons.

Dataset shortcut: in PhiUSIIL every legitimate URL is a bare homepage starting
with "https://www." and none has a path, while most phishing URLs differ there.
A model given the whole URL learns that shortcut (~99% "accuracy") and fails on
real links such as https://github.com/user/repo. So the models here learn from
the hostname, and path features are only used to explain warnings.

Usage:
    python phishing_detector.py train                  train + evaluate (charts saved)
    python phishing_detector.py check URL [URL ...]    classify URLs
    python phishing_detector.py check                  interactive: type URLs
"""

import argparse
import io
import math
import re
import sys
import time
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
CSV = DATA_DIR / "PhiUSIIL_Phishing_URL_Dataset.csv"
DATA_URL = "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
MODEL_FILE = HERE / "models" / "phishing_model.joblib"


def import_sklearn():
    """Some setups have a newer SciPy in the user's personal site-packages that
    doesn't match the main environment's NumPy, which breaks scikit-learn.
    If that happens, retry without the personal folder."""
    import warnings
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            import sklearn.ensemble  # noqa: F401
    except Exception:
        import site
        user = site.getusersitepackages()
        sys.path[:] = [p for p in sys.path if not str(p).startswith(user)]
        for name in [m for m in sys.modules if m.split(".")[0] in ("scipy", "sklearn")]:
            del sys.modules[name]
        import sklearn.ensemble  # noqa: F401


import_sklearn()
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.feature_extraction.text import TfidfVectorizer                          # noqa: E402
from sklearn.linear_model import LogisticRegression                                  # noqa: E402
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,             # noqa: E402
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split                                 # noqa: E402
from sklearn.pipeline import make_pipeline                                           # noqa: E402
from sklearn.preprocessing import StandardScaler                                     # noqa: E402

# --------------------------------------------------------------------------
# Domain knowledge lists
# --------------------------------------------------------------------------
SECOND_LEVEL = {"co", "com", "org", "net", "gov", "ac", "edu", "or", "ne", "go", "gob",
                "nic", "mil", "ltd", "plc", "sch", "nom", "info", "biz"}
FREE_HOSTING = ("firebaseapp.com", "web.app", "webflow.io", "weebly.com", "wixsite.com",
                "000webhostapp.com", "github.io", "netlify.app", "vercel.app", "glitch.me",
                "blogspot.com", "herokuapp.com", "pages.dev", "workers.dev", "r2.dev",
                "square.site", "godaddysites.com", "arweave.net", "ipfs.io", "repl.co",
                "replit.app", "framer.app", "framer.website", "wcomhost.com", "mybluehost.me",
                "sharepoint.com", "translate.goog", "appspot.com", "azurewebsites.net",
                "cloudfront.net", "amazonaws.com", "duckdns.org", "ngrok.io", "ngrok-free.app",
                "surge.sh", "on.fleek.co", "dweb.link", "gitbook.io", "typedream.app",
                "weeblysite.com", "webnode.page", "jimdosite.com", "site123.me", "carrd.co",
                "editorx.io", "wordpress.com", "tiiny.site", "glitch.io", "render.com",
                "onrender.com", "fly.dev", "pantheonsite.io", "myshopify.com", "linktr.ee")
BRANDS = ("paypal", "apple", "icloud", "microsoft", "office", "outlook", "office365", "onedrive",
          "netflix", "amazon", "google", "gmail", "facebook", "meta", "instagram", "whatsapp",
          "linkedin", "twitter", "dhl", "fedex", "usps", "ups", "coinbase", "binance",
          "metamask", "blockchain", "wellsfargo", "chase", "citi", "hsbc", "barclays",
          "santander", "bnp", "bankofamerica", "americanexpress", "amex", "visa", "mastercard",
          "steam", "roblox", "adobe", "dropbox", "docusign", "yahoo", "aol", "att", "verizon",
          "spotify", "ebay", "walmart", "telegram", "trezor", "ledger", "opensea", "uniswap",
          "irs", "hmrc", "govuk", "postbank", "sparkasse", "ing", "rakuten", "aeon")
PHISH_WORDS = ("login", "log-in", "signin", "sign-in", "verify", "verification", "secure",
               "account", "update", "confirm", "support", "wallet", "auth", "recovery",
               "unlock", "suspend", "appeal", "billing", "payment", "invoice", "bonus",
               "free", "gift", "claim", "reward", "airdrop", "service", "helpdesk", "webmail",
               "password", "validate", "restore", "connect", "dapp", "bank", "online")
# Reputation layer: official domains of very well-known sites. The training data
# has no legitimate URLs from big brands (and 782 phishing pages hosted on
# docs.google.com), so without this the model treats brand names as suspicious.
KNOWN_SAFE = {
    "google.com", "youtube.com", "gmail.com", "facebook.com", "instagram.com", "whatsapp.com",
    "twitter.com", "x.com", "linkedin.com", "microsoft.com", "live.com", "outlook.com",
    "office.com", "microsoftonline.com", "bing.com", "apple.com", "icloud.com", "amazon.com",
    "amazon.in", "amazon.co.uk", "yahoo.com", "wikipedia.org", "wikimedia.org", "github.com",
    "gitlab.com", "stackoverflow.com", "reddit.com", "netflix.com", "paypal.com", "ebay.com",
    "walmart.com", "adobe.com", "dropbox.com", "zoom.us", "spotify.com", "python.org",
    "pypi.org", "mozilla.org", "cloudflare.com", "openai.com", "bbc.co.uk", "bbc.com",
    "cnn.com", "nytimes.com", "theguardian.com", "medium.com", "quora.com", "pinterest.com",
    "tiktok.com", "telegram.org", "discord.com", "twitch.tv", "imdb.com", "booking.com",
    "airbnb.com", "chase.com", "bankofamerica.com", "wellsfargo.com", "citi.com", "hsbc.com",
    "coinbase.com", "binance.com", "kaggle.com", "coursera.org", "udemy.com", "w3schools.com",
    "geeksforgeeks.org", "skype.com", "yandex.ru", "baidu.com", "alibaba.com",
    "aliexpress.com", "daraz.pk", "dhl.com", "fedex.com", "usps.com", "ups.com", "irs.gov",
    "gov.uk", "steamcommunity.com", "steampowered.com", "roblox.com", "docusign.com",
}
# Platforms on those domains where ANYONE can publish a page: never auto-trusted.
USER_CONTENT = ("docs.google.com", "sites.google.com", "drive.google.com", "script.google.com",
                "forms.office.com", "sway.office.com", "onedrive.live.com", "gist.github.com",
                "medium.com", "dropbox.com", "web.telegram.org")
SHORTENERS = ("bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly", "cutt.ly",
              "rebrand.ly", "shorturl.at", "rb.gy", "tiny.cc")
IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")


# --------------------------------------------------------------------------
# URL parsing and feature extraction
# --------------------------------------------------------------------------
def parse(url):
    url = url.strip()
    if not re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", url):
        url = "http://" + url
    try:
        parts = urlsplit(url)
        host = (parts.hostname or "").lower().strip(".")
        port = parts.port
    except ValueError:
        parts, host, port = urlsplit("http://invalid"), "", None
    return url, parts, host, port


def registered_domain(host):
    """example.co.uk / example.com (approximation of the public-suffix rule)."""
    labels = host.split(".")
    if IP_RE.match(host) or len(labels) < 2:
        return host
    if len(labels) >= 3 and labels[-2] in SECOND_LEVEL and len(labels[-1]) == 2:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:])


def entropy(s):
    if not s:
        return 0.0
    counts = Counter(s)
    return -sum(c / len(s) * math.log2(c / len(s)) for c in counts.values())


def host_features(host):
    """Lexical, structural and domain features of a hostname (used by the models)."""
    h = host[4:] if host.startswith("www.") else host
    reg = registered_domain(h)
    labels = h.split(".")
    tld = "(ip)" if IP_RE.match(h) else (labels[-1] if labels else "")
    name = reg.split(".")[0] if reg else ""
    sub = h[:-len(reg)].rstrip(".") if reg and h.endswith(reg) else ""
    letters = re.sub(r"[^a-z]", "", h)
    tokens = set(re.split(r"[.\-]", h))

    def words_in(words):
        # long words may appear inside others ("paypal-login"); short ones ("ups",
        # "ing") must be a whole token, or they'd match "groups", "nothing", ...
        return [w for w in words if (len(w) >= 5 and w in h) or w in tokens]

    hosting = next((s for s in FREE_HOSTING if h == s or h.endswith("." + s)), None)
    brands = words_in(BRANDS)
    brand_outside = int(any(b != name for b in brands))   # paypal.com is fine,
    return {                                               # paypal-verify.com isn't
        # lexical
        "host_length": len(h),
        "name_length": len(name),
        "digits": sum(ch.isdigit() for ch in h),
        "digit_ratio": sum(ch.isdigit() for ch in h) / max(len(h), 1),
        "hyphens": h.count("-"),
        "entropy": entropy(h),
        "vowel_ratio": sum(ch in "aeiou" for ch in letters) / max(len(letters), 1),
        "longest_consonant_run": max((len(m) for m in re.findall(r"[bcdfghjklmnpqrstvwxz]+", h)),
                                     default=0),
        "longest_label": max((len(x) for x in labels), default=0),
        # structural
        "dots": h.count("."),
        "subdomain_depth": len(sub.split(".")) if sub else 0,
        "subdomain_length": len(sub),
        "is_ip": int(bool(IP_RE.match(h))),
        "punycode": int("xn--" in h),
        # domain
        "tld_length": len(tld),
        "tld_is_country": int(len(tld) == 2),
        "free_hosting": int(hosting is not None),
        "url_shortener": int(h in SHORTENERS),
        "brand_outside_domain": brand_outside,
        "brand_words": len(brands),
        "phishing_words": len(words_in(PHISH_WORDS)),
        "_tld": tld,                        # turned into a learned risk score
    }


def url_features(url):
    """Every feature of a full URL: host features + path/query structure.
    Path features are reported (and shown as reasons) but not used for training,
    because the dataset's legitimate URLs never have a path (see top of file)."""
    full, parts, host, port = parse(url)
    f = host_features(host)
    path, query = parts.path or "", parts.query or ""
    f.update({
        "uses_https": int(full.lower().startswith("https://")),
        "has_port": int(port is not None),
        "url_length": len(full),
        "path_length": len(path),
        "path_depth": path.count("/"),
        "query_params": len([q for q in query.split("&") if q]),
        "has_at_sign": int("@" in full),
        "double_slash_redirect": int("//" in full.split("://", 1)[-1]),
        "path_phishing_words": sum(w in (path + query).lower() for w in PHISH_WORDS),
        "path_has_exe_or_zip": int(bool(re.search(r"\.(exe|zip|apk|scr|js)$", path.lower()))),
    })
    return f, host


MODEL_FEATURES = [k for k in host_features("www.example.com") if not k.startswith("_")] + \
    ["tld_risk"]


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_dataset():
    if not CSV.exists():
        print("Downloading PhiUSIIL dataset (~15 MB) from archive.ics.uci.edu ...")
        import ssl
        try:
            import certifi
            ctx = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            ctx = ssl.create_default_context()
        DATA_DIR.mkdir(exist_ok=True)
        with urllib.request.urlopen(DATA_URL, context=ctx, timeout=300) as r:
            zipfile.ZipFile(io.BytesIO(r.read())).extractall(DATA_DIR)
    df = pd.read_csv(CSV, usecols=["URL", "label"])
    df["phishing"] = 1 - df["label"]                     # dataset uses 1 = legitimate
    return df[["URL", "phishing"]].rename(columns={"URL": "url"})


def build_table(df):
    """One row per unique hostname with its features."""
    rows, hosts = [], []
    for url in df.url:
        f, host = url_features(url)
        rows.append(f)
        hosts.append(host[4:] if host.startswith("www.") else host)
    X = pd.DataFrame(rows)
    X["host"] = hosts
    X["phishing"] = df.phishing.values
    X["url"] = df.url.values
    # a hostname labelled both ways is ambiguous: drop it; then one row per host
    label_count = X.groupby("host").phishing.nunique()
    X = X[X.host.map(label_count) == 1]
    return X.drop_duplicates("host").reset_index(drop=True)


class TldRisk:
    """Smoothed phishing rate per top-level domain, learned from training data only."""

    def fit(self, tlds, y, smooth=20):
        self.prior = float(np.mean(y))
        g = pd.DataFrame({"t": tlds, "y": y}).groupby("t").y.agg(["sum", "count"])
        self.rate = ((g["sum"] + smooth * self.prior) / (g["count"] + smooth)).to_dict()
        return self

    def transform(self, tlds):
        return np.array([self.rate.get(t, self.prior) for t in tlds])


def matrix(table, tld_risk):
    X = table[[c for c in MODEL_FEATURES if c != "tld_risk"]].copy()
    X["tld_risk"] = tld_risk.transform(table["_tld"])
    return X[MODEL_FEATURES].values.astype(float)


# --------------------------------------------------------------------------
# Training and evaluation
# --------------------------------------------------------------------------
def metrics(y, prob, threshold=0.5):
    pred = (prob >= threshold).astype(int)
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred),
            "recall": recall_score(y, pred), "F1": f1_score(y, pred),
            "ROC-AUC": roc_auc_score(y, prob)}


def train_and_evaluate(save_charts=True, seed=42):
    import joblib
    t0 = time.perf_counter()
    df = load_dataset()
    raw = len(df)
    df = df.drop_duplicates("url")
    print(f"URLs: {raw:,} ({raw - len(df)} duplicates removed) | "
          f"phishing {df.phishing.mean():.1%}")

    # the shortcut, measured on the raw URLs
    shortcut = (~df.url.str.startswith("https://www.")).astype(int)
    shortcut_acc = (shortcut == df.phishing).mean()
    print(f'Dataset shortcut: rule "not starting with https://www. = phishing" is '
          f"{shortcut_acc:.1%} accurate - so the models learn from hostnames instead.")

    table = build_table(df)
    print(f"Unique hostnames: {len(table):,} (features built in {time.perf_counter() - t0:.0f} s)")
    train, test = train_test_split(table, test_size=0.2, stratify=table.phishing,
                                   random_state=seed)
    # 10% of the training hostnames are held back to choose the decision threshold
    train, val = train_test_split(train, test_size=0.1, stratify=train.phishing,
                                  random_state=seed)
    tld = TldRisk().fit(train["_tld"], train.phishing)
    Xtr, Xte, Xval = matrix(train, tld), matrix(test, tld), matrix(val, tld)
    ytr, yte, yval = train.phishing.values, test.phishing.values, val.phishing.values

    models = {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
        "Random forest": RandomForestClassifier(n_estimators=200, min_samples_leaf=2,
                                                n_jobs=-1, random_state=seed),
        "Gradient boosting": HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                                            random_state=seed),
    }
    results, probs = {}, {}
    for name, model in models.items():
        t = time.perf_counter()
        model.fit(Xtr, ytr)
        probs[name] = model.predict_proba(Xte)[:, 1]
        results[name] = {**metrics(yte, probs[name]), "seconds": time.perf_counter() - t}
        print(f"  trained {name} ({results[name]['seconds']:.0f} s)")

    # text model: character n-grams of the hostname
    t = time.perf_counter()
    text = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3,
                                         sublinear_tf=True, max_features=200_000),
                         LogisticRegression(max_iter=2000, C=4))
    text.fit(train.host, ytr)
    probs["Char n-gram text model"] = text.predict_proba(test.host)[:, 1]
    results["Char n-gram text model"] = {**metrics(yte, probs["Char n-gram text model"]),
                                         "seconds": time.perf_counter() - t}
    print("  trained Char n-gram text model")

    # ensemble: average of gradient boosting (features) and text model
    probs["Ensemble (boosting + text)"] = (probs["Gradient boosting"] +
                                           probs["Char n-gram text model"]) / 2
    results["Ensemble (boosting + text)"] = {**metrics(yte, probs["Ensemble (boosting + text)"]),
                                             "seconds": np.nan}

    # decision threshold: best F1 on the validation hostnames (not the test set)
    p_val = (models["Gradient boosting"].predict_proba(Xval)[:, 1] +
             text.predict_proba(val.host)[:, 1]) / 2
    grid = np.arange(0.20, 0.71, 0.01)
    threshold = float(grid[np.argmax([f1_score(yval, p_val >= t) for t in grid])])
    name = f"Ensemble, tuned threshold {threshold:.2f}"
    probs[name] = probs["Ensemble (boosting + text)"]
    results[name] = {**metrics(yte, probs[name], threshold), "seconds": np.nan}
    res = pd.DataFrame(results).T

    best = res["F1"].idxmax()
    print(f"\nTest set: {len(test):,} hostnames never seen in training\n")
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 200):
        print(res.to_string())
    print(f"\nBest by F1: {best}")

    # feature importance from the random forest
    imp = pd.Series(models["Random forest"].feature_importances_, index=MODEL_FEATURES) \
        .sort_values(ascending=False)

    final = {"features": models["Gradient boosting"], "text": text,
             "tld": {"rate": tld.rate, "prior": tld.prior},   # plain data: loads anywhere
             "threshold": threshold, "metrics": res, "importance": imp,
             "test_size": len(test)}
    MODEL_FILE.parent.mkdir(exist_ok=True)
    joblib.dump(final, MODEL_FILE, compress=3)
    print(f"Saved model to {MODEL_FILE} (decision threshold {threshold:.2f})")

    if save_charts:
        plot_results(res, probs, yte, imp, threshold)
    return res, imp


def plot_results(res, probs, y, imp, threshold, save_to=HERE / "evaluation.png"):
    import matplotlib
    if "ipykernel" not in sys.modules:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.2))
    for name, p in probs.items():
        if name.startswith("Ensemble,"):
            continue                                   # same curve as the ensemble
        fpr, tpr, _ = roc_curve(y, p)
        ax[0].plot(fpr, tpr, label=f"{name} (AUC {res.loc[name, 'ROC-AUC']:.3f})")
    ax[0].plot([0, 1], [0, 1], "k:", lw=1)
    ax[0].set(title="ROC curves (test hostnames)", xlabel="false positive rate (safe flagged)",
              ylabel="true positive rate (phishing caught)")
    ax[0].legend(fontsize=8, loc="lower right")

    pred = (probs["Ensemble (boosting + text)"] >= threshold).astype(int)
    cm = confusion_matrix(y, pred)
    ax[1].imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        ax[1].text(j, i, f"{v:,}\n({v / cm[i].sum():.1%})", ha="center", va="center",
                   color="white" if v > cm.max() / 2 else "black", fontsize=11)
    ax[1].set(title=f"Confusion matrix: ensemble (threshold {threshold:.2f})",
              xticks=[0, 1], yticks=[0, 1],
              xticklabels=["predicted safe", "predicted phishing"],
              yticklabels=["actually safe", "actually phishing"])

    imp.head(15)[::-1].plot.barh(ax=ax[2], color="#C44E52")
    ax[2].set(title="Most important features (random forest)", xlabel="importance")
    fig.tight_layout()
    fig.savefig(save_to, dpi=100)
    plt.close(fig)
    print(f"Saved chart to {save_to}")


# --------------------------------------------------------------------------
# Prediction with reasons
# --------------------------------------------------------------------------
_model = None


def load_model():
    global _model
    if _model is None:
        import joblib
        if not MODEL_FILE.exists():
            print("No trained model yet - training now (about a minute)...")
            train_and_evaluate(save_charts=False)
        _model = joblib.load(MODEL_FILE)
        tld = TldRisk()
        tld.rate, tld.prior = _model["tld"]["rate"], _model["tld"]["prior"]
        _model["tld"] = tld
    return _model


def reasons_for(f):
    r = []
    if f["is_ip"]:
        r.append("uses an IP address instead of a domain name")
    if f["brand_outside_domain"]:
        r.append("contains a brand name that isn't the real domain")
    if f["free_hosting"]:
        r.append("hosted on a free website/app-hosting platform")
    if f["url_shortener"]:
        r.append("link shortener hides the real destination")
    if f["phishing_words"]:
        r.append("phishing words in the domain (login, verify, secure, ...)")
    if f["hyphens"] >= 2:
        r.append(f"{f['hyphens']} hyphens in the domain")
    if f["punycode"]:
        r.append("punycode (look-alike characters)")
    if f["subdomain_depth"] >= 3:
        r.append(f"{f['subdomain_depth']} levels of subdomains")
    if f["digit_ratio"] > 0.2:
        r.append("many digits in the domain")
    if f["entropy"] > 4.0 and f["vowel_ratio"] < 0.25:
        r.append("random-looking domain name")
    if f["has_at_sign"]:
        r.append("'@' in the URL (browser ignores what comes before it)")
    if f["double_slash_redirect"]:
        r.append("'//' redirect inside the URL")
    if f["path_phishing_words"]:
        r.append("phishing words in the path (login, verify, ...)")
    if f["path_has_exe_or_zip"]:
        r.append("links straight to a file download")
    if not f["uses_https"]:
        r.append("no HTTPS")
    if f["has_port"]:
        r.append("unusual port number")
    return r


def check(urls, threshold=None):
    m = load_model()
    threshold = m.get("threshold", 0.5) if threshold is None else threshold
    out = []
    for url in urls:
        f, host = url_features(url)
        host = host[4:] if host.startswith("www.") else host
        row = pd.DataFrame([f])
        row["tld_risk"] = m["tld"].transform([f["_tld"]])
        p_feat = m["features"].predict_proba(row[MODEL_FEATURES].values.astype(float))[0, 1]
        p_text = m["text"].predict_proba([host])[0, 1]
        p = (p_feat + p_text) / 2
        reasons = reasons_for(f)
        user_content = any(host == u or host.endswith("." + u) for u in USER_CONTENT)
        if user_content:
            reasons.append("anyone can publish pages on this platform - check the content")
        elif registered_domain(host) in KNOWN_SAFE:
            p = min(p, 0.02)                     # reputation layer: official domain
            reasons = ["well-known official domain (reputation list)"]
        out.append({"url": url, "verdict": "PHISHING" if p >= threshold else "SAFE",
                    "phishing probability": round(float(p), 3),
                    "warning signs": "; ".join(reasons) or "none found"})
    return pd.DataFrame(out)


def main():
    parser = argparse.ArgumentParser(description="Phishing URL detector")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("train", help="train and evaluate the models")
    c = sub.add_parser("check", help="classify URLs (or type them interactively)")
    c.add_argument("urls", nargs="*")
    args = parser.parse_args()

    if args.cmd == "train":
        train_and_evaluate()
    elif args.cmd == "check":
        urls = args.urls
        if urls:
            with pd.option_context("display.max_colwidth", 80, "display.width", 250):
                print(check(urls).to_string(index=False))
        else:
            print("Type a URL to check (empty line to quit).")
            while True:
                u = input("\nURL: ").strip()
                if not u:
                    break
                r = check([u]).iloc[0]
                print(f"  {r['verdict']}  (phishing probability {r['phishing probability']:.1%})")
                print(f"  warning signs: {r['warning signs']}")


if __name__ == "__main__":
    main()
