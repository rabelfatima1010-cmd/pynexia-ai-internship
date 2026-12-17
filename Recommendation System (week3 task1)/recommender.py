"""
Movie Recommendation System (MovieLens, NumPy + pandas)

What it does:
    1. Analyse user behaviour: ratings, tags, activity per user, popular
       genres and movies (charts saved to analysis.png).
    2. Learn user preferences with four methods, all written from scratch:
         - Popularity baseline      most-rated movies (not personalised)
         - User-based CF            "people with similar taste liked..."
         - Item-based CF            "because you liked X, you may like Y"
         - Matrix factorisation     learns hidden taste factors (SVD-style,
                                    trained with stochastic gradient descent)
    3. Generate ranked, personalised top-N lists for existing users, or for a
       new user who searches for movies and rates a few of them.
    4. Evaluate every method on held-out ratings: RMSE / MAE (rating
       accuracy) and Precision@10, Recall@10, NDCG@10 (ranking quality).

Usage:
    python recommender.py                         demo: profile + top 10 for user 1
    python recommender.py analyze                 data analysis + analysis.png
    python recommender.py recommend --user 42     top 10 for user 42 (all methods)
    python recommender.py recommend --user 42 --method item --n 20
    python recommender.py search "toy story"      find movies by title
    python recommender.py new-user                rate a few movies, get recommendations
    python recommender.py evaluate                compare methods + evaluation.png

Data: MovieLens "latest-small" by GroupLens (grouplens.org), downloaded
automatically on first run (about 1 MB). Its licence does not allow
re-sharing, so it is not included in this repository.
"""

import argparse
import io
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
DATA_URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
LIKED = 4.0                     # a rating of 4+ counts as "liked" when evaluating
MIN_SUPPORT = 10                # only recommend movies with at least 10 ratings
# (The model settings below were tuned on a separate validation split, seed 7,
#  so the evaluation on the test split, seed 42, stays fair.)


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def load_movielens():
    folder = DATA_DIR / "ml-latest-small"
    if not (folder / "ratings.csv").exists():
        print("Downloading MovieLens (ml-latest-small, ~1 MB) from grouplens.org ...")
        DATA_DIR.mkdir(exist_ok=True)
        # grouplens.org's certificate chains to a newer root (emSign Root CA - G1)
        # that some Windows certificate stores don't have yet, so verify it
        # against Mozilla's trusted list from certifi when it's installed.
        import ssl
        try:
            import certifi
            context = ssl.create_default_context(cafile=certifi.where())
        except ImportError:
            context = ssl.create_default_context()
        try:
            with urllib.request.urlopen(DATA_URL, context=context, timeout=60) as resp:
                content = resp.read()
        except Exception as e:
            sys.exit(f"Could not download the dataset: {e}\n"
                     f"Download {DATA_URL} and unzip it into {DATA_DIR}")
        zipfile.ZipFile(io.BytesIO(content)).extractall(DATA_DIR)
    ratings = pd.read_csv(folder / "ratings.csv")
    movies = pd.read_csv(folder / "movies.csv")
    tags = pd.read_csv(folder / "tags.csv")
    return ratings, movies, tags


class Data:
    """Index mapping between MovieLens ids and matrix rows/columns."""

    def __init__(self, ratings, movies, tags=None):
        self.ratings, self.tags = ratings, tags
        self.movies = movies.set_index("movieId")
        self.user_ids = np.sort(ratings.userId.unique())
        self.item_ids = np.sort(ratings.movieId.unique())
        self.uidx = {u: k for k, u in enumerate(self.user_ids)}
        self.iidx = {m: k for k, m in enumerate(self.item_ids)}
        self.n_users, self.n_items = len(self.user_ids), len(self.item_ids)

    def matrix(self, df):
        """Dense user x item rating matrix (0 = not rated) and its mask."""
        R = np.zeros((self.n_users, self.n_items), np.float32)
        R[df.userId.map(self.uidx).values, df.movieId.map(self.iidx).values] = df.rating.values
        return R, R > 0

    def title(self, item_col):
        return self.movies.at[self.item_ids[item_col], "title"]

    def genres(self, item_col):
        return self.movies.at[self.item_ids[item_col], "genres"].replace("|", ", ")


def split_ratings(ratings, test_frac=0.2, min_ratings=5, seed=42):
    """Hold out a random 20% of each user's ratings for testing."""
    rng = np.random.default_rng(seed)
    test_mask = np.zeros(len(ratings), bool)
    for _, rows in ratings.groupby("userId").indices.items():
        if len(rows) >= min_ratings:
            k = max(1, int(round(len(rows) * test_frac)))
            test_mask[rng.choice(rows, k, replace=False)] = True
    return ratings[~test_mask].reset_index(drop=True), ratings[test_mask].reset_index(drop=True)


# --------------------------------------------------------------------------
# Models: fit(data, train) / predict(u, items) / scores(u)
# --------------------------------------------------------------------------
class Baseline:
    """r = global mean + user bias + item bias (damped). Also used as a fallback."""

    def fit(self, data, train, item_damp=10, user_damp=15):
        self.data = data
        self.R, self.M = data.matrix(train)
        n_i, n_u = self.M.sum(0), self.M.sum(1)
        self.support = n_i                               # number of ratings per movie
        self.mu = self.R[self.M].mean()
        self.bi = ((self.R - self.mu) * self.M).sum(0) / (n_i + item_damp)
        resid = (self.R - self.mu - self.bi[None, :]) * self.M
        self.bu = resid.sum(1) / (n_u + user_damp)
        self.user_mean = np.where(n_u > 0, (self.R * self.M).sum(1) / np.maximum(n_u, 1), self.mu)
        return self

    def baseline(self, u, items):
        return self.mu + self.bu[u] + self.bi[items]

    def predict(self, u, items):
        return np.clip(self.baseline(u, items), 0.5, 5.0)


class Popularity(Baseline):
    name = "Popularity (baseline)"

    def scores(self, u):
        return self.support.astype(np.float32)          # number of ratings


class UserCF(Baseline):
    """User-based collaborative filtering with mean-centred cosine similarity."""
    name = "User-based CF"

    def __init__(self, k=30, shrink=50):
        self.k, self.shrink = k, shrink

    def fit(self, data, train):
        super().fit(data, train)
        Rc = np.where(self.M, self.R - self.user_mean[:, None], 0).astype(np.float32)
        norms = np.linalg.norm(Rc, axis=1) + 1e-9
        S = (Rc @ Rc.T) / np.outer(norms, norms)
        co = self.M.astype(np.float32) @ self.M.T.astype(np.float32)
        S *= co / (co + self.shrink)                     # trust overlaps of many movies
        np.fill_diagonal(S, 0)
        self.Rc, self.S = Rc, S
        return self

    def _neighbour_sums(self, u):
        nbrs = np.argpartition(-self.S[u], self.k)[:self.k]
        w = self.S[u, nbrs]
        w = np.where(w > 0, w, 0)
        num = w @ self.Rc[nbrs]
        den = w @ self.M[nbrs].astype(np.float32)
        return num, den

    def predict(self, u, items):
        num, den = self._neighbour_sums(u)
        pred = np.where(den[items] > 0, self.user_mean[u] + num[items] / (den[items] + 1e-9),
                        self.baseline(u, items))
        return np.clip(pred, 0.5, 5.0)

    def scores(self, u):
        num, den = self._neighbour_sums(u)
        return self.user_mean[u] + num / (den + 1.0)     # shrink when few neighbours rated it


class ItemCF(Baseline):
    """Item-based collaborative filtering with adjusted-cosine similarity
    (computed for movies with at least `min_count` ratings)."""
    name = "Item-based CF"

    def __init__(self, k=30, shrink=200, min_count=5, prior=5.0):
        # shrink: similarities based on few shared viewers are scaled down
        # prior:  a movie needs evidence from several similar movies to rank high
        self.k, self.shrink, self.min_count, self.prior = k, shrink, min_count, prior

    def fit(self, data, train):
        super().fit(data, train)
        self.keep = np.where(self.M.sum(0) >= self.min_count)[0]
        Rc = np.where(self.M, self.R - self.user_mean[:, None], 0)[:, self.keep].astype(np.float32)
        Mk = self.M[:, self.keep].astype(np.float32)
        norms = np.linalg.norm(Rc, axis=0) + 1e-9
        S = (Rc.T @ Rc) / np.outer(norms, norms)
        co = Mk.T @ Mk
        S *= co / (co + self.shrink)
        np.fill_diagonal(S, 0)
        self.S, self.col = S, {c: k for k, c in enumerate(self.keep)}
        return self

    def _user_sums(self, rated_cols, centred):
        """For every kept item, combine the user's k most similar rated items."""
        cols = [self.col[c] for c in rated_cols if c in self.col]
        if not cols:
            return None, None, None
        dev = centred[[k for k, c in enumerate(rated_cols) if c in self.col]]
        S = self.S[:, cols]
        k = min(self.k, S.shape[1])
        top = np.argpartition(-S, k - 1, axis=1)[:, :k]
        s = np.take_along_axis(S, top, axis=1)
        s = np.where(s > 0, s, 0)
        num = (s * dev[top]).sum(1)
        den = s.sum(1)
        return num, den, (top, s, dev, cols)

    def _for_user(self, u):
        rated = np.where(self.M[u])[0]
        return rated, self.R[u, rated] - self.user_mean[u]

    def predict(self, u, items):
        rated, dev = self._for_user(u)
        num, den, _ = self._user_sums(rated, dev)
        pred = self.baseline(u, items).astype(np.float64)
        if num is not None:
            for n, i in enumerate(items):
                k = self.col.get(i)
                if k is not None and den[k] > 0:
                    pred[n] = self.user_mean[u] + num[k] / den[k]
        return np.clip(pred, 0.5, 5.0)

    def scores_from(self, rated_cols, ratings, mean):
        out = np.full(self.data.n_items, -np.inf, np.float32)
        num, den, _ = self._user_sums(rated_cols, ratings - mean)
        if num is not None:
            out[self.keep] = mean + num / (den + self.prior)
        return out

    def scores(self, u):
        rated, _ = self._for_user(u)
        return self.scores_from(rated, self.R[u, rated], self.user_mean[u])

    def explain(self, rated_cols, ratings, mean, item):
        """The rated movie that contributed most to recommending `item`."""
        k = self.col.get(item)
        if k is None:
            return None
        best, best_val = None, 0.0
        for c, r in zip(rated_cols, ratings):
            j = self.col.get(c)
            if j is not None:
                val = self.S[k, j] * (r - mean)
                if val > best_val:
                    best, best_val = c, val
        return best


class MatrixFactorization(Baseline):
    """Biased matrix factorisation (Funk SVD): r = mu + b_u + b_i + p_u . q_i,
    trained with mini-batch stochastic gradient descent.
    For ranking, a small popularity bonus (pop_weight x log(number of ratings))
    is added: a model trained only to predict ratings otherwise fills the top
    of the list with niche films that a handful of fans rated highly."""
    name = "Matrix factorization"

    def __init__(self, factors=40, epochs=40, lr=0.01, reg=0.1, batch=256, seed=0,
                 pop_weight=0.5):
        self.f, self.epochs, self.lr, self.reg, self.batch, self.seed = \
            factors, epochs, lr, reg, batch, seed
        self.pop_weight = pop_weight

    def fit(self, data, train, verbose=False):
        super().fit(data, train)
        rng = np.random.default_rng(self.seed)
        u = train.userId.map(data.uidx).values
        i = train.movieId.map(data.iidx).values
        r = train.rating.values.astype(np.float32)
        self.P = rng.normal(0, 0.1, (data.n_users, self.f)).astype(np.float32)
        self.Q = rng.normal(0, 0.1, (data.n_items, self.f)).astype(np.float32)
        self.bu = np.zeros(data.n_users, np.float32)
        self.bi = np.zeros(data.n_items, np.float32)
        self.history = []
        for epoch in range(self.epochs):
            order = rng.permutation(len(r))
            for start in range(0, len(r), self.batch):
                b = order[start:start + self.batch]
                ub, ib = u[b], i[b]
                pu, qi = self.P[ub], self.Q[ib]
                err = r[b] - (self.mu + self.bu[ub] + self.bi[ib] + (pu * qi).sum(1))
                np.add.at(self.bu, ub, self.lr * (err - self.reg * self.bu[ub]))
                np.add.at(self.bi, ib, self.lr * (err - self.reg * self.bi[ib]))
                np.add.at(self.P, ub, self.lr * (err[:, None] * qi - self.reg * pu))
                np.add.at(self.Q, ib, self.lr * (err[:, None] * pu - self.reg * qi))
            pred = self.mu + self.bu[u] + self.bi[i] + (self.P[u] * self.Q[i]).sum(1)
            self.history.append(float(np.sqrt(np.mean((r - pred) ** 2))))
            if verbose:
                print(f"  epoch {epoch + 1:2d}: training RMSE {self.history[-1]:.3f}")
        return self

    def predict(self, u, items):
        p = self.mu + self.bu[u] + self.bi[items] + self.Q[items] @ self.P[u]
        return np.clip(p, 0.5, 5.0)

    def scores(self, u):
        raw = self.mu + self.bu[u] + self.bi + self.Q @ self.P[u]       # not clipped at 5
        return raw + self.pop_weight * np.log1p(self.support)


METHODS = {"popularity": Popularity, "user": UserCF, "item": ItemCF, "mf": MatrixFactorization}


# --------------------------------------------------------------------------
# Recommending
# --------------------------------------------------------------------------
def top_n(model, u, n=10):
    s = model.scores(u).astype(np.float64)
    s[model.M[u]] = -np.inf                              # never recommend what they've seen
    s[model.support < MIN_SUPPORT] = -np.inf             # need enough ratings to trust
    s[~np.isfinite(s)] = -np.inf
    k = min(n, int(np.isfinite(s).sum()))
    best = np.argpartition(-s, k - 1)[:k] if k else np.array([], int)
    return best[np.argsort(-s[best])]


def recommend(model, data, user_id, n=10):
    """Ranked, personalised list for an existing user (DataFrame)."""
    u = data.uidx[user_id]
    items = top_n(model, u, n)
    pred = model.predict(u, items)
    rows = []
    for rank, (i, p) in enumerate(zip(items, pred), 1):
        row = {"rank": rank, "movie": data.title(i), "genres": data.genres(i),
               "predicted rating": round(float(p), 2)}
        if isinstance(model, ItemCF):
            rated = np.where(model.M[u])[0]
            why = model.explain(rated, model.R[u, rated], model.user_mean[u], i)
            row["because you liked"] = data.title(why) if why is not None else ""
        rows.append(row)
    return pd.DataFrame(rows).set_index("rank")


def recommend_new_user(model, data, my_ratings, n=10):
    """Item-based recommendations for someone who isn't in the dataset.
    my_ratings: {movieId: rating}."""
    cols = np.array([data.iidx[m] for m in my_ratings if m in data.iidx])
    vals = np.array([my_ratings[data.item_ids[c]] for c in cols], np.float32)
    # With only a few ratings, blend the user's average with the global average,
    # so rating everything 4.5-5 still reads as "liked" rather than "average".
    mean = float((vals.sum() + 5 * model.mu) / (len(vals) + 5))
    s = model.scores_from(cols, vals, mean).astype(np.float64)
    s[cols] = -np.inf
    s[model.support < MIN_SUPPORT] = -np.inf
    k = min(n, int(np.isfinite(s).sum()))
    best = np.argpartition(-s, k - 1)[:k]
    best = best[np.argsort(-s[best])]
    num, den, _ = model._user_sums(cols, vals - mean)        # for the displayed prediction
    rows = []
    for rank, i in enumerate(best, 1):
        why = model.explain(cols, vals, mean, i)
        j = model.col[i]
        pred = mean + num[j] / den[j] if den[j] > 0 else mean
        rows.append({"rank": rank, "movie": data.title(i), "genres": data.genres(i),
                     "predicted rating": round(float(np.clip(pred, 0.5, 5)), 2),
                     "because you liked": data.title(why) if why is not None else ""})
    return pd.DataFrame(rows).set_index("rank")


def user_profile(data, model, user_id, n=5):
    """What we know about a user's taste."""
    u = data.uidx[user_id]
    rated = np.where(model.M[u])[0]
    r = model.R[u, rated]
    order = np.argsort(-r)[:n]
    fav = pd.DataFrame({"movie": [data.title(i) for i in rated[order]],
                        "their rating": r[order]})
    genre_score = {}
    for i, rating in zip(rated, r):
        for g in data.genres(i).split(", "):
            genre_score[g] = genre_score.get(g, 0) + (rating - model.user_mean[u])
    top_genres = [g for g, _ in sorted(genre_score.items(), key=lambda t: -t[1])[:4]]
    return {"ratings": len(rated), "average rating": round(float(model.user_mean[u]), 2),
            "favourite genres": top_genres, "top rated": fav}


def search_movies(data, query, n=10):
    """Find movies by (part of) the title, most-rated first."""
    counts = data.ratings.movieId.value_counts()
    hits = data.movies[data.movies.title.str.contains(query, case=False, regex=False)].copy()
    hits["ratings"] = hits.index.map(counts).fillna(0).astype(int)
    return hits.sort_values("ratings", ascending=False).head(n)[["title", "genres", "ratings"]]


# --------------------------------------------------------------------------
# Analysis
# --------------------------------------------------------------------------
def analyze(ratings, movies, tags, save_to=None):
    per_user = ratings.groupby("userId").size()
    per_movie = ratings.groupby("movieId").size()
    n_u, n_m = ratings.userId.nunique(), ratings.movieId.nunique()
    stats = {
        "ratings": len(ratings), "users": n_u, "movies rated": n_m,
        "tags": len(tags), "average rating": round(ratings.rating.mean(), 2),
        "sparsity (matrix empty)": f"{100 * (1 - len(ratings) / (n_u * n_m)):.1f}%",
        "ratings per user (median)": int(per_user.median()),
        "ratings per movie (median)": int(per_movie.median()),
        "movies with < 5 ratings": f"{100 * (per_movie < 5).mean():.0f}%",
    }
    genres = movies.set_index("movieId").loc[ratings.movieId, "genres"].str.split("|").explode()
    top_genres = genres.value_counts().head(10)
    top_movies = per_movie.sort_values(ascending=False).head(10)
    top_movies.index = movies.set_index("movieId").loc[top_movies.index, "title"]
    top_tags = tags.tag.str.lower().value_counts().head(10)

    if save_to:
        import matplotlib
        import matplotlib.pyplot as plt
        if "ipykernel" not in sys.modules:
            matplotlib.use("Agg")
        fig, ax = plt.subplots(2, 2, figsize=(13, 9))
        ratings.rating.value_counts().sort_index().plot.bar(ax=ax[0, 0], color="#4C72B0")
        ax[0, 0].set(title="How users rate (rating distribution)", xlabel="rating", ylabel="count")
        ax[0, 1].hist(per_user, bins=np.logspace(np.log10(20), np.log10(per_user.max()), 30),
                      color="#55A868")
        ax[0, 1].set(xscale="log", title="Ratings per user (activity)", xlabel="ratings (log scale)",
                     ylabel="users")
        top_genres[::-1].plot.barh(ax=ax[1, 0], color="#C44E52")
        ax[1, 0].set(title="Most-watched genres (by ratings)", xlabel="ratings")
        top_movies[::-1].plot.barh(ax=ax[1, 1], color="#8172B2")
        ax[1, 1].set(title="Most-rated movies", xlabel="ratings", ylabel="")
        fig.suptitle("MovieLens user interaction data", fontsize=15, weight="bold")
        fig.tight_layout()
        fig.savefig(save_to, dpi=110)
        plt.close(fig)
    return stats, top_genres, top_movies, top_tags


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------
def evaluate(data, train, test, models, n=10, verbose=True):
    """RMSE/MAE on held-out ratings + Precision/Recall/NDCG@n for ranking."""
    tu = test.userId.map(data.uidx).values
    ti = test.movieId.map(data.iidx).values
    tr = test.rating.values
    liked = test[test.rating >= LIKED].groupby("userId").movieId.apply(
        lambda s: {data.iidx[m] for m in s})
    discount = 1 / np.log2(np.arange(2, n + 2))
    rows = []
    for model in models:
        t0 = time.perf_counter()
        preds = np.empty(len(tr))
        for u in np.unique(tu):
            sel = tu == u
            preds[sel] = model.predict(u, ti[sel])
        prec, rec, ndcg, seen = [], [], [], set()
        for user_id, rel in liked.items():
            recs = top_n(model, data.uidx[user_id], n)
            seen.update(recs.tolist())
            hits = np.array([i in rel for i in recs], float)
            prec.append(hits.sum() / n)
            rec.append(hits.sum() / len(rel))
            ideal = discount[:min(len(rel), n)].sum()
            ndcg.append((hits[:len(discount)] * discount[:len(hits)]).sum() / ideal)
        rows.append({"method": model.name,
                     "RMSE": np.sqrt(np.mean((preds - tr) ** 2)),
                     "MAE": np.mean(np.abs(preds - tr)),
                     f"Precision@{n}": np.mean(prec), f"Recall@{n}": np.mean(rec),
                     f"NDCG@{n}": np.mean(ndcg),
                     "catalogue coverage": len(seen) / data.n_items,
                     "seconds": time.perf_counter() - t0})
        if verbose:
            print(f"  evaluated {model.name}")
    return pd.DataFrame(rows).set_index("method")


def plot_evaluation(results, save_to, n=10):
    import matplotlib
    import matplotlib.pyplot as plt
    if "ipykernel" not in sys.modules:
        matplotlib.use("Agg")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    results[[f"Precision@{n}", f"Recall@{n}", f"NDCG@{n}"]].plot.bar(ax=ax[0], rot=0)
    ax[0].set(title=f"Ranking quality of top-{n} lists (higher is better)", xlabel="")
    results[["RMSE", "MAE"]].plot.bar(ax=ax[1], rot=0, color=["#C44E52", "#DD8452"])
    ax[1].set(title="Rating prediction error (lower is better)", xlabel="", ylim=(0.5, None))
    for a in ax:
        a.tick_params(axis="x", labelsize=9)
        for c in a.containers:
            a.bar_label(c, fmt="%.3f", fontsize=7)
    fig.tight_layout()
    fig.savefig(save_to, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------
def build(method, data, train):
    t0 = time.perf_counter()
    model = METHODS[method]().fit(data, train)
    print(f"Trained {model.name} in {time.perf_counter() - t0:.1f} s")
    return model


def show(df):
    with pd.option_context("display.max_colwidth", 45, "display.width", 200):
        print(df.to_string())


def main():
    parser = argparse.ArgumentParser(description="Movie recommendation system (MovieLens)")
    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("analyze", help="analyse the user interaction data")
    r = sub.add_parser("recommend", help="top-N list for a user")
    r.add_argument("--user", type=int, default=1)
    r.add_argument("--method", choices=list(METHODS) + ["all"], default="all")
    r.add_argument("--n", type=int, default=10)
    s = sub.add_parser("search", help="find movies by title")
    s.add_argument("query")
    sub.add_parser("new-user", help="rate a few movies, then get recommendations")
    sub.add_parser("evaluate", help="compare the methods on held-out ratings")
    args = parser.parse_args()

    ratings, movies, tags = load_movielens()
    data = Data(ratings, movies, tags)
    cmd = args.cmd or "recommend"

    if cmd == "analyze":
        stats, genres, top, top_tags = analyze(ratings, movies, tags, HERE / "analysis.png")
        for k, v in stats.items():
            print(f"  {k:<28}{v}")
        print("\nMost-watched genres:\n" + genres.to_string())
        print("\nMost-rated movies:\n" + top.to_string())
        print("\nMost-used tags:\n" + top_tags.to_string())
        print(f"\nCharts saved to {HERE / 'analysis.png'}")

    elif cmd == "search":
        show(search_movies(data, args.query))

    elif cmd == "recommend":
        user = getattr(args, "user", 1)
        n = getattr(args, "n", 10)
        method = getattr(args, "method", "all")
        if user not in data.uidx:
            sys.exit(f"User {user} not found (ids {data.user_ids[0]}-{data.user_ids[-1]}).")
        methods = ["item", "mf", "user"] if method == "all" else [method]
        models = [build(m, data, ratings) for m in methods]
        prof = user_profile(data, models[0], user)
        print(f"\nUser {user}: {prof['ratings']} ratings, average {prof['average rating']}, "
              f"favourite genres: {', '.join(prof['favourite genres'])}")
        print("Their top-rated movies:")
        show(prof["top rated"])
        for m in models:
            print(f"\n=== Top {n} for user {user}: {m.name} ===")
            show(recommend(m, data, user, n))

    elif cmd == "new-user":
        model = build("item", data, ratings)
        mine = {}
        print("\nSearch for movies you've seen and rate them (0.5-5). Empty search = done.")
        while True:
            q = input("\nSearch title: ").strip()
            if not q:
                break
            hits = search_movies(data, q, 8).reset_index()
            if hits.empty:
                print("  no matches")
                continue
            for k, row in hits.iterrows():
                print(f"  {k + 1}. {row.title}")
            pick = input("Number to rate (Enter to skip): ").strip()
            if pick.isdigit() and 1 <= int(pick) <= len(hits):
                val = input("Your rating 0.5-5: ").strip()
                try:
                    mine[int(hits.loc[int(pick) - 1, "movieId"])] = min(5, max(0.5, float(val)))
                except ValueError:
                    print("  not a number, skipped")
        if len(mine) < 2:
            sys.exit("Rate at least 2 movies to get recommendations.")
        print(f"\nBased on your {len(mine)} ratings:")
        show(recommend_new_user(model, data, mine))

    elif cmd == "evaluate":
        train, test = split_ratings(ratings)
        print(f"Train: {len(train)} ratings, test: {len(test)} held-out ratings")
        models = [build(m, data, train) for m in ("popularity", "user", "item", "mf")]
        results = evaluate(data, train, test, models)
        with pd.option_context("display.float_format", "{:.3f}".format, "display.width", 200):
            print("\n" + results.to_string())
        plot_evaluation(results, HERE / "evaluation.png")
        print(f"\nChart saved to {HERE / 'evaluation.png'}")


if __name__ == "__main__":
    main()
