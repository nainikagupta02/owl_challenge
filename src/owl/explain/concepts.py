# tile clusters and tissue groups
import json

import numpy as np
from sklearn.cluster import MiniBatchKMeans


def fit_centroids(feature_arrays, n_clusters=32, per_slide=2000, seed=0):
    rng = np.random.default_rng(seed)
    sample = [f[rng.choice(len(f), min(per_slide, len(f)), replace=False)]
              for f in feature_arrays if len(f)]
    km = MiniBatchKMeans(n_clusters=n_clusters, random_state=seed, batch_size=4096, n_init=3)
    km.fit(np.concatenate(sample).astype(np.float32))
    return km.cluster_centers_.astype(np.float32)


def assign(features, centroids):
    f = np.asarray(features, dtype=np.float32)
    d = (f ** 2).sum(1, keepdims=True) - 2 * f @ centroids.T + (centroids ** 2).sum(1)
    k = d.argmin(1)
    return k, d[np.arange(len(f)), k]


def assign_with_purity(features, centroids):
    f = np.asarray(features, dtype=np.float32)
    c = np.asarray(centroids, dtype=np.float32)
    d = np.maximum((f ** 2).sum(1, keepdims=True) - 2 * f @ c.T + (c ** 2).sum(1), 0)
    order = np.argsort(d, axis=1)[:, :2]
    rows = np.arange(len(f))
    d1, d2 = np.sqrt(d[rows, order[:, 0]]), np.sqrt(d[rows, order[:, 1]])
    return order[:, 0], order[:, 1], 1 - d1 / np.maximum(d2, 1e-9)


def slide_breakdown(assignments, scores, n_clusters):
    n = max(1, len(assignments))
    share = np.bincount(assignments, minlength=n_clusters) / n
    contrib = np.bincount(assignments, weights=scores, minlength=n_clusters)
    return share, contrib


def cohort_stats(shares, contribs, n_tiles, high_risk):
    tiles_per_cluster = shares * n_tiles[:, None]
    stats = []
    for k in range(shares.shape[1]):
        total = tiles_per_cluster[:, k].sum()
        stats.append({
            "cluster": k,
            "n_tiles": int(total),
            "n_slides_present": int((shares[:, k] > 0.001).sum()),
            "mean_contribution_per_tile": float(contribs[:, k].sum() / total) if total else 0.0,
            "mean_share_high_risk": float(shares[high_risk, k].mean()),
            "mean_share_low_risk": float(shares[~high_risk, k].mean()),
        })
    return stats


def default_names(n_clusters):
    return {str(k): {"name": "unnamed", "known": False, "source": ""} for k in range(n_clusters)}


def load_names(path):
    with open(path) as f:
        return json.load(f)


def cluster_label(names, k):
    entry = names.get(str(k), {})
    name = entry.get("name", "unnamed")
    return f"C{k} {name}" if name != "unnamed" else f"C{k}"


def top_tiles(scores, k, clusters=None, per_cluster=2, exclude=(), min_frac=0.0, floor_abs=0.0):
    scores = np.asarray(scores)
    order = np.argsort(scores)
    def pick(idx, sign):
        top = max([sign * scores[i] for i in idx[:1]] + [0.0])
        floor = max(min_frac * top, floor_abs)
        out, used = [], {}
        for i in idx:
            if sign * scores[i] <= floor:
                break
            if clusters is not None:
                c = int(clusters[i])
                if c in exclude or used.get(c, 0) >= per_cluster:
                    continue
                used[c] = used.get(c, 0) + 1
            out.append(int(i))
            if len(out) == k:
                break
        return np.array(out, dtype=int)

    return pick(order[::-1], 1), pick(order, -1)


def cluster_name(names, k):
    name = names.get(str(k), {}).get("name", "unnamed")
    return name if name != "unnamed" else f"pattern C{k}"


def artefact_clusters(names):
    return {int(k) for k, v in names.items() if v.get("artefact")}


def section_summary(scores, section_ids):
    out = {}
    for s in np.unique(section_ids):
        sel = section_ids == s
        out[int(s)] = {"n_tiles": int(sel.sum()), "mean": float(scores[sel].mean()),
                       "sum": float(scores[sel].sum())}
    return out
