"""Table 3: re-ranking on top of the final embedding (CUB zero-shot test split).

alpha-QE, DBA and k-reciprocal re-ranking, each with parameters chosen on the
validation classes; k-reciprocal is also run with the paper's settings (k1=20, k2=6,
lambda=0.3) for reference.
"""

from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import FEATURES, final_embedding, md_table, save_results, train_only_embedding

from vsearch.features.extractor import load_features
from vsearch.metrics import evaluate_distance, evaluate_retrieval, rank
from vsearch.rerank.kreciprocal import k_reciprocal_distance
from vsearch.rerank.qe import alpha_qe, dba


def run_qe(x, y, n, alpha):
    ranked = rank(x, x, n, exclude_self=True)
    return evaluate_retrieval(alpha_qe(x, x, ranked, n, alpha), y, gallery=x)


def run_dba(x, y, k, alpha, qe=None):
    g = dba(x, k, alpha)
    q = x
    if qe:
        n, a = qe
        q = alpha_qe(x, g, rank(x, g, n, exclude_self=True), n, a)
    return evaluate_retrieval(q, y, gallery=g)


def main() -> None:
    final = final_embedding()
    name, key, embed = final.name, final.key, final.embed
    feats = load_features(FEATURES / "cub_all.npz")
    y_all = feats["labels"]
    train, val, test = y_all < 80, (y_all >= 80) & (y_all < 100), y_all >= 100
    # tune on validation with the embedding fit on the training classes only (it has not seen them)
    embed_train = train_only_embedding(final, feats[key][train], y_all[train])
    xv, yv = embed_train(feats[key][val]), y_all[val]
    xt, yt = embed(feats[key][test]), y_all[test]

    def pick(grid, fn):
        scored = [(fn(xv, yv, *g)["MAP@R"], g) for g in grid]
        return max(scored)[1]

    results = {"embedding": name}
    t = time.perf_counter()
    rows = [["none", "", *_fmt(evaluate_retrieval(xt, yt))]]
    results["none"] = evaluate_retrieval(xt, yt)

    qe = pick(itertools.product([1, 2, 5, 10, 20, 50], [0.0, 1.0, 3.0, 5.0]), run_qe)
    results["alpha_qe"] = {"n": qe[0], "alpha": qe[1], "test": run_qe(xt, yt, *qe)}
    rows.append(["αQE", f"n={qe[0]}, α={qe[1]:g}", *_fmt(results["alpha_qe"]["test"])])
    # fixed reference, not tuned: the engine's defaults for the `expand` flag
    results["alpha_qe_engine_default"] = run_qe(xt, yt, 10, 3.0)
    rows.append(["αQE", "n=10, α=3 (engine default)", *_fmt(results["alpha_qe_engine_default"])])

    d = pick(itertools.product([1, 2, 5, 10, 20, 50], [0.0, 3.0]), run_dba)
    results["dba"] = {"k": d[0], "alpha": d[1], "test": run_dba(xt, yt, *d)}
    rows.append(["DBA", f"k={d[0]}, α={d[1]:g}", *_fmt(results["dba"]["test"])])
    results["dba_qe"] = {"test": run_dba(xt, yt, *d, qe=qe)}
    rows.append(["DBA + αQE", "as above", *_fmt(results["dba_qe"]["test"])])

    def kr(x, y, k1, k2, lam):
        return evaluate_distance(k_reciprocal_distance(x, k1, k2, lam), y)

    paper = kr(xt, yt, 20, 6, 0.3)
    results["k_reciprocal_paper"] = paper
    rows.append(["k-reciprocal", "k1=20, k2=6, λ=0.3 (paper)", *_fmt(paper)])
    g = pick(itertools.product([10, 20, 30, 50], [3, 6, 10], [0.1, 0.3, 0.6]), kr)
    results["k_reciprocal_tuned"] = {"k1": g[0], "k2": g[1], "lambda": g[2], "test": kr(xt, yt, *g)}
    rows.append(
        ["k-reciprocal", f"k1={g[0]}, k2={g[1]}, λ={g[2]} (val-tuned)", *_fmt(results["k_reciprocal_tuned"]["test"])]
    )
    results["seconds"] = time.perf_counter() - t

    table = md_table(["re-ranking", "parameters", "R@1", "R@2", "R@4", "R@8", "MAP@R"], rows)
    note = (
        "DBA and k-reciprocal use the gallery's own neighbour graph. In this leave-one-out protocol every query"
        " is also a gallery item, so both see the query offline (a transductive setting that flatters them);"
        " αQE only uses the query's own results."
    )
    save_results("reranking", results, f"Embedding: {name}\n\n{table}\n\n{note}")


def _fmt(m):
    return [100 * m["R@1"], 100 * m["R@2"], 100 * m["R@4"], 100 * m["R@8"], 100 * m["MAP@R"]]


if __name__ == "__main__":
    main()
