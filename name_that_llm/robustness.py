"""Stage 4 (E4): Frozen-model robustness and matched-view (Retrained) recoverability
under shared formatting, typography, case, and stopword perturbations.
"""

import argparse
import gc
import json
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

from .comparison import compare_predictions
from .evaluation import evaluate_predictions, prediction_frame, probability_columns
from .protocol import load_data, load_protocol
from .stylometry import FEATURE_NAMES, transform_stylometry
from .stylometry_experiments import aligned_proba, build_catboost, build_tfidf_vectorizer
from .transforms import (
    PERTURBATION_NAMES,
    TRANSFORMATIONS,
    TRANSFORMATION_SLUGS,
    apply_transformation,
    transformation_coverage,
)

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.metrics")
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.linear_model")


def holm_adjust(p_values):
    """Exact step-down Holm-Bonferroni adjustment preserving original order."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * p[idx])
        running_max = max(running_max, val)
        adjusted[idx] = running_max
    return adjusted.tolist()


def prompt_permutation_test_ba(data, baseline_oof, candidate_oof, protocol, *, n_perms=100000, seed=42):
    """Two-sided paired prompt-level sign-flip permutation test for pooled BA difference."""
    d = data.sort_values("id").reset_index(drop=True)
    y_true = d["model"].to_numpy()
    p_base = baseline_oof.set_index("id").loc[d["id"], "y_pred"].to_numpy()
    p_cand = candidate_oof.set_index("id").loc[d["id"], "y_pred"].to_numpy()

    group_codes, unique_groups = pd.factorize(d["prompt_id"], sort=True)
    label_map = {lbl: i for i, lbl in enumerate(protocol.labels)}
    y_idx = np.asarray([label_map[lbl] for lbl in y_true], dtype=np.int64)

    n_groups = len(unique_groups)
    n_classes = len(protocol.labels)
    total_support = np.bincount(y_idx, minlength=n_classes).astype(float)

    diff = np.zeros((n_groups, n_classes), dtype=float)
    np.add.at(diff, (group_codes, y_idx), (p_cand == y_true).astype(float) - (p_base == y_true).astype(float))
    # Exact per-prompt additive contribution to pooled balanced accuracy difference
    prompt_contrib = (diff / total_support[None, :]).mean(axis=1)
    obs_delta = float(prompt_contrib.sum())
    if abs(obs_delta) < 1e-15 and np.allclose(prompt_contrib, 0.0):
        return 0.0, 1.0

    rng = np.random.default_rng(seed)
    # Process in chunks to keep RAM tiny (<50 MB even for 100k perms)
    exceed = 0
    chunk = 20000
    done = 0
    while done < n_perms:
        cur = min(chunk, n_perms - done)
        signs = rng.choice((-1.0, 1.0), size=(cur, n_groups))
        perm_deltas = signs @ prompt_contrib
        exceed += int(np.sum(np.abs(perm_deltas) >= abs(obs_delta) - 1e-12))
        done += cur
    p_val = float((1 + exceed) / (n_perms + 1))
    return obs_delta, p_val


def load_stage2_hyperparams(stage2_dir, protocol):
    """Load fold-fixed C and alpha from Stage 2 selection (zero leakage; matches Anna's convention)."""
    c_by_fold = {f: 5.0 for f in range(protocol.n_splits)}
    alpha_by_fold = {f: 0.5 for f in range(protocol.n_splits)}
    tfidf_m = stage2_dir / "tfidf_tuned" / "metrics.json"
    ens_m = stage2_dir / "late_fusion_tfidf_style_vova" / "metrics.json"
    if tfidf_m.exists():
        sel = json.loads(tfidf_m.read_text()).get("meta", {}).get("selection", [])
        if len(sel) == protocol.n_splits:
            c_by_fold = {int(r["fold"]): float(r["C"]) for r in sel}
    if ens_m.exists():
        sel = json.loads(ens_m.read_text()).get("meta", {}).get("selection", [])
        if len(sel) == protocol.n_splits:
            alpha_by_fold = {int(r["fold"]): float(r["weight_first"]) for r in sel}
    return c_by_fold, alpha_by_fold


def run_robustness(data, protocol, output, models, perturbations, c_by_fold, alpha_by_fold, thread_count=4):
    labels = protocol.labels
    cols = list(FEATURE_NAMES)
    need_style = "style_vova" in models or "ensemble_vova" in models
    need_tfidf = "tfidf_tuned" in models or "ensemble_vova" in models
    all_views = ["Original", *perturbations]

    output.mkdir(parents=True, exist_ok=True)
    cov_df = transformation_coverage(data["text"], names=all_views)
    cov_df.to_csv(output / "transformation_coverage.csv", index=False)
    print("Transformation coverage saved.", flush=True)

    # Precompute transformed texts & per-text stylometry matrices (zero corpus fitting!)
    # Transformations are applied strictly to text strings; original `data` remains untouched for protocol/eval.
    view_texts = {name: apply_transformation(data["text"], name) for name in all_views}
    view_X = {}
    if need_style:
        t0 = time.time()
        for name in all_views:
            view_X[name] = transform_stylometry(view_texts[name]).set_axis(data.index, axis=0)
        print(f"Precomputed stylometry features for {len(all_views)} views in {time.time() - t0:.1f}s.", flush=True)

    # Collect per-fold prediction parts for every (model, view, mode)
    parts = {
        (m, v, mode): []
        for m in models
        for v in all_views
        for mode in ("Frozen", "Retrained")
    }

    for fold in range(protocol.n_splits):
        t_fold = time.time()
        split = protocol.split(data, fold)
        tr_idx = split.train_full.index
        te_idx = split.test.index
        y_tr = split.train_full["model"]
        alpha = alpha_by_fold[fold]
        c_val = c_by_fold[fold]
        print(f"\n--- Fold {fold}/{protocol.n_splits - 1} (C={c_val}, alpha={alpha:.2f}) ---", flush=True)

        # Fit Original models once for Frozen evaluation across all views
        orig_style_model = None
        orig_tfidf_vec = None
        orig_tfidf_clf = None
        if need_style:
            orig_style_model = build_catboost(thread_count=thread_count)
            orig_style_model.fit(view_X["Original"].loc[tr_idx, cols], y_tr)
        if need_tfidf:
            orig_tfidf_vec = build_tfidf_vectorizer()
            X_tr_tf = orig_tfidf_vec.fit_transform(view_texts["Original"].loc[tr_idx])
            orig_tfidf_clf = LogisticRegression(C=c_val, max_iter=1000, random_state=42).fit(X_tr_tf, y_tr)
            del X_tr_tf

        for view in all_views:
            # --- Frozen evaluation ---
            p_style_fr = aligned_proba(orig_style_model, view_X[view].loc[te_idx, cols], labels) if need_style else None
            p_tfidf_fr = aligned_proba(orig_tfidf_clf, orig_tfidf_vec.transform(view_texts[view].loc[te_idx]), labels) if need_tfidf else None
            p_ens_fr = (alpha * p_tfidf_fr + (1.0 - alpha) * p_style_fr) if "ensemble_vova" in models else None

            if "style_vova" in models:
                parts[("style_vova", view, "Frozen")].append(prediction_frame(split.test, p_style_fr, labels, fold=fold, protocol=protocol))
            if "tfidf_tuned" in models:
                parts[("tfidf_tuned", view, "Frozen")].append(prediction_frame(split.test, p_tfidf_fr, labels, fold=fold, protocol=protocol))
            if "ensemble_vova" in models:
                parts[("ensemble_vova", view, "Frozen")].append(prediction_frame(split.test, p_ens_fr, labels, fold=fold, protocol=protocol))

            # --- Retrained (matched-view) evaluation ---
            if view == "Original":
                p_style_rt, p_tfidf_rt, p_ens_rt = p_style_fr, p_tfidf_fr, p_ens_fr
            else:
                if need_style:
                    m_st = build_catboost(thread_count=thread_count)
                    m_st.fit(view_X[view].loc[tr_idx, cols], y_tr)
                    p_style_rt = aligned_proba(m_st, view_X[view].loc[te_idx, cols], labels)
                    del m_st
                else:
                    p_style_rt = None
                if need_tfidf:
                    vec_rt = build_tfidf_vectorizer()
                    X_tr_v = vec_rt.fit_transform(view_texts[view].loc[tr_idx])
                    clf_rt = LogisticRegression(C=c_val, max_iter=1000, random_state=42).fit(X_tr_v, y_tr)
                    p_tfidf_rt = aligned_proba(clf_rt, vec_rt.transform(view_texts[view].loc[te_idx]), labels)
                    del vec_rt, clf_rt, X_tr_v
                else:
                    p_tfidf_rt = None
                p_ens_rt = (alpha * p_tfidf_rt + (1.0 - alpha) * p_style_rt) if "ensemble_vova" in models else None
                gc.collect()

            if "style_vova" in models:
                parts[("style_vova", view, "Retrained")].append(prediction_frame(split.test, p_style_rt, labels, fold=fold, protocol=protocol))
            if "tfidf_tuned" in models:
                parts[("tfidf_tuned", view, "Retrained")].append(prediction_frame(split.test, p_tfidf_rt, labels, fold=fold, protocol=protocol))
            if "ensemble_vova" in models:
                parts[("ensemble_vova", view, "Retrained")].append(prediction_frame(split.test, p_ens_rt, labels, fold=fold, protocol=protocol))

        del orig_style_model, orig_tfidf_vec, orig_tfidf_clf
        gc.collect()
        print(f"  Fold {fold} finished in {time.time() - t_fold:.1f}s", flush=True)

    # Assemble complete OOFs, evaluate, run paired bootstrap + 100k prompt-permutation + Holm
    summary_rows = []
    sig_rows = []
    per_class_rows = []
    changed_examples = []
    d_sorted = data.sort_values("id").reset_index(drop=True)

    for m in models:
        m_dir = output / m
        m_dir.mkdir(parents=True, exist_ok=True)
        oof_orig = pd.concat(parts[(m, "Original", "Frozen")], ignore_index=True)
        rep_orig = evaluate_predictions(data, oof_orig, protocol, bootstrap_resamples=1000, bootstrap_seed=42)
        orig_ba = rep_orig["balanced_accuracy"]
        orig_pc = {r["label"]: r["recall"] for r in rep_orig["per_class"]}
        oof_orig.to_csv(m_dir / "original_oof.csv", index=False)
        (m_dir / "original_metrics.json").write_text(json.dumps(rep_orig, indent=2) + "\n")

        for mode in ("Frozen", "Retrained"):
            summary_rows.append({
                "model": m, "transformation": "Original", "mode": mode,
                "balanced_accuracy": orig_ba, "macro_f1": rep_orig["macro_f1"], "delta_ba_pp": 0.0,
            })

        m_sig_rows = []
        raw_pvals = []
        orig_pred_aligned = oof_orig.set_index("id").loc[d_sorted["id"], "y_pred"].to_numpy()
        y_true_aligned = d_sorted["model"].to_numpy()

        for view in perturbations:
            slug = TRANSFORMATION_SLUGS[view]
            for mode in ("Frozen", "Retrained"):
                oof_cur = pd.concat(parts[(m, view, mode)], ignore_index=True)
                rep_cur = evaluate_predictions(data, oof_cur, protocol, bootstrap_resamples=1000, bootstrap_seed=42)
                oof_cur.to_csv(m_dir / f"{slug}_{mode.lower()}_oof.csv", index=False)
                (m_dir / f"{slug}_{mode.lower()}_metrics.json").write_text(json.dumps(rep_cur, indent=2) + "\n")

                comp = compare_predictions(data, oof_orig, oof_cur, protocol, resamples=10000, seed=42)
                delta_pp = 100.0 * comp["pooled_ba_difference"]
                ci_low, ci_high = [100.0 * x for x in comp["paired_prompt_bootstrap"]["pooled_ba_difference_95ci"]]
                _, p_perm = prompt_permutation_test_ba(data, oof_orig, oof_cur, protocol, n_perms=100000, seed=42)

                summary_rows.append({
                    "model": m, "transformation": view, "mode": mode,
                    "balanced_accuracy": rep_cur["balanced_accuracy"],
                    "macro_f1": rep_cur["macro_f1"],
                    "delta_ba_pp": delta_pp,
                })
                m_sig_rows.append({
                    "model": m, "transformation": view, "mode": mode,
                    "delta_pp": delta_pp, "ci_low_pp": ci_low, "ci_high_pp": ci_high,
                    "p_value": p_perm, "family_size_m": 2 * len(perturbations),
                })
                raw_pvals.append(p_perm)

                # Per-class recall delta
                for r in rep_cur["per_class"]:
                    lbl = r["label"]
                    per_class_rows.append({
                        "model_arm": m, "transformation": view, "mode": mode,
                        "llm_class": lbl,
                        "original_recall": orig_pc[lbl],
                        "recall": r["recall"],
                        "delta_pp": 100.0 * (r["recall"] - orig_pc[lbl]),
                    })

                # Record a few flipped examples for Frozen key perturbations on style_vova
                if m == "style_vova" and mode == "Frozen" and view in ("Normalize typography", "No punctuation", "No stopwords"):
                    cur_pred_aligned = oof_cur.set_index("id").loc[d_sorted["id"], "y_pred"].to_numpy()
                    flipped_wrong = np.flatnonzero((orig_pred_aligned == y_true_aligned) & (cur_pred_aligned != y_true_aligned))
                    for pos in flipped_wrong[:3]:
                        rid = d_sorted.loc[pos, "id"]
                        orig_txt = d_sorted.loc[pos, "text"]
                        trans_txt = apply_transformation([orig_txt], view)[0]
                        changed_examples.append({
                            "model_arm": m, "transformation": view, "mode": mode,
                            "id": rid, "prompt_id": d_sorted.loc[pos, "prompt_id"],
                            "y_true": str(y_true_aligned[pos]),
                            "pred_original": str(orig_pred_aligned[pos]),
                            "pred_transformed": str(cur_pred_aligned[pos]),
                            "original_snippet": orig_txt[:260] + ("..." if len(orig_txt) > 260 else ""),
                            "transformed_snippet": trans_txt[:260] + ("..." if len(trans_txt) > 260 else ""),
                        })

        holm_p = holm_adjust(raw_pvals)
        for row, hp in zip(m_sig_rows, holm_p):
            row["p_holm"] = hp
            sig_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    sig_df = pd.DataFrame(sig_rows)
    pc_df = pd.DataFrame(per_class_rows)
    summary_df.to_csv(output / "summary.csv", index=False)
    sig_df.to_csv(output / "significance.csv", index=False)
    pc_df.to_csv(output / "per_class_recall.csv", index=False)
    (output / "changed_examples.json").write_text(json.dumps(changed_examples, indent=2, ensure_ascii=False) + "\n")
    (output / "protocol_info.json").write_text(json.dumps({
        "protocol_id": protocol.protocol_id,
        "models": list(models),
        "perturbations": list(perturbations),
        "C_by_fold": c_by_fold if need_tfidf else None,
        "alpha_by_fold": alpha_by_fold if "ensemble_vova" in models else None,
    }, indent=2) + "\n")

    print("\n=== Significance Summary ===")
    print(sig_df[["model", "transformation", "mode", "delta_pp", "ci_low_pp", "ci_high_pp", "p_holm"]].to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=Path("protocol/anna-groupkfold"))
    parser.add_argument("--stage2-dir", type=Path, default=Path("results/stylometry-anna-groupkfold"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+", default=["style_vova", "tfidf_tuned", "ensemble_vova"])
    parser.add_argument("--perturbations", nargs="+", default=list(PERTURBATION_NAMES))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    t0 = time.time()
    data = load_data(args.data)
    protocol = load_protocol(args.protocol)
    protocol.validate_frame(data)
    c_by_fold, alpha_by_fold = load_stage2_hyperparams(args.stage2_dir, protocol)
    run_robustness(
        data, protocol, args.output, args.models, args.perturbations,
        c_by_fold, alpha_by_fold, thread_count=args.threads,
    )
    print(f"\nCompleted E4 run for {args.protocol} in {time.time() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
