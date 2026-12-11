"""Run Stage 2 stylometry, protocol-alignment, ablation, and fusion experiments."""

import argparse
import gc
import json
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, Normalizer, StandardScaler
from scipy.sparse import hstack, csr_matrix

from .classical_features import transform as transform_anna62
from .comparison import compare_predictions
from .ensemble import blend_predictions
from .evaluation import evaluate_predictions, prediction_frame, probability_columns
from .protocol import load_data, load_protocol
from .stylometry import FEATURE_GROUPS, GROUP_NAMES, transform_stylometry

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.metrics")


def build_catboost(thread_count=4):
    from catboost import CatBoostClassifier
    return CatBoostClassifier(
        iterations=500,
        depth=5,
        learning_rate=0.05,
        loss_function="MultiClass",
        random_seed=42,
        verbose=False,
        allow_writing_files=False,
        thread_count=thread_count,
    )


def build_tfidf_vectorizer():
    return FeatureUnion([
        ("word", TfidfVectorizer(
            analyzer="word", ngram_range=(1, 2), min_df=2, lowercase=False, sublinear_tf=True,
        )),
        ("char", TfidfVectorizer(
            analyzer="char", ngram_range=(2, 5), min_df=2, lowercase=False, sublinear_tf=True,
        )),
    ])


def aligned_proba(model, X, labels):
    classes = list(model.classes_)
    return model.predict_proba(X)[:, [classes.index(label) for label in labels]]


def read_oof(path):
    return pd.read_csv(
        path,
        dtype={"id": str, "protocol_id": str, "y_true": str, "y_pred": str},
        keep_default_na=False,
    )


def save_oof_and_metrics(data, oof_df, protocol, dest, extra_meta=None):
    dest.mkdir(parents=True, exist_ok=True)
    report = evaluate_predictions(data, oof_df, protocol, bootstrap_resamples=1000, bootstrap_seed=42)
    report["mean_fold_balanced_accuracy"] = float(
        np.mean([row["balanced_accuracy"] for row in report["per_fold"]])
    )
    if extra_meta:
        report["meta"] = extra_meta
    oof_df.to_csv(dest / "oof.csv", index=False)
    (dest / "metrics.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    return report


def select_blend_weight(val_p1, val_p2, y_val, labels):
    labels_arr = np.asarray(labels)
    def score(a):
        p = a * val_p1 + (1.0 - a) * val_p2
        return balanced_accuracy_score(y_val, labels_arr[p.argmax(axis=1)])
    best_a = max(np.linspace(0.0, 1.0, 21), key=lambda a: (score(a), -abs(a - 0.5)))
    return float(best_a), float(score(best_a))


def run_catboost_cv(data, X_all, cols, protocol, thread_count=4, return_val=False):
    """5-fold CatBoost on precomputed per-text features."""
    labels = protocol.labels
    parts = []
    val_by_fold = {}
    for fold in range(protocol.n_splits):
        split = protocol.split(data, fold)
        X_tr = X_all.loc[split.train.index, cols]
        X_va = X_all.loc[split.valid.index, cols]
        X_te = X_all.loc[split.test.index, cols]
        X_full = X_all.loc[split.train_full.index, cols]

        if return_val:
            m_inner = build_catboost(thread_count=thread_count)
            m_inner.fit(X_tr, split.train["model"])
            val_by_fold[fold] = aligned_proba(m_inner, X_va, labels)
            del m_inner

        m_full = build_catboost(thread_count=thread_count)
        m_full.fit(X_full, split.train_full["model"])
        test_p = aligned_proba(m_full, X_te, labels)
        del m_full
        gc.collect()
        parts.append(prediction_frame(split.test, test_p, labels, fold=fold, protocol=protocol))
    oof = pd.concat(parts, ignore_index=True)
    return (oof, val_by_fold) if return_val else oof


def run_style_logreg_cv(data, X_all, cols, protocol):
    labels = protocol.labels
    labels_arr = np.asarray(labels)
    parts = []
    selection = []
    for fold in range(protocol.n_splits):
        split = protocol.split(data, fold)
        X_tr = X_all.loc[split.train.index, cols].to_numpy()
        X_va = X_all.loc[split.valid.index, cols].to_numpy()
        X_te = X_all.loc[split.test.index, cols].to_numpy()
        X_full = X_all.loc[split.train_full.index, cols].to_numpy()

        scaler_in = StandardScaler().fit(X_tr)
        X_tr_s, X_va_s = scaler_in.transform(X_tr), scaler_in.transform(X_va)
        cands = []
        for C in (0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0):
            clf = LogisticRegression(C=C, max_iter=2000, random_state=42).fit(X_tr_s, split.train["model"])
            p = aligned_proba(clf, X_va_s, labels)
            sc = balanced_accuracy_score(split.valid["model"], labels_arr[p.argmax(axis=1)])
            cands.append((sc, C))
        best_sc, best_C = max(cands, key=lambda x: (x[0], -x[1]))

        scaler_full = StandardScaler().fit(X_full)
        clf = LogisticRegression(C=best_C, max_iter=2000, random_state=42).fit(
            scaler_full.transform(X_full), split.train_full["model"]
        )
        test_p = aligned_proba(clf, scaler_full.transform(X_te), labels)
        parts.append(prediction_frame(split.test, test_p, labels, fold=fold, protocol=protocol))
        selection.append({"fold": fold, "C": best_C, "inner_ba": float(best_sc)})
    return pd.concat(parts, ignore_index=True), selection


def run_tfidf_tuned_cv(data, protocol):
    labels = protocol.labels
    labels_arr = np.asarray(labels)
    parts = []
    val_by_fold = {}
    selection = []
    for fold in range(protocol.n_splits):
        split = protocol.split(data, fold)
        vec_in = build_tfidf_vectorizer()
        X_tr = vec_in.fit_transform(split.train["text"])
        X_va = vec_in.transform(split.valid["text"])
        cands = []
        for C in (0.1, 1, 5, 10, 50):
            clf = LogisticRegression(C=C, max_iter=1000, random_state=42).fit(X_tr, split.train["model"])
            p = aligned_proba(clf, X_va, labels)
            sc = balanced_accuracy_score(split.valid["model"], labels_arr[p.argmax(axis=1)])
            cands.append((sc, C, p))
        best_sc, best_C, best_val_p = max(cands, key=lambda x: (x[0], -x[1]))
        val_by_fold[fold] = best_val_p

        vec_full = build_tfidf_vectorizer()
        X_full = vec_full.fit_transform(split.train_full["text"])
        X_te = vec_full.transform(split.test["text"])
        clf = LogisticRegression(C=best_C, max_iter=1000, random_state=42).fit(X_full, split.train_full["model"])
        test_p = aligned_proba(clf, X_te, labels)
        del vec_in, vec_full, clf
        gc.collect()
        parts.append(prediction_frame(split.test, test_p, labels, fold=fold, protocol=protocol))
        selection.append({"fold": fold, "C": best_C, "inner_ba": float(best_sc)})
    return pd.concat(parts, ignore_index=True), val_by_fold, selection


def run_early_fusion_cv(data, X_vova, protocol):
    """Concatenate L2-normalized scaled stylometry with word+char TF-IDF inside LogReg."""
    labels = protocol.labels
    labels_arr = np.asarray(labels)
    cols = list(X_vova.columns)
    parts = []
    selection = []
    for fold in range(protocol.n_splits):
        split = protocol.split(data, fold)
        vec_in = build_tfidf_vectorizer()
        Xt_tr = vec_in.fit_transform(split.train["text"])
        Xt_va = vec_in.transform(split.valid["text"])

        sp_in = Pipeline([("scale", StandardScaler()), ("norm", Normalizer(norm="l2"))])
        Xs_tr = csr_matrix(sp_in.fit_transform(X_vova.loc[split.train.index, cols].to_numpy()))
        Xs_va = csr_matrix(sp_in.transform(X_vova.loc[split.valid.index, cols].to_numpy()))

        X_tr = hstack([Xt_tr, Xs_tr], format="csr")
        X_va = hstack([Xt_va, Xs_va], format="csr")
        cands = []
        for C in (0.1, 1, 5, 10, 50):
            clf = LogisticRegression(C=C, max_iter=1000, random_state=42).fit(X_tr, split.train["model"])
            p = aligned_proba(clf, X_va, labels)
            sc = balanced_accuracy_score(split.valid["model"], labels_arr[p.argmax(axis=1)])
            cands.append((sc, C))
        best_sc, best_C = max(cands, key=lambda x: (x[0], -x[1]))

        vec_full = build_tfidf_vectorizer()
        Xt_full = vec_full.fit_transform(split.train_full["text"])
        Xt_te = vec_full.transform(split.test["text"])
        sp_full = Pipeline([("scale", StandardScaler()), ("norm", Normalizer(norm="l2"))])
        Xs_full = csr_matrix(sp_full.fit_transform(X_vova.loc[split.train_full.index, cols].to_numpy()))
        Xs_te = csr_matrix(sp_full.transform(X_vova.loc[split.test.index, cols].to_numpy()))

        X_full = hstack([Xt_full, Xs_full], format="csr")
        X_te = hstack([Xt_te, Xs_te], format="csr")
        clf = LogisticRegression(C=best_C, max_iter=1000, random_state=42).fit(X_full, split.train_full["model"])
        test_p = aligned_proba(clf, X_te, labels)
        del vec_in, vec_full, clf
        gc.collect()
        parts.append(prediction_frame(split.test, test_p, labels, fold=fold, protocol=protocol))
        selection.append({"fold": fold, "C": best_C, "inner_ba": float(best_sc)})
    return pd.concat(parts, ignore_index=True), selection


def build_late_fusion_oof(data, oof1, oof2, val1_by_fold, val2_by_fold, protocol):
    labels = protocol.labels
    pcols = probability_columns(labels)
    s1 = oof1.set_index("id")
    s2 = oof2.set_index("id")
    parts = []
    selection = []
    for fold in range(protocol.n_splits):
        split = protocol.split(data, fold)
        alpha, inner_sc = select_blend_weight(val1_by_fold[fold], val2_by_fold[fold], split.valid["model"], labels)
        p1 = s1.loc[split.test["id"], pcols].to_numpy()
        p2 = s2.loc[split.test["id"], pcols].to_numpy()
        blended = alpha * p1 + (1.0 - alpha) * p2
        parts.append(prediction_frame(split.test, blended, labels, fold=fold, protocol=protocol))
        selection.append({"fold": fold, "weight_first": alpha, "inner_ba": inner_sc})
    return pd.concat(parts, ignore_index=True), selection


def run_nested_outer_blend(data, oof1, oof2, protocol):
    """Select 1 scalar weight per outer fold using only the OTHER 4 outer folds (no test-fold label access)."""
    labels = protocol.labels
    labels_arr = np.asarray(labels)
    pcols = probability_columns(labels)
    d = data.sort_values("id").reset_index(drop=True)
    folds = d["prompt_id"].map(protocol.fold_by_prompt).to_numpy()
    p1_all = oof1.set_index("id").loc[d["id"], pcols].to_numpy()
    p2_all = oof2.set_index("id").loc[d["id"], pcols].to_numpy()
    y_all = d["model"].to_numpy()

    parts = []
    selection = []
    for fold in range(protocol.n_splits):
        tr_mask = folds != fold
        te_mask = folds == fold
        alpha, tr_sc = select_blend_weight(p1_all[tr_mask], p2_all[tr_mask], y_all[tr_mask], labels)
        blended = alpha * p1_all[te_mask] + (1.0 - alpha) * p2_all[te_mask]
        parts.append(prediction_frame(d.loc[te_mask], blended, labels, fold=fold, protocol=protocol))
        selection.append({"fold": fold, "weight_first": alpha, "other_folds_ba": tr_sc})
    return pd.concat(parts, ignore_index=True), selection


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=Path("protocol/anna-groupkfold"))
    parser.add_argument("--output", type=Path, default=Path("results/stylometry-anna-groupkfold"))
    parser.add_argument("--pasha-results", type=Path, default=Path("results"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    t_start = time.time()
    data = load_data(args.data)
    protocol = load_protocol(args.protocol)
    protocol.validate_frame(data)
    args.output.mkdir(parents=True, exist_ok=True)

    print(f"Protocol {protocol.protocol_id}: {len(data)} rows, {len(protocol.labels)} classes", flush=True)
    print("Extracting Anna-62 and Vova-188 features...", flush=True)
    X_anna = transform_anna62(data["text"]).set_axis(data.index, axis=0)
    X_vova = transform_stylometry(data["text"]).set_axis(data.index, axis=0)

    reports = {}
    oofs = {}

    def record(name, oof_df, meta=None):
        rep = save_oof_and_metrics(data, oof_df, protocol, args.output / name, extra_meta=meta)
        reports[name] = rep
        oofs[name] = oof_df
        ci = rep["group_bootstrap_95ci"]["balanced_accuracy"]
        print(
            f"  [DONE] {name:34s} | BA={rep['balanced_accuracy']:.4f} "
            f"[{ci[0]:.4f}, {ci[1]:.4f}] | F1={rep['macro_f1']:.4f}",
            flush=True,
        )

    # 1. Anna baselines on protocol/anna-groupkfold
    print("\n--- 1. Anna baselines on protocol/anna-groupkfold ---", flush=True)
    oof_len = run_catboost_cv(data, X_anna, ["n_chars", "n_words"], protocol, thread_count=args.threads)
    record("length", oof_len, {"features": ["n_chars", "n_words"], "classifier": "CatBoost"})

    oof_anna, val_anna = run_catboost_cv(
        data, X_anna, list(X_anna.columns), protocol, thread_count=args.threads, return_val=True
    )
    record("style_anna62", oof_anna, {"n_features": len(X_anna.columns), "classifier": "CatBoost"})

    oof_tfidf, val_tfidf, sel_tfidf = run_tfidf_tuned_cv(data, protocol)
    record("tfidf_tuned", oof_tfidf, {"selection": sel_tfidf})

    oof_ens_anna, sel_ens_anna = build_late_fusion_oof(data, oof_tfidf, oof_anna, val_tfidf, val_anna, protocol)
    record("ensemble_anna", oof_ens_anna, {"components": ["tfidf_tuned", "style_anna62"], "selection": sel_ens_anna})

    # 2. Vova extended stylometry (CatBoost + LogReg)
    print("\n--- 2. Vova extended stylometry (188 features, 5 groups) ---", flush=True)
    oof_vova_cb, val_vova_cb = run_catboost_cv(
        data, X_vova, list(X_vova.columns), protocol, thread_count=args.threads, return_val=True
    )
    record("style_vova_catboost", oof_vova_cb, {"n_features": len(X_vova.columns), "groups": list(GROUP_NAMES), "classifier": "CatBoost"})

    oof_vova_lr, sel_vova_lr = run_style_logreg_cv(data, X_vova, list(X_vova.columns), protocol)
    record("style_vova_logreg", oof_vova_lr, {"n_features": len(X_vova.columns), "classifier": "StandardScaler+LogReg", "selection": sel_vova_lr})

    # 3. Fusion with TF-IDF (early & late)
    print("\n--- 3. TF-IDF + style_vova fusion (early & late) ---", flush=True)
    oof_early, sel_early = run_early_fusion_cv(data, X_vova, protocol)
    record("early_fusion_tfidf_style_vova", oof_early, {"classifier": "FeatureUnion(TFIDF, L2(Scaler(style_vova)))+LogReg", "selection": sel_early})

    oof_late_vova, sel_late_vova = build_late_fusion_oof(data, oof_tfidf, oof_vova_cb, val_tfidf, val_vova_cb, protocol)
    record("late_fusion_tfidf_style_vova", oof_late_vova, {"components": ["tfidf_tuned", "style_vova_catboost"], "selection": sel_late_vova})

    # 4. Group ablations (only-group & leave-one-group-out)
    print("\n--- 4. Stylometry feature-group ablations ---", flush=True)
    for group in GROUP_NAMES:
        cols_only = list(FEATURE_GROUPS[group])
        oof_only = run_catboost_cv(data, X_vova, cols_only, protocol, thread_count=args.threads)
        record(f"ablation_only_{group}", oof_only, {"ablation": "only", "group": group, "n_features": len(cols_only)})

    for group in GROUP_NAMES:
        cols_drop = [c for g in GROUP_NAMES if g != group for c in FEATURE_GROUPS[g]]
        oof_drop = run_catboost_cv(data, X_vova, cols_drop, protocol, thread_count=args.threads)
        record(f"ablation_drop_{group}", oof_drop, {"ablation": "drop", "group": group, "n_features": len(cols_drop)})

    # 5. Interaction with Pasha's calibrated-encoder (strictly zero outer-test leakage)
    print("\n--- 5. Pre-declared & nested-outer blends with Pasha's calibrated-encoder ---", flush=True)
    pasha_enc_path = args.pasha_results / "calibrated-encoder" / "oof.csv"
    pasha_tfidf_path = args.pasha_results / "tfidf-c50" / "oof.csv"
    if pasha_enc_path.exists():
        oof_enc = read_oof(pasha_enc_path)
        oofs["calibrated_encoder"] = oof_enc
        for name, weights, second_name in (
            ("blend_encoder_50_50_late_vova", [0.5, 0.5], "late_fusion_tfidf_style_vova"),
            ("blend_encoder_60_40_late_vova", [0.6, 0.4], "late_fusion_tfidf_style_vova"),
            ("blend_encoder_70_30_style_vova", [0.7, 0.3], "style_vova_catboost"),
        ):
            blended = blend_predictions(data, [oof_enc, oofs[second_name]], protocol, weights=weights)
            record(name, blended, {"method": "predeclared_fixed_blend", "components": ["calibrated-encoder", second_name], "weights": weights})

        oof_nested, sel_nested = run_nested_outer_blend(data, oof_enc, oof_late_vova, protocol)
        record(
            "blend_encoder_nested_late_vova",
            oof_nested,
            {"method": "nested_outer_fold_scalar_weight_diagnostic", "components": ["calibrated-encoder", "late_fusion_tfidf_style_vova"], "selection": sel_nested},
        )
    if pasha_tfidf_path.exists():
        oofs["tfidf_c50"] = read_oof(pasha_tfidf_path)

    # 6. Paired prompt-group bootstrap comparisons (10,000 resamples, seed 42)
    print("\n--- 6. Paired prompt-bootstrap comparisons (10,000 resamples) ---", flush=True)
    pairs = [
        ("length", "style_anna62"),
        ("style_anna62", "style_vova_catboost"),
        ("style_vova_logreg", "style_vova_catboost"),
        ("tfidf_tuned", "early_fusion_tfidf_style_vova"),
        ("tfidf_tuned", "late_fusion_tfidf_style_vova"),
        ("ensemble_anna", "late_fusion_tfidf_style_vova"),
    ]
    if "calibrated_encoder" in oofs:
        pairs += [
            ("ensemble_anna", "calibrated_encoder"),
            ("late_fusion_tfidf_style_vova", "calibrated_encoder"),
            ("calibrated_encoder", "blend_encoder_50_50_late_vova"),
            ("calibrated_encoder", "blend_encoder_60_40_late_vova"),
            ("calibrated_encoder", "blend_encoder_70_30_style_vova"),
            ("calibrated_encoder", "blend_encoder_nested_late_vova"),
        ]
    comparisons = {}
    for base, cand in pairs:
        res = compare_predictions(data, oofs[base], oofs[cand], protocol, resamples=10000, seed=42)
        key = f"{cand}__vs__{base}"
        comparisons[key] = {
            "baseline": base,
            "candidate": cand,
            "baseline_ba": res["models"]["baseline"]["balanced_accuracy"],
            "candidate_ba": res["models"]["candidate"]["balanced_accuracy"],
            "delta_ba_pp": 100.0 * res["pooled_ba_difference"],
            "ci95_pp": [100.0 * x for x in res["paired_prompt_bootstrap"]["pooled_ba_difference_95ci"]],
        }
        ci = comparisons[key]["ci95_pp"]
        print(f"  {cand:32s} vs {base:28s}: {comparisons[key]['delta_ba_pp']:+6.2f} pp [{ci[0]:+6.2f}, {ci[1]:+6.2f}]", flush=True)
    (args.output / "comparisons.json").write_text(json.dumps(comparisons, indent=2, ensure_ascii=False) + "\n")

    # 7. Master summary CSV (including Pasha's committed models on the same protocol)
    summary_rows = []
    for pasha_name in (
        "tfidf-c50",
        "roberta-base-refit",
        "roberta-base-discriminative",
        "roberta-recipe-ensemble",
        "calibrated-encoder",
    ):
        mpath = args.pasha_results / pasha_name / "metrics.json"
        if mpath.exists():
            rep = json.loads(mpath.read_text())
            ci = rep["group_bootstrap_95ci"]["balanced_accuracy"]
            summary_rows.append({
                "model": pasha_name,
                "source": "pasha_branch",
                "balanced_accuracy": rep["balanced_accuracy"],
                "macro_f1": rep["macro_f1"],
                "ba_ci_low": ci[0],
                "ba_ci_high": ci[1],
            })
    for name, rep in reports.items():
        ci = rep["group_bootstrap_95ci"]["balanced_accuracy"]
        summary_rows.append({
            "model": name,
            "source": "vova_stage2",
            "balanced_accuracy": rep["balanced_accuracy"],
            "macro_f1": rep["macro_f1"],
            "ba_ci_low": ci[0],
            "ba_ci_high": ci[1],
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(args.output / "summary.csv", index=False)
    print(f"\nFinished Stage 2 in {time.time() - t_start:.1f}s. Saved summary to {args.output / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    main()
