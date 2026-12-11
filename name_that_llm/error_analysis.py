"""Stage 3: Stylometry interpretability (TreeSHAP, permutation, lab vs within-family)
and cross-model error analysis (provider-blocked confusion, within-provider enrichment,
complementarity across Style, TF-IDF, and Calibrated RoBERTa).
"""

import argparse
import gc
import json
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score

from .evaluation import probability_columns
from .protocol import load_data, load_protocol
from .stylometry import FEATURE_GROUPS, FEATURE_NAMES, FEATURE_TO_GROUP, GROUP_NAMES, transform_stylometry
from .stylometry_experiments import aligned_proba, build_catboost, read_oof

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.metrics")

PROVIDER_ORDER = ("Anthropic", "Google", "GLM", "OpenAI", "Kimi", "Qwen")
MULTI_MODEL_PROVIDERS = ("Anthropic", "Google", "GLM", "OpenAI")

MODEL_TO_PROVIDER = {
    "claude-fable-5": "Anthropic",
    "claude-opus-4-6": "Anthropic",
    "claude-opus-4-8": "Anthropic",
    "claude-opus-5": "Anthropic",
    "claude-sonnet-5": "Anthropic",
    "gemini-3.1-pro-preview": "Google",
    "gemini-3.6-flash": "Google",
    "gemini-3.7-flash": "Google",
    "gemini-3.8-flash": "Google",
    "glm-5.3": "GLM",
    "glm-5.3-flash": "GLM",
    "gpt-5.5": "OpenAI",
    "gpt-5.6-luna": "OpenAI",
    "gpt-5.6-sol": "OpenAI",
    "gpt-5.6-terra": "OpenAI",
    "gpt-6-astra": "OpenAI",
    "kimi-k3": "Kimi",
    "qwen3.8-max": "Qwen",
}

PROVIDER_BLOCKED_LABELS = tuple(
    label
    for prov in PROVIDER_ORDER
    for label in sorted(m for m, p in MODEL_TO_PROVIDER.items() if p == prov)
)

PROVIDER_COUNTS = {
    prov: sum(1 for p in MODEL_TO_PROVIDER.values() if p == prov)
    for prov in PROVIDER_ORDER
}


def provider_of(label):
    if label not in MODEL_TO_PROVIDER:
        raise ValueError(f"Unknown model label: {label}")
    return MODEL_TO_PROVIDER[label]


def compute_provider_error_stats(y_true, y_pred, probs, labels):
    """Compute provider-level metrics (induced & marginalized) and within-provider error enrichment."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    probs = np.asarray(probs, dtype=float)
    labels = tuple(labels)
    n_classes = len(labels)

    prov_true = np.asarray([provider_of(m) for m in y_true])
    prov_pred_induced = np.asarray([provider_of(m) for m in y_pred])

    # Marginalized provider probabilities: sum p(m) for m in provider P
    prov_probs = np.zeros((len(y_true), len(PROVIDER_ORDER)), dtype=float)
    for j, prov in enumerate(PROVIDER_ORDER):
        idx = [i for i, lbl in enumerate(labels) if provider_of(lbl) == prov]
        prov_probs[:, j] = probs[:, idx].sum(axis=1)
    prov_pred_marg = np.asarray(PROVIDER_ORDER)[prov_probs.argmax(axis=1)]

    induced_ba = float(balanced_accuracy_score(prov_true, prov_pred_induced))
    induced_f1 = float(f1_score(prov_true, prov_pred_induced, labels=list(PROVIDER_ORDER), average="macro", zero_division=0))
    marg_ba = float(balanced_accuracy_score(prov_true, prov_pred_marg))
    marg_f1 = float(f1_score(prov_true, prov_pred_marg, labels=list(PROVIDER_ORDER), average="macro", zero_division=0))

    # Within-provider vs cross-provider errors
    wrong = y_true != y_pred
    within_wrong = wrong & (prov_true == prov_pred_induced)
    overall_n_errors = int(wrong.sum())
    overall_within = int(within_wrong.sum())
    overall_within_rate = float(overall_within / overall_n_errors) if overall_n_errors else 0.0
    # Exact random-error chance across all 18 classes weighted by each class's error count
    chance_per_err = np.asarray([(PROVIDER_COUNTS[provider_of(m)] - 1) / (n_classes - 1) for m in y_true[wrong]])
    overall_chance_weighted = float(chance_per_err.mean()) if overall_n_errors else 0.0
    uniform_chance_18 = float(np.mean([(PROVIDER_COUNTS[provider_of(m)] - 1) / (n_classes - 1) for m in labels]))

    # Multi-model providers only (16 models)
    multi_mask = np.isin(prov_true, list(MULTI_MODEL_PROVIDERS))
    multi_wrong = wrong & multi_mask
    multi_within = within_wrong & multi_mask
    multi_n_err = int(multi_wrong.sum())
    multi_within_rate = float(multi_within.sum() / multi_n_err) if multi_n_err else 0.0
    multi_chance = float(
        np.mean([(PROVIDER_COUNTS[provider_of(m)] - 1) / (n_classes - 1) for m in y_true[multi_wrong]])
    ) if multi_n_err else 0.0

    per_provider = {}
    for prov in PROVIDER_ORDER:
        pmask = prov_true == prov
        p_wrong = wrong & pmask
        p_within = within_wrong & pmask
        n_err = int(p_wrong.sum())
        n_win = int(p_within.sum())
        k = PROVIDER_COUNTS[prov]
        chance = (k - 1) / (n_classes - 1)
        obs = float(n_win / n_err) if n_err else 0.0
        n_rows_p = int(pmask.sum())
        per_provider[prov] = {
            "n_models": k,
            "n_rows": n_rows_p,
            "model_accuracy": float((~wrong & pmask).sum() / n_rows_p) if n_rows_p else 0.0,
            "provider_recall_induced": float((prov_pred_induced[pmask] == prov).mean()) if n_rows_p else 0.0,
            "provider_recall_marginalized": float((prov_pred_marg[pmask] == prov).mean()) if n_rows_p else 0.0,
            "n_errors": n_err,
            "n_within_provider_errors": n_win,
            "n_cross_provider_errors": n_err - n_win,
            "within_provider_error_rate": obs,
            "chance_within_rate": float(chance),
            "enrichment_ratio": float(obs / chance) if chance > 0 else None,
        }

    # Top confusion pairs
    cm = confusion_matrix(y_true, y_pred, labels=list(PROVIDER_BLOCKED_LABELS))
    pairs = []
    for i, t_lbl in enumerate(PROVIDER_BLOCKED_LABELS):
        for j, p_lbl in enumerate(PROVIDER_BLOCKED_LABELS):
            if i != j and cm[i, j] > 0:
                pairs.append({
                    "true": t_lbl,
                    "pred": p_lbl,
                    "count": int(cm[i, j]),
                    "same_provider": provider_of(t_lbl) == provider_of(p_lbl),
                    "true_provider": provider_of(t_lbl),
                    "pred_provider": provider_of(p_lbl),
                })
    pairs.sort(key=lambda r: (-r["count"], r["true"], r["pred"]))

    return {
        "model_balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "model_macro_f1": float(f1_score(y_true, y_pred, labels=list(labels), average="macro", zero_division=0)),
        "provider_induced_ba": induced_ba,
        "provider_induced_macro_f1": induced_f1,
        "provider_marginalized_ba": marg_ba,
        "provider_marginalized_macro_f1": marg_f1,
        "overall_n_errors": overall_n_errors,
        "overall_within_provider_errors": overall_within,
        "overall_within_error_rate": overall_within_rate,
        "overall_chance_uniform_18": uniform_chance_18,
        "overall_chance_error_weighted": overall_chance_weighted,
        "overall_enrichment_ratio": float(overall_within_rate / overall_chance_weighted) if overall_chance_weighted > 0 else None,
        "multi_model_providers_within_rate": multi_within_rate,
        "multi_model_providers_chance_rate": multi_chance,
        "multi_model_providers_enrichment": float(multi_within_rate / multi_chance) if multi_chance > 0 else None,
        "per_provider": per_provider,
        "confusion_matrix_provider_blocked": {
            "labels": list(PROVIDER_BLOCKED_LABELS),
            "counts": cm.tolist(),
        },
        "top_confusion_pairs": pairs[:25],
    }


def run_interpretability(data, X_vova, protocol, thread_count=4):
    """5-fold CatBoost interpretability: PredictionValuesChange, Permutation (single & group), TreeSHAP."""
    from catboost import Pool

    labels = protocol.labels
    labels_arr = np.asarray(labels)
    cols = list(FEATURE_NAMES)
    n_feat = len(cols)
    n_classes = len(labels)

    pvc_folds = np.zeros((protocol.n_splits, n_feat), dtype=float)
    perm_single_folds = np.zeros((protocol.n_splits, n_feat), dtype=float)
    perm_group_folds = {g: np.zeros(protocol.n_splits, dtype=float) for g in GROUP_NAMES}

    # Store OOF SHAP values aligned with sorted data index
    shap_oof = np.zeros((len(data), n_classes, n_feat), dtype=np.float32)

    for fold in range(protocol.n_splits):
        t0 = time.time()
        split = protocol.split(data, fold)
        X_full = X_vova.loc[split.train_full.index, cols]
        y_full = split.train_full["model"]
        X_te = X_vova.loc[split.test.index, cols]
        y_te = split.test["model"].to_numpy()

        model = build_catboost(thread_count=thread_count)
        model.fit(X_full, y_full)
        pvc_folds[fold] = model.get_feature_importance(type="PredictionValuesChange")

        # Baseline BA on held-out outer fold
        base_p = aligned_proba(model, X_te, labels)
        base_ba = balanced_accuracy_score(y_te, labels_arr[base_p.argmax(axis=1)])

        # TreeSHAP on held-out outer fold: shape (n_test, n_classes, n_feat + 1)
        te_pool = Pool(X_te)
        raw_shap = model.get_feature_importance(te_pool, type="ShapValues")
        model_classes = list(model.classes_)
        reorder = [model_classes.index(lbl) for lbl in labels]
        shap_oof[split.test.index.to_numpy()] = raw_shap[:, reorder, :-1].astype(np.float32)

        # Group-level permutation importance (10 repeats on held-out outer fold)
        rng = np.random.default_rng(42 + fold)
        X_te_arr = X_te.to_numpy()
        col_idx = {c: i for i, c in enumerate(cols)}
        for group in GROUP_NAMES:
            g_indices = [col_idx[c] for c in FEATURE_GROUPS[group]]
            drops = []
            for _ in range(10):
                X_perm = X_te_arr.copy()
                perm = rng.permutation(len(X_te_arr))
                X_perm[:, g_indices] = X_te_arr[perm][:, g_indices]
                p_perm = aligned_proba(model, X_perm, labels)
                ba_perm = balanced_accuracy_score(y_te, labels_arr[p_perm.argmax(axis=1)])
                drops.append(base_ba - ba_perm)
            perm_group_folds[group][fold] = float(np.mean(drops))

        # Single-feature permutation importance (5 repeats on top 60 candidate features by PVC+SHAP,
        # plus all non-function features so every structural/typography/lexical/length feature is measured)
        fold_shap_abs = np.abs(raw_shap[:, reorder, :-1]).mean(axis=(0, 1))
        top_cand = set(np.argsort(-fold_shap_abs)[:60].tolist()) | set(np.argsort(-pvc_folds[fold])[:60].tolist())
        non_func = {i for i, c in enumerate(cols) if FEATURE_TO_GROUP[c] != "function_discourse"}
        eval_indices = sorted(top_cand | non_func)
        for idx in eval_indices:
            drops = []
            for _ in range(5):
                X_perm = X_te_arr.copy()
                X_perm[:, idx] = X_te_arr[rng.permutation(len(X_te_arr)), idx]
                p_perm = aligned_proba(model, X_perm, labels)
                ba_perm = balanced_accuracy_score(y_te, labels_arr[p_perm.argmax(axis=1)])
                drops.append(base_ba - ba_perm)
            perm_single_folds[fold, idx] = float(np.mean(drops))

        del model, raw_shap
        gc.collect()
        print(f"  Interpretability fold {fold} done in {time.time() - t0:.1f}s (base BA={base_ba:.4f})", flush=True)

    # Aggregate global feature importance
    shap_abs_global = np.abs(shap_oof).mean(axis=(0, 1))  # (n_feat,)
    shap_abs_per_class = np.abs(shap_oof).mean(axis=0)    # (n_classes, n_feat)

    feat_rows = []
    for i, name in enumerate(cols):
        feat_rows.append({
            "feature": name,
            "group": FEATURE_TO_GROUP[name],
            "shap_mean_abs": float(shap_abs_global[i]),
            "catboost_pvc_mean": float(pvc_folds[:, i].mean()),
            "catboost_pvc_std": float(pvc_folds[:, i].std()),
            "perm_ba_drop_pp_mean": float(100.0 * perm_single_folds[:, i].mean()),
            "perm_ba_drop_pp_std": float(100.0 * perm_single_folds[:, i].std()),
        })
    feat_df = pd.DataFrame(feat_rows).sort_values("shap_mean_abs", ascending=False).reset_index(drop=True)

    # Group-level importance summary
    total_shap = float(shap_abs_global.sum())
    group_rows = []
    for group in GROUP_NAMES:
        g_idx = [cols.index(c) for c in FEATURE_GROUPS[group]]
        g_shap = float(shap_abs_global[g_idx].sum())
        group_rows.append({
            "group": group,
            "n_features": len(g_idx),
            "shap_sum": g_shap,
            "shap_share_pct": float(100.0 * g_shap / total_shap) if total_shap > 0 else 0.0,
            "catboost_pvc_sum": float(pvc_folds[:, g_idx].mean(axis=0).sum()),
            "group_perm_ba_drop_pp_mean": float(100.0 * perm_group_folds[group].mean()),
            "group_perm_ba_drop_pp_std": float(100.0 * perm_group_folds[group].std()),
        })
    group_df = pd.DataFrame(group_rows).sort_values("shap_share_pct", ascending=False).reset_index(drop=True)

    # Per-class top SHAP drivers (with signed direction: corr between feature value and SHAP)
    X_arr = X_vova[cols].to_numpy()
    per_class_drivers = {}
    for c_idx, lbl in enumerate(labels):
        order = np.argsort(-shap_abs_per_class[c_idx])[:8]
        drivers = []
        for fi in order:
            sv = shap_oof[:, c_idx, fi]
            xv = X_arr[:, fi]
            corr = float(np.corrcoef(xv, sv)[0, 1]) if np.std(xv) > 1e-12 and np.std(sv) > 1e-12 else 0.0
            drivers.append({
                "feature": cols[fi],
                "group": FEATURE_TO_GROUP[cols[fi]],
                "mean_abs_shap": float(shap_abs_per_class[c_idx, fi]),
                "direction": "high -> more likely" if corr >= 0 else "low -> more likely",
                "corr_value_shap": round(corr, 3),
            })
        per_class_drivers[lbl] = drivers

    return feat_df, group_df, per_class_drivers


def run_lab_vs_within_family(data, X_vova, protocol, thread_count=4):
    """Compare stylometry accuracy and feature-group TreeSHAP shares for:
    - Lab-level classification (6 providers)
    - Within-family classification inside Anthropic (5), OpenAI (5), Google (4), GLM (2).
    """
    from catboost import Pool

    cols = list(FEATURE_NAMES)
    tasks = [("Lab-level (6 providers)", data.index, data["model"].map(provider_of), list(PROVIDER_ORDER))]
    for prov in MULTI_MODEL_PROVIDERS:
        mask = data["model"].map(provider_of) == prov
        sub_labels = sorted(data.loc[mask, "model"].unique())
        tasks.append((f"Within {prov} ({len(sub_labels)} models)", data.index[mask], data.loc[mask, "model"], sub_labels))

    results = {}
    for task_name, idx_subset, y_series, task_labels in tasks:
        t0 = time.time()
        sub_df = data.loc[idx_subset].copy()
        sub_df["target"] = y_series.to_numpy()
        y_true_all, y_pred_all = [], []
        shap_abs_accum = np.zeros(len(cols), dtype=float)
        n_total = 0

        for fold in range(protocol.n_splits):
            is_test = sub_df["prompt_id"].map(protocol.fold_by_prompt).eq(fold)
            tr_df = sub_df.loc[~is_test]
            te_df = sub_df.loc[is_test]
            X_tr = X_vova.loc[tr_df.index, cols]
            X_te = X_vova.loc[te_df.index, cols]

            model = build_catboost(thread_count=thread_count)
            model.fit(X_tr, tr_df["target"])
            preds = model.predict(X_te).ravel()
            y_true_all.extend(te_df["target"].tolist())
            y_pred_all.extend(preds.tolist())

            raw_shap = model.get_feature_importance(Pool(X_te), type="ShapValues")
            if raw_shap.ndim == 2:
                # Binary classification (GLM: 2 models) -> shape (n_test, n_feat + 1)
                shap_abs_accum += np.abs(raw_shap[:, :-1]).sum(axis=0)
            else:
                # MultiClass -> shape (n_test, n_classes, n_feat + 1)
                shap_abs_accum += np.abs(raw_shap[:, :, :-1]).mean(axis=1).sum(axis=0)
            n_total += len(te_df)
            del model, raw_shap
            gc.collect()

        ba = float(balanced_accuracy_score(y_true_all, y_pred_all))
        mf1 = float(f1_score(y_true_all, y_pred_all, labels=task_labels, average="macro", zero_division=0))
        shap_mean = shap_abs_accum / max(n_total, 1)
        total_s = float(shap_mean.sum())
        group_shares = {}
        for g in GROUP_NAMES:
            g_idx = [cols.index(c) for c in FEATURE_GROUPS[g]]
            group_shares[g] = float(100.0 * shap_mean[g_idx].sum() / total_s) if total_s > 0 else 0.0
        top_feats = [
            {"feature": cols[i], "group": FEATURE_TO_GROUP[cols[i]], "shap": float(shap_mean[i])}
            for i in np.argsort(-shap_mean)[:12]
        ]
        results[task_name] = {
            "n_rows": len(sub_df),
            "n_classes": len(task_labels),
            "chance_ba": float(1.0 / len(task_labels)),
            "balanced_accuracy": ba,
            "macro_f1": mf1,
            "ba_over_chance_ratio": float(ba * len(task_labels)),
            "group_shap_share_pct": group_shares,
            "top_features": top_feats,
        }
        print(
            f"  [DONE] {task_name:28s} | BA={ba:.4f} (chance={1/len(task_labels):.4f}) | F1={mf1:.4f} ({time.time() - t0:.1f}s)",
            flush=True,
        )
    return results


def compute_complementarity(data, oofs_dict):
    """Compare prediction agreement, unique wins, and oracle ceiling across approaches."""
    d = data.sort_values("id").reset_index(drop=True)
    y_true = d["model"].to_numpy()
    preds = {
        name: df.set_index("id").loc[d["id"], "y_pred"].to_numpy()
        for name, df in oofs_dict.items()
    }
    correct = {name: (p == y_true) for name, p in preds.items()}
    names = list(oofs_dict.keys())

    # Pairwise agreement matrix
    agreement = {
        a: {b: float(np.mean(preds[a] == preds[b])) for b in names}
        for a in names
    }
    error_corr = {
        a: {b: float(np.corrcoef(correct[a].astype(float), correct[b].astype(float))[0, 1]) for b in names}
        for a in names
    }

    # Core 3-way breakdown: calibrated_encoder, tfidf_tuned, style_vova_catboost
    c_enc = correct["calibrated_encoder"]
    c_tf = correct["tfidf_tuned"]
    c_st = correct["style_vova_catboost"]
    n = len(y_true)
    three_way = {
        "n_rows": n,
        "all_3_correct": int((c_enc & c_tf & c_st).sum()),
        "only_encoder_correct": int((c_enc & ~c_tf & ~c_st).sum()),
        "only_tfidf_correct": int((~c_enc & c_tf & ~c_st).sum()),
        "only_style_correct": int((~c_enc & ~c_tf & c_st).sum()),
        "enc_and_tfidf_only": int((c_enc & c_tf & ~c_st).sum()),
        "enc_and_style_only": int((c_enc & ~c_tf & c_st).sum()),
        "tfidf_and_style_only": int((~c_enc & c_tf & c_st).sum()),
        "all_3_wrong": int((~c_enc & ~c_tf & ~c_st).sum()),
        "oracle_any_of_3_accuracy": float((c_enc | c_tf | c_st).mean()),
        "oracle_any_of_3_ba": float(np.mean([
            (c_enc | c_tf | c_st)[y_true == lbl].mean() for lbl in PROVIDER_BLOCKED_LABELS
        ])),
    }

    # Per-class recall comparison across the 3 core approaches + blend
    per_class = []
    for lbl in PROVIDER_BLOCKED_LABELS:
        m = y_true == lbl
        row = {"model": lbl, "provider": provider_of(lbl), "support": int(m.sum())}
        for name in names:
            row[f"recall_{name}"] = float(correct[name][m].mean())
        row["diff_encoder_minus_style_pp"] = float(100.0 * (correct["calibrated_encoder"][m].mean() - correct["style_vova_catboost"][m].mean()))
        per_class.append(row)

    return {
        "pairwise_prediction_agreement": agreement,
        "pairwise_correctness_correlation": error_corr,
        "three_way_breakdown": three_way,
        "per_class_recall": per_class,
    }


def extract_qualitative_examples(data, X_vova, oofs_dict):
    """Select illustrative real text examples of major confusions and cross-method wins."""
    d = data.sort_values("id").reset_index(drop=True)
    idx_by_id = {row_id: i for i, row_id in enumerate(data["id"])}
    preds = {name: df.set_index("id").loc[d["id"], "y_pred"].to_numpy() for name, df in oofs_dict.items()}
    y_true = d["model"].to_numpy()

    def build_row(pos, category):
        rid = d.loc[pos, "id"]
        orig_idx = idx_by_id[rid]
        feats = X_vova.loc[orig_idx]
        text = d.loc[pos, "text"]
        return {
            "category": category,
            "id": rid,
            "prompt_id": d.loc[pos, "prompt_id"],
            "y_true": d.loc[pos, "model"],
            "true_provider": provider_of(d.loc[pos, "model"]),
            "pred_calibrated_encoder": str(preds["calibrated_encoder"][pos]),
            "pred_tfidf_tuned": str(preds["tfidf_tuned"][pos]),
            "pred_style_vova": str(preds["style_vova_catboost"][pos]),
            "text_snippet": text[:360] + ("..." if len(text) > 360 else ""),
            "key_cues": {
                "n_words": int(feats["n_words"]),
                "em_dash_rate": round(float(feats["punct_em_dash"]), 5),
                "curly_apos_share": round(float(feats["curly_apos_share"]), 3),
                "colon_rate": round(float(feats["punct_colon"]), 5),
                "semicolon_rate": round(float(feats["punct_semicolon"]), 5),
            },
        }

    examples = []
    # 1. Within-provider confusion shared by all 3 methods
    within_all_wrong = [
        i for i in range(len(d))
        if preds["calibrated_encoder"][i] != y_true[i]
        and preds["style_vova_catboost"][i] != y_true[i]
        and provider_of(preds["calibrated_encoder"][i]) == provider_of(y_true[i])
        and provider_of(preds["style_vova_catboost"][i]) == provider_of(y_true[i])
    ]
    for pos in within_all_wrong[:2]:
        examples.append(build_row(pos, "within_provider_confusion_all_wrong"))

    # 2. Cross-provider confusion shared by encoder & style
    cross_wrong = [
        i for i in range(len(d))
        if preds["calibrated_encoder"][i] != y_true[i]
        and preds["style_vova_catboost"][i] != y_true[i]
        and provider_of(preds["calibrated_encoder"][i]) != provider_of(y_true[i])
        and provider_of(preds["style_vova_catboost"][i]) != provider_of(y_true[i])
    ]
    for pos in cross_wrong[:2]:
        examples.append(build_row(pos, "cross_provider_confusion"))

    # 3. Style wins where Calibrated RoBERTa fails
    style_wins = [
        i for i in range(len(d))
        if preds["style_vova_catboost"][i] == y_true[i]
        and preds["calibrated_encoder"][i] != y_true[i]
    ]
    for pos in style_wins[:2]:
        examples.append(build_row(pos, "style_correct_encoder_wrong"))

    # 4. Calibrated RoBERTa wins where Style & TF-IDF fail
    enc_wins = [
        i for i in range(len(d))
        if preds["calibrated_encoder"][i] == y_true[i]
        and preds["style_vova_catboost"][i] != y_true[i]
        and preds["tfidf_tuned"][i] != y_true[i]
    ]
    for pos in enc_wins[:2]:
        examples.append(build_row(pos, "encoder_correct_classical_wrong"))

    return examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=Path("protocol/anna-groupkfold"))
    parser.add_argument("--stage2-dir", type=Path, default=Path("results/stylometry-anna-groupkfold"))
    parser.add_argument("--pasha-results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("results/error-analysis"))
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    t_start = time.time()
    args.output.mkdir(parents=True, exist_ok=True)
    data = load_data(args.data)
    protocol = load_protocol(args.protocol)
    protocol.validate_frame(data)
    X_vova = transform_stylometry(data["text"]).set_axis(data.index, axis=0)

    # 1. Stylometry interpretability (TreeSHAP + Permutation + PVC)
    print("--- 1. Computing 5-fold TreeSHAP & Permutation Importance ---", flush=True)
    feat_df, group_df, per_class_drivers = run_interpretability(data, X_vova, protocol, thread_count=args.threads)
    feat_df.to_csv(args.output / "feature_importance.csv", index=False)
    group_df.to_csv(args.output / "group_importance.csv", index=False)
    (args.output / "per_class_shap_drivers.json").write_text(json.dumps(per_class_drivers, indent=2) + "\n")
    print("Top 12 features by TreeSHAP:")
    print(feat_df.head(12).to_string(index=False), flush=True)
    print("\nGroup-level importance:")
    print(group_df.to_string(index=False), flush=True)

    # 2. Lab-level vs Within-family stylometry
    print("\n--- 2. Lab-level (6 providers) vs Within-family models ---", flush=True)
    lab_vs_fam = run_lab_vs_within_family(data, X_vova, protocol, thread_count=args.threads)
    (args.output / "lab_vs_within_family.json").write_text(json.dumps(lab_vs_fam, indent=2) + "\n")

    # 3. Stylometric z-score profiles per model & provider (for top 20 SHAP features)
    top20 = feat_df["feature"].head(20).tolist()
    X_z = (X_vova[top20] - X_vova[top20].mean()) / X_vova[top20].std().replace(0, 1.0)
    X_z["model"] = data["model"].to_numpy()
    X_z["provider"] = data["model"].map(provider_of).to_numpy()
    X_z.groupby("model")[top20].mean().reindex(list(PROVIDER_BLOCKED_LABELS)).to_csv(args.output / "model_profiles_zscore.csv")
    X_z.groupby("provider")[top20].mean().reindex(list(PROVIDER_ORDER)).to_csv(args.output / "provider_profiles_zscore.csv")

    # 4. Cross-model error analysis (provider-blocked confusion, within-provider enrichment)
    print("\n--- 3. Cross-model error & provider-level analysis ---", flush=True)
    oofs = {
        "style_vova_catboost": read_oof(args.stage2_dir / "style_vova_catboost" / "oof.csv"),
        "tfidf_tuned": read_oof(args.stage2_dir / "tfidf_tuned" / "oof.csv"),
        "late_fusion_tfidf_style_vova": read_oof(args.stage2_dir / "late_fusion_tfidf_style_vova" / "oof.csv"),
        "calibrated_encoder": read_oof(args.pasha_results / "calibrated-encoder" / "oof.csv"),
        "blend_encoder_50_50_late_vova": read_oof(args.stage2_dir / "blend_encoder_50_50_late_vova" / "oof.csv"),
    }
    pcols = probability_columns(protocol.labels)
    d_sorted = data.sort_values("id").reset_index(drop=True)
    error_reports = {}
    for name, df in oofs.items():
        aligned = df.set_index("id").loc[d_sorted["id"]]
        rep = compute_provider_error_stats(
            d_sorted["model"].to_numpy(),
            aligned["y_pred"].to_numpy(),
            aligned[pcols].to_numpy(),
            protocol.labels,
        )
        error_reports[name] = rep
        print(
            f"  {name:32s} | 18-cls BA={100*rep['model_balanced_accuracy']:5.2f}% | "
            f"6-prov ind={100*rep['provider_induced_ba']:5.2f}% / marg={100*rep['provider_marginalized_ba']:5.2f}% | "
            f"within-err={100*rep['overall_within_error_rate']:5.2f}% (enrich={rep['overall_enrichment_ratio']:.2f}x)",
            flush=True,
        )
    (args.output / "provider_error_analysis.json").write_text(json.dumps(error_reports, indent=2) + "\n")

    # 5. Complementarity & qualitative examples
    print("\n--- 4. Complementarity & qualitative examples ---", flush=True)
    comp = compute_complementarity(data, oofs)
    (args.output / "complementarity.json").write_text(json.dumps(comp, indent=2) + "\n")
    pd.DataFrame(comp["per_class_recall"]).to_csv(args.output / "per_class_recall_comparison.csv", index=False)
    print("3-way breakdown (Calibrated RoBERTa / TF-IDF / Style Vova):")
    print(json.dumps(comp["three_way_breakdown"], indent=2), flush=True)

    examples = extract_qualitative_examples(data, X_vova, oofs)
    (args.output / "qualitative_examples.json").write_text(json.dumps(examples, indent=2, ensure_ascii=False) + "\n")
    print(f"\nFinished Stage 3 computation in {time.time() - t_start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
