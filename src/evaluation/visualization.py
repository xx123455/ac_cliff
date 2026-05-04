import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from ..utils.helpers import ensure_dir


plt.rcParams["font.sans-serif"] = ["SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def plot_training_curves(history, save_path=None, model_name="Model"):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    train_losses = history.get("train_losses", [])
    val_losses = history.get("val_losses", [])
    epochs = range(1, len(train_losses) + 1)
    axes[0].plot(epochs, train_losses, "b-", label="Train Loss", linewidth=2)
    axes[0].plot(epochs, val_losses, "r-", label="Val Loss", linewidth=2)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title(f"{model_name} - Training & Validation Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    if len(train_losses) > 10:
        axes[1].plot(epochs[-20:], train_losses[-20:], "b-", label="Train Loss", linewidth=2)
        axes[1].plot(epochs[-20:], val_losses[-20:], "r-", label="Val Loss", linewidth=2)
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Loss")
        axes[1].set_title(f"{model_name} - Last 20 Epochs")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
    else:
        axes[1].set_visible(False)
    plt.tight_layout()
    if save_path:
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    return fig


def plot_model_comparison(results_df, metric="rmse", save_path=None):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    cliff_metric = f"{metric}_cliff"
    has_cliff = cliff_metric in results_df.columns
    models = results_df["model"].unique()
    colors = sns.color_palette("Set2", len(models))
    if "target" in results_df.columns and len(results_df["target"].unique()) > 1:
        sns.barplot(data=results_df, x="model", y=metric, ax=axes[0], palette=colors)
        axes[0].set_title(f"Overall {metric.upper()} by Model")
        axes[0].set_xlabel("Model")
        axes[0].set_ylabel(metric.upper())
        if has_cliff:
            sns.barplot(data=results_df, x="model", y=cliff_metric, ax=axes[1], palette=colors)
            axes[1].set_title(f"Cliff {metric.upper()} by Model")
            axes[1].set_xlabel("Model")
            axes[1].set_ylabel(f"Cliff {metric.upper()}")
        else:
            axes[1].set_visible(False)
    else:
        values = [results_df[results_df["model"] == m][metric].values[0] for m in models]
        axes[0].bar(models, values, color=colors)
        axes[0].set_title(f"Overall {metric.upper()}")
        axes[0].set_ylabel(metric.upper())
        for i, v in enumerate(values):
            axes[0].text(i, v + 0.01, f"{v:.3f}", ha="center", fontweight="bold")
        if has_cliff:
            cliff_values = [results_df[results_df["model"] == m][cliff_metric].values[0] for m in models]
            cliff_values = [v if not np.isnan(v) else 0 for v in cliff_values]
            axes[1].bar(models, cliff_values, color=colors)
            axes[1].set_title(f"Cliff {metric.upper()}")
            axes[1].set_ylabel(f"Cliff {metric.upper()}")
            for i, v in enumerate(cliff_values):
                axes[1].text(i, v + 0.01, f"{v:.3f}", ha="center", fontweight="bold")
        else:
            axes[1].set_visible(False)
    for ax in axes:
        ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    if save_path:
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    return fig


def plot_scatter_predictions(targets, predictions, cliff_labels=None, save_path=None, model_name="Model"):
    fig, ax = plt.subplots(figsize=(8, 8))
    if cliff_labels is not None:
        non_cliff_mask = cliff_labels == 0
        cliff_mask = cliff_labels == 1
        ax.scatter(targets[non_cliff_mask], predictions[non_cliff_mask],
                   alpha=0.5, s=30, c="steelblue", label="Non-cliff", edgecolors="none")
        ax.scatter(targets[cliff_mask], predictions[cliff_mask],
                   alpha=0.7, s=50, c="red", label="Cliff", edgecolors="none", marker="D")
    else:
        ax.scatter(targets, predictions, alpha=0.5, s=30, c="steelblue", edgecolors="none")
    min_val = min(targets.min(), predictions.min())
    max_val = max(targets.max(), predictions.max())
    ax.plot([min_val, max_val], [min_val, max_val], "k--", linewidth=1.5, label="Perfect prediction")
    ax.set_xlabel("True Activity", fontsize=12)
    ax.set_ylabel("Predicted Activity", fontsize=12)
    ax.set_title(f"{model_name} - Predicted vs True Activity", fontsize=14)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal", adjustable="box")
    plt.tight_layout()
    if save_path:
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    return fig


def plot_error_distribution(targets, predictions, cliff_labels=None, save_path=None, model_name="Model"):
    errors = predictions - targets
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    if cliff_labels is not None:
        cliff_mask = cliff_labels == 1
        non_cliff_mask = cliff_labels == 0
        axes[0].hist(errors[non_cliff_mask], bins=30, alpha=0.7, color="steelblue", label="Non-cliff", density=True)
        axes[0].hist(errors[cliff_mask], bins=30, alpha=0.7, color="red", label="Cliff", density=True)
        axes[0].legend()
    else:
        axes[0].hist(errors, bins=30, alpha=0.7, color="steelblue", density=True)
    axes[0].set_xlabel("Prediction Error")
    axes[0].set_ylabel("Density")
    axes[0].set_title(f"{model_name} - Error Distribution")
    axes[0].axvline(x=0, color="k", linestyle="--", linewidth=1)
    axes[0].grid(True, alpha=0.3)
    abs_errors = np.abs(errors)
    if cliff_labels is not None:
        data_for_box = pd.DataFrame({
            "Absolute Error": abs_errors,
            "Type": ["Cliff" if c == 1 else "Non-cliff" for c in cliff_labels],
        })
        sns.boxplot(data=data_for_box, x="Type", y="Absolute Error", ax=axes[1], palette=["red", "steelblue"])
    else:
        axes[1].boxplot(abs_errors)
        axes[1].set_ylabel("Absolute Error")
    axes[1].set_title(f"{model_name} - Absolute Error by Type")
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    return fig


def plot_ablation_results(ablation_results, metric="rmse", save_path=None):
    names = list(ablation_results.keys())
    overall_values = [ablation_results[n]["metrics"].get(metric, 0) for n in names]
    cliff_values = [ablation_results[n]["metrics"].get(f"{metric}_cliff", 0) for n in names]
    cliff_values = [v if not np.isnan(v) else 0 for v in cliff_values]
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    colors = sns.color_palette("Set2", len(names))
    axes[0].barh(names, overall_values, color=colors)
    axes[0].set_xlabel(metric.upper())
    axes[0].set_title(f"Ablation Study - Overall {metric.upper()}")
    axes[0].grid(True, alpha=0.3, axis="x")
    for i, v in enumerate(overall_values):
        axes[0].text(v + 0.01, i, f"{v:.3f}", va="center", fontweight="bold")
    axes[1].barh(names, cliff_values, color=colors)
    axes[1].set_xlabel(f"Cliff {metric.upper()}")
    axes[1].set_title(f"Ablation Study - Cliff {metric.upper()}")
    axes[1].grid(True, alpha=0.3, axis="x")
    for i, v in enumerate(cliff_values):
        axes[1].text(v + 0.01, i, f"{v:.3f}", va="center", fontweight="bold")
    plt.tight_layout()
    if save_path:
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    return fig


def plot_cliff_pairs(cliff_pairs_df, predictions_dict=None, save_path=None, top_n=20):
    if cliff_pairs_df is None or len(cliff_pairs_df) == 0:
        return None
    df = cliff_pairs_df.copy()
    df = df.nlargest(top_n, "activity_diff")
    fig, ax = plt.subplots(figsize=(14, 8))
    y_pos = np.arange(len(df))
    ax.barh(y_pos - 0.15, df["activity_i"], height=0.3, color="steelblue", label="Molecule A")
    ax.barh(y_pos + 0.15, df["activity_j"], height=0.3, color="coral", label="Molecule B")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"Pair {i+1}" for i in range(len(df))])
    ax.set_xlabel("Activity (nM)")
    ax.set_title(f"Top {top_n} Activity Cliff Pairs")
    ax.legend()
    ax.grid(True, alpha=0.3, axis="x")
    plt.tight_layout()
    if save_path:
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    return fig


def plot_feature_importance_rf(importance, n_features=20, save_path=None):
    top_indices = np.argsort(importance)[-n_features:]
    top_importance = importance[top_indices]
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(range(n_features), top_importance, color="steelblue")
    ax.set_yticks(range(n_features))
    ax.set_yticklabels([f"Bit {i}" for i in top_indices])
    ax.set_xlabel("Feature Importance")
    ax.set_title(f"Random Forest - Top {n_features} Feature Importance")
    ax.grid(True, alpha=0.3, axis="x")
    plt.tight_layout()
    if save_path:
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    return fig


def plot_statistical_comparison(comparison_results, save_path=None):
    pairs = list(comparison_results.keys())
    p_values_t = []
    p_values_w = []
    for pair in pairs:
        result = comparison_results[pair]
        p_values_t.append(result["t_test"]["p_value"])
        p_values_w.append(result["wilcoxon"]["p_value"])
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    axes[0].barh(pairs, p_values_t, color=["green" if p < 0.05 else "gray" for p in p_values_t])
    axes[0].axvline(x=0.05, color="red", linestyle="--", label="p=0.05")
    axes[0].set_xlabel("p-value (Paired t-test)")
    axes[0].set_title("Statistical Comparison (t-test)")
    axes[0].legend()
    axes[1].barh(pairs, p_values_w, color=["green" if p < 0.05 else "gray" for p in p_values_w])
    axes[1].axvline(x=0.05, color="red", linestyle="--", label="p=0.05")
    axes[1].set_xlabel("p-value (Wilcoxon)")
    axes[1].set_title("Statistical Comparison (Wilcoxon)")
    axes[1].legend()
    for ax in axes:
        ax.grid(True, alpha=0.3, axis="x")
    plt.tight_layout()
    if save_path:
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    return fig


def plot_attention_weights(att_weights, save_path=None, n_samples=100):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    ecfp_weights = att_weights[:n_samples, 0]
    gnn_weights = att_weights[:n_samples, 1]
    axes[0].hist(ecfp_weights, bins=30, alpha=0.7, color="steelblue", label="ECFP Branch")
    axes[0].hist(gnn_weights, bins=30, alpha=0.7, color="coral", label="GNN Branch")
    axes[0].set_xlabel("Attention Weight")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Fusion Attention Weight Distribution")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[1].scatter(ecfp_weights, gnn_weights, alpha=0.5, s=20)
    axes[1].set_xlabel("ECFP Attention Weight")
    axes[1].set_ylabel("GNN Attention Weight")
    axes[1].set_title("ECFP vs GNN Attention Weights")
    axes[1].grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path:
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    return fig
