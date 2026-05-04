import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy import stats


def compute_rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def compute_mae(y_true, y_pred):
    return mean_absolute_error(y_true, y_pred)


def compute_r2(y_true, y_pred):
    return r2_score(y_true, y_pred)


def compute_cliff_rmse(y_true, y_pred, cliff_labels):
    cliff_mask = np.array(cliff_labels) == 1
    if cliff_mask.sum() == 0:
        return np.nan
    return np.sqrt(mean_squared_error(y_true[cliff_mask], y_pred[cliff_mask]))


def compute_cliff_mae(y_true, y_pred, cliff_labels):
    cliff_mask = np.array(cliff_labels) == 1
    if cliff_mask.sum() == 0:
        return np.nan
    return mean_absolute_error(y_true[cliff_mask], y_pred[cliff_mask])


def compute_cliff_r2(y_true, y_pred, cliff_labels):
    cliff_mask = np.array(cliff_labels) == 1
    if cliff_mask.sum() < 2:
        return np.nan
    return r2_score(y_true[cliff_mask], y_pred[cliff_mask])


def compute_all_metrics(y_true, y_pred, cliff_labels=None):
    metrics = {
        "rmse": compute_rmse(y_true, y_pred),
        "mae": compute_mae(y_true, y_pred),
        "r2": compute_r2(y_true, y_pred),
    }
    if cliff_labels is not None:
        metrics["rmse_cliff"] = compute_cliff_rmse(y_true, y_pred, cliff_labels)
        metrics["mae_cliff"] = compute_cliff_mae(y_true, y_pred, cliff_labels)
        metrics["r2_cliff"] = compute_cliff_r2(y_true, y_pred, cliff_labels)
        non_cliff_mask = np.array(cliff_labels) == 0
        if non_cliff_mask.sum() > 0:
            metrics["rmse_non_cliff"] = np.sqrt(mean_squared_error(y_true[non_cliff_mask], y_pred[non_cliff_mask]))
            metrics["mae_non_cliff"] = mean_absolute_error(y_true[non_cliff_mask], y_pred[non_cliff_mask])
            metrics["r2_non_cliff"] = r2_score(y_true[non_cliff_mask], y_pred[non_cliff_mask])
        metrics["cliff_ratio"] = np.mean(np.array(cliff_labels) == 1)
    return metrics


def bootstrap_confidence_interval(y_true, y_pred, metric_fn, n_samples=1000, confidence_level=0.95, cliff_labels=None):
    n = len(y_true)
    scores = []
    for _ in range(n_samples):
        indices = np.random.choice(n, size=n, replace=True)
        y_t = y_true[indices]
        y_p = y_pred[indices]
        if cliff_labels is not None:
            c_l = cliff_labels[indices]
            score = metric_fn(y_t, y_p, c_l)
        else:
            score = metric_fn(y_t, y_p)
        if not np.isnan(score):
            scores.append(score)
    scores = np.array(scores)
    alpha = 1 - confidence_level
    lower = np.percentile(scores, 100 * alpha / 2)
    upper = np.percentile(scores, 100 * (1 - alpha / 2))
    mean_score = np.mean(scores)
    std_score = np.std(scores)
    return {
        "mean": mean_score,
        "std": std_score,
        "lower": lower,
        "upper": upper,
        "confidence_level": confidence_level,
    }


def paired_t_test(scores_a, scores_b):
    t_stat, p_value = stats.ttest_rel(scores_a, scores_b)
    return {
        "t_statistic": t_stat,
        "p_value": p_value,
        "significant": p_value < 0.05,
    }


def wilcoxon_test(scores_a, scores_b):
    stat, p_value = stats.wilcoxon(scores_a, scores_b)
    return {
        "statistic": stat,
        "p_value": p_value,
        "significant": p_value < 0.05,
    }
