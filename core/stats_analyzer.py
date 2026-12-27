"""Статистическая валидация модели на когорте пациентов.

Модуль рассчитывает:
    * обогащение когорты расчётными показателями (ИМТ, TyG, ТГ/ЛПВП, MAP, риск);
    * описательную статистику по группам риска (Me [Q25; Q75], M ± SD);
    * непараметрический дисперсионный анализ Краскела–Уоллиса (H, p);
    * матрицу ранговых корреляций Спирмена и матрицу p-значений;
    * ROC-анализ (AUC по Манну–Уитни, 95% ДИ по Хэнли–Макнилу, порог по Юдену)
      и сравнение нескольких предикторов, включая проверку на независимом таргете.

Все вычисления выполняются без тяжёлых статистических пакетов (numpy + pandas + math).
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from core.risk_engine import evaluate, load_thresholds

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "sample_cohort.csv"

RISK_ORDER = ["Низкий", "Умеренный", "Высокий", "Очень высокий"]

METRICS = [
    "glucose_mmol",
    "triglycerides_mmol",
    "hdl_mmol",
    "bmi",
    "systolic_mmhg",
    "diastolic_mmhg",
    "tyg_index",
    "tg_hdl_ratio",
    "map_mmhg",
]

METRIC_LABELS = {
    "glucose_mmol": "Глюкоза, ммоль/л",
    "triglycerides_mmol": "Триглицериды, ммоль/л",
    "hdl_mmol": "ЛПВП, ммоль/л",
    "bmi": "ИМТ, кг/м²",
    "systolic_mmhg": "САД, мм рт. ст.",
    "diastolic_mmhg": "ДАД, мм рт. ст.",
    "tyg_index": "TyG-индекс",
    "tg_hdl_ratio": "Отношение ТГ/ЛПВП",
    "map_mmhg": "Ср. АД (MAP), мм рт. ст.",
}

# Показатели корреляционной матрицы: биохимия + итоговый балл риска.
CORR_COLUMNS = [
    "glucose_mmol",
    "triglycerides_mmol",
    "hdl_mmol",
    "bmi",
    "systolic_mmhg",
    "diastolic_mmhg",
    "tyg_index",
    "tg_hdl_ratio",
    "disturbed_links",
]
CORR_LABELS = {**METRIC_LABELS, "disturbed_links": "Балл риска (звеньев)"}


def _gammaincc(a: float, x: float) -> float:
    """Регуляризованная верхняя неполная гамма-функция Q(a, x)."""
    if x <= 0.0:
        return 1.0
    if x < a + 1.0:
        ap = a
        summ = 1.0 / a
        delta = summ
        for _ in range(250):
            ap += 1.0
            delta *= x / ap
            summ += delta
            if abs(delta) < abs(summ) * 1e-12:
                break
        p = summ * math.exp(-x + a * math.log(x) - math.lgamma(a))
        return max(0.0, min(1.0, 1.0 - p))

    b = x + 1.0 - a
    c = 1.0 / 1e-30
    d = 1.0 / b
    h = d
    for i in range(1, 250):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < 1e-30:
            d = 1e-30
        c = b + an / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    return max(0.0, min(1.0, math.exp(-x + a * math.log(x) - math.lgamma(a)) * h))


def _chi2_sf(x: float, df: int) -> float:
    """Правостороннее p-значение хи-квадрат распределения."""
    if df <= 0 or x <= 0.0:
        return 1.0
    return _gammaincc(df / 2.0, x / 2.0)


def _betacf(a: float, b: float, x: float) -> float:
    """Непрерывная дробь для неполной бета-функции."""
    maxit = 200
    eps = 3e-12
    fpmin = 1e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, maxit + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Регуляризованная неполная бета-функция I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
        + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _spearman_pvalue(r: float, n: int) -> float:
    """Двустороннее p-значение для коэффициента корреляции Спирмена (n >= 3)."""
    if n <= 2:
        return 1.0
    if abs(r) >= 1.0 - 1e-12:
        return 0.0
    df = n - 2
    t2 = (r * r * df) / (1.0 - r * r)
    x = df / (df + t2)
    return max(0.0, min(1.0, _betainc(df / 2.0, 0.5, x)))


def enrich_cohort(df: pd.DataFrame) -> pd.DataFrame:
    """Дополнить когорту расчётными колонками: bmi, tyg_index, tg_hdl_ratio, map_mmhg, risk_level, disturbed_links."""
    thr = load_thresholds()
    has_waist_col = "waist_cm" in df.columns
    rows = []
    for r in df.itertuples(index=False):
        waist_val = None
        if has_waist_col:
            raw_w = getattr(r, "waist_cm")
            if pd.notna(raw_w) and float(raw_w) > 0:
                waist_val = float(raw_w)
        res = evaluate(
            dict(
                sex=r.sex,
                weight_kg=float(r.weight_kg),
                height_cm=float(r.height_cm),
                glucose_mmol=float(r.glucose_mmol),
                triglycerides_mmol=float(r.triglycerides_mmol),
                hdl_mmol=float(r.hdl_mmol),
                systolic_mmhg=float(r.systolic_mmhg),
                diastolic_mmhg=float(r.diastolic_mmhg),
                waist_cm=waist_val,
            ),
            thresholds=thr,
        )
        rows.append((
            res["bmi"],
            res["tyg_index"],
            res["tg_hdl_ratio"],
            res["map_mmhg"],
            res["continuous_risk_index"],
            res["risk_level"],
            res["disturbed_links"],
        ))
    out = df.copy()
    out["bmi"] = [r[0] for r in rows]
    out["tyg_index"] = [r[1] for r in rows]
    out["tg_hdl_ratio"] = [r[2] for r in rows]
    out["map_mmhg"] = [r[3] for r in rows]
    out["continuous_risk_index"] = [r[4] for r in rows]
    out["risk_level"] = [r[5] for r in rows]
    out["disturbed_links"] = [r[6] for r in rows]
    return out


def load_cohort(path: str | Path | None = None) -> pd.DataFrame:
    """Загрузить когорту из CSV и дополнить расчётными показателями."""
    p = Path(path) if path is not None else DATA_PATH
    return enrich_cohort(pd.read_csv(p))


def describe_by_risk(df: pd.DataFrame) -> pd.DataFrame:
    """Описательная статистика показателей по группам риска (медиана, IQR, M±SD)."""
    records = []
    for level in RISK_ORDER:
        sub = df[df["risk_level"] == level]
        for metric in METRICS:
            if metric not in sub.columns:
                continue
            vals = sub[metric].dropna()
            if vals.empty:
                continue
            sd_val = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
            records.append({
                "risk_level": level,
                "metric": METRIC_LABELS[metric],
                "n": int(len(vals)),
                "median": round(float(vals.median()), 2),
                "q25": round(float(vals.quantile(0.25)), 2),
                "q75": round(float(vals.quantile(0.75)), 2),
                "mean": round(float(vals.mean()), 2),
                "sd": round(sd_val, 2),
            })
    return pd.DataFrame(records)


def kruskal_wallis_table(df: pd.DataFrame, metrics: list[str] | None = None) -> pd.DataFrame:
    """Критерий Краскела–Уоллиса (H с поправкой на совпадения и p-value) по группам риска."""
    cols = metrics if metrics is not None else ["age"] + [m for m in METRICS if m in df.columns]
    labels = {**METRIC_LABELS, "age": "Возраст, лет"}
    records = []

    for col in cols:
        if col not in df.columns:
            continue
        sub = df[["risk_level", col]].dropna()
        groups = [sub[sub["risk_level"] == lvl][col].to_numpy() for lvl in RISK_ORDER]
        groups = [g for g in groups if len(g) > 0]
        if len(groups) < 2:
            continue

        all_vals = np.concatenate(groups)
        n_total = len(all_vals)
        ranks = pd.Series(all_vals).rank(method="average").to_numpy()

        h_sum = 0.0
        idx = 0
        for g in groups:
            n_g = len(g)
            r_sum = float(ranks[idx: idx + n_g].sum())
            h_sum += (r_sum * r_sum) / n_g
            idx += n_g

        h_raw = (12.0 / (n_total * (n_total + 1.0))) * h_sum - 3.0 * (n_total + 1.0)

        # Поправка на совпадающие значения (ties).
        _, counts = np.unique(all_vals, return_counts=True)
        tie_sum = float(np.sum(counts ** 3 - counts))
        denom = 1.0 - tie_sum / (n_total ** 3 - n_total) if n_total > 1 else 1.0
        h_corr = h_raw / denom if denom > 0 else h_raw

        df_k = len(groups) - 1
        p_val = _chi2_sf(h_corr, df_k)
        p_str = "< 0.001" if p_val < 0.001 else f"{p_val:.3f}"

        records.append({
            "metric": labels.get(col, col),
            "h_stat": round(float(h_corr), 2),
            "p_value": float(p_val),
            "p_formatted": p_str,
            "groups_n": len(groups),
        })

    return pd.DataFrame(records)


def spearman_correlation(df: pd.DataFrame) -> pd.DataFrame:
    """Матрица корреляций Спирмена между показателями и баллом риска."""
    cols = [c for c in CORR_COLUMNS if c in df.columns]
    return df[cols].corr(method="spearman")


def spearman_pvalues(df: pd.DataFrame) -> pd.DataFrame:
    """Матрица двусторонних p-значений для корреляций Спирмена."""
    cols = [c for c in CORR_COLUMNS if c in df.columns]
    corr = df[cols].corr(method="spearman")
    pmat = pd.DataFrame(np.ones((len(cols), len(cols))), index=cols, columns=cols)
    for i, c1 in enumerate(cols):
        for j, c2 in enumerate(cols):
            if i == j:
                pmat.iloc[i, j] = 0.0
            elif i < j:
                valid = df[[c1, c2]].dropna()
                p = _spearman_pvalue(float(corr.loc[c1, c2]), len(valid))
                pmat.iloc[i, j] = p
                pmat.iloc[j, i] = p
    return pmat


def _auc_mann_whitney(score: np.ndarray, y: np.ndarray) -> float:
    """AUC через статистику Манна-Уитни (с учётом совпадений)."""
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = pd.Series(score).rank(method="average").to_numpy()
    rank_sum_pos = float(ranks[y == 1].sum())
    return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def _auc_ci_hanley_mcneil(auc: float, n_pos: int, n_neg: int) -> tuple[float, float]:
    """95% доверительный интервал AUC по методу Хэнли–Макнила."""
    if math.isnan(auc) or n_pos == 0 or n_neg == 0:
        return float("nan"), float("nan")
    q1 = auc / (2.0 - auc)
    q2 = (2.0 * auc * auc) / (1.0 + auc)
    se = math.sqrt(
        (auc * (1.0 - auc) + (n_pos - 1) * (q1 - auc * auc) + (n_neg - 1) * (q2 - auc * auc))
        / (n_pos * n_neg)
    )
    low = max(0.0, auc - 1.96 * se)
    high = min(1.0, auc + 1.96 * se)
    return float(low), float(high)


def _build_roc_target(df: pd.DataFrame, target_mode: str = "ms") -> np.ndarray:
    """Сформировать бинарную целевую метку для ROC-анализа.

    target_mode:
        - 'ms': стандартный композитный исход (>= 3 нарушенных метаболических звеньев).
        - 'non_glycemic_lipid': независимый таргет (>= 2 нарушений среди ИМТ/ОТ, АД и ЛПВП),
          исключающий глюкозу и триглицериды для проверки TyG без круговой утечки.
    """
    if target_mode == "ms":
        return (df["disturbed_links"] >= 3).astype(int).to_numpy()
    if target_mode == "non_glycemic_lipid":
        thr = load_thresholds()
        sex_u = df["sex"].astype(str).str.strip().str.upper()
        hdl_thr = np.where(sex_u == "M", thr["hdl_mmol_male"], thr["hdl_mmol_female"])
        hdl_abn = (df["hdl_mmol"].to_numpy() < hdl_thr).astype(int)
        bp_abn = (
            (df["systolic_mmhg"].to_numpy() >= thr["systolic_mmhg"])
            | (df["diastolic_mmhg"].to_numpy() >= thr["diastolic_mmhg"])
        ).astype(int)
        bmi_abn = (df["bmi"].to_numpy() >= thr["bmi_overweight"]).astype(int)
        return ((hdl_abn + bp_abn + bmi_abn) >= 2).astype(int)
    raise ValueError(f"Неизвестный режим target_mode: {target_mode!r}")


def roc_analysis(
    df: pd.DataFrame,
    score_col: str = "tyg_index",
    target_mode: str = "ms",
) -> dict:
    """ROC-анализ предиктора для выявления целевого состояния.

    Возвращает AUC, 95% ДИ (Хэнли–Макнил), точки ROC-кривой и оптимальный порог
    (по индексу Юдена) с чувствительностью, специфичностью и значением J.
    """
    score = df[score_col].to_numpy(dtype=float)
    y = _build_roc_target(df, target_mode=target_mode)

    n_pos_int = int((y == 1).sum())
    n_neg_int = int((y == 0).sum())
    if n_pos_int == 0 or n_neg_int == 0:
        return {
            "auc": float("nan"),
            "auc_ci_low": float("nan"),
            "auc_ci_high": float("nan"),
            "fpr": [0.0, 1.0],
            "tpr": [0.0, 1.0],
            "threshold": float("nan"),
            "sensitivity": float("nan"),
            "specificity": float("nan"),
            "youden_j": float("nan"),
            "n_pos": n_pos_int,
            "n_neg": n_neg_int,
        }

    auc = _auc_mann_whitney(score, y)
    ci_low, ci_high = _auc_ci_hanley_mcneil(auc, n_pos_int, n_neg_int)

    idx = np.argsort(-score, kind="mergesort")
    y_sorted = y[idx]
    n_pos = float(n_pos_int)
    n_neg = float(n_neg_int)
    tp = np.cumsum(y_sorted == 1).astype(float)
    fp = np.cumsum(y_sorted == 0).astype(float)
    fpr = np.concatenate([[0.0], fp / n_neg])
    tpr = np.concatenate([[0.0], tp / n_pos])

    thresholds = np.unique(score)[::-1]
    best_thr, best_se, best_sp = float(thresholds[0]), 0.0, 0.0
    best_j = -1.0
    for t in thresholds:
        pred = score >= t
        tp_n = int(((pred == 1) & (y == 1)).sum())
        tn_n = int(((pred == 0) & (y == 0)).sum())
        se = tp_n / n_pos
        sp = tn_n / n_neg
        j = se + sp - 1.0
        if j > best_j:
            best_j, best_thr, best_se, best_sp = j, float(t), se, sp

    return {
        "auc": float(auc),
        "auc_ci_low": ci_low,
        "auc_ci_high": ci_high,
        "fpr": [float(x) for x in fpr],
        "tpr": [float(x) for x in tpr],
        "threshold": best_thr,
        "sensitivity": float(best_se),
        "specificity": float(best_sp),
        "youden_j": float(best_j),
        "n_pos": n_pos_int,
        "n_neg": n_neg_int,
    }


def compare_roc_predictors(df: pd.DataFrame, target_mode: str = "ms") -> list[dict]:
    """Сравнительный ROC-анализ нескольких предикторов (TyG, ТГ/ЛПВП, ИМТ, Глюкоза, САД)."""
    predictors = [
        ("tyg_index", "TyG-индекс"),
        ("tg_hdl_ratio", "Отношение ТГ/ЛПВП"),
        ("bmi", "ИМТ"),
        ("glucose_mmol", "Глюкоза натощак"),
        ("systolic_mmhg", "САД"),
    ]
    results = []
    for col, label in predictors:
        if col not in df.columns:
            continue
        res = roc_analysis(df, score_col=col, target_mode=target_mode)
        res["predictor"] = col
        res["label"] = label
        results.append(res)
    return sorted(results, key=lambda r: (-(r["auc"]) if not math.isnan(r["auc"]) else 1.0))


__all__ = [
    "RISK_ORDER",
    "METRIC_LABELS",
    "CORR_LABELS",
    "enrich_cohort",
    "load_cohort",
    "describe_by_risk",
    "kruskal_wallis_table",
    "spearman_correlation",
    "spearman_pvalues",
    "roc_analysis",
    "compare_roc_predictors",
]
