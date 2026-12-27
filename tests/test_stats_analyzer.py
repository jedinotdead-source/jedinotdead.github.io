"""Смоук-тесты и регрессионные проверки модуля статистической валидации (core/stats_analyzer)."""

from core.stats_analyzer import (
    compare_roc_predictors,
    describe_by_risk,
    kruskal_wallis_table,
    load_cohort,
    roc_analysis,
    spearman_correlation,
    spearman_pvalues,
)


def test_load_cohort_enriches():
    df = load_cohort()
    assert len(df) == 150
    for col in [
        "bmi", "tyg_index", "tg_hdl_ratio", "map_mmhg",
        "continuous_risk_index", "risk_level", "disturbed_links",
    ]:
        assert col in df.columns
    assert df["disturbed_links"].between(0, 5).all()
    # Первая строка — контрольный случай «Норма (М)».
    assert df.iloc[0]["risk_level"] == "Низкий"
    assert df.iloc[0]["disturbed_links"] == 0


def test_describe_by_risk_covers_groups():
    df = load_cohort()
    stats = describe_by_risk(df)
    groups = set(stats["risk_level"])
    assert {"Низкий", "Умеренный", "Высокий", "Очень высокий"} <= groups
    assert set(stats.columns) == {"risk_level", "metric", "n", "median", "q25", "q75", "mean", "sd"}


def test_kruskal_wallis_table():
    df = load_cohort()
    kw = kruskal_wallis_table(df)
    assert not kw.empty
    assert set(["metric", "h_stat", "p_value", "p_formatted", "groups_n"]) <= set(kw.columns)
    assert (kw["h_stat"] > 0).all()
    assert (kw["p_value"] < 0.05).all()


def test_spearman_correlation_and_pvalues():
    df = load_cohort()
    corr = spearman_correlation(df)
    pvals = spearman_pvalues(df)
    assert "disturbed_links" in corr.columns
    assert "tyg_index" in corr.columns
    # TyG-индекс должен заметно положительно коррелировать с баллом риска.
    assert corr.loc["tyg_index", "disturbed_links"] > 0.5
    assert pvals.loc["tyg_index", "disturbed_links"] < 0.001


def test_roc_analysis_and_comparison():
    df = load_cohort()
    roc = roc_analysis(df)
    assert 0.5 < roc["auc"] <= 1.0
    assert 0.0 <= roc["auc_ci_low"] <= roc["auc"] <= roc["auc_ci_high"] <= 1.0
    assert 0.0 <= roc["sensitivity"] <= 1.0
    assert 0.0 <= roc["specificity"] <= 1.0
    assert roc["n_pos"] + roc["n_neg"] == 150
    assert roc["fpr"][0] == 0.0 and roc["tpr"][0] == 0.0

    roc_indep = roc_analysis(df, target_mode="non_glycemic_lipid")
    assert 0.5 < roc_indep["auc"] <= 1.0

    comp = compare_roc_predictors(df)
    assert len(comp) >= 4
    assert comp[0]["auc"] >= comp[-1]["auc"]
