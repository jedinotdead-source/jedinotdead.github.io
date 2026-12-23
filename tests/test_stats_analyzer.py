"""Смоук-тесты модуля статистической валидации (core/stats_analyzer)."""

from core.stats_analyzer import (
    describe_by_risk,
    load_cohort,
    roc_analysis,
    spearman_correlation,
)


def test_load_cohort_enriches():
    df = load_cohort()
    assert len(df) == 150
    for col in ["bmi", "tyg_index", "risk_level", "disturbed_links"]:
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


def test_spearman_correlation_matrix():
    df = load_cohort()
    corr = spearman_correlation(df)
    assert "disturbed_links" in corr.columns
    assert "tyg_index" in corr.columns
    # TyG-индекс должен заметно положительно коррелировать с баллом риска.
    assert corr.loc["tyg_index", "disturbed_links"] > 0.5


def test_roc_analysis():
    df = load_cohort()
    roc = roc_analysis(df)
    assert 0.5 < roc["auc"] <= 1.0
    assert 0.0 <= roc["sensitivity"] <= 1.0
    assert 0.0 <= roc["specificity"] <= 1.0
    assert roc["n_pos"] + roc["n_neg"] == 150
    assert roc["fpr"][0] == 0.0 and roc["tpr"][0] == 0.0
