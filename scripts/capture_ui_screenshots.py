"""Автоматическое снятие скриншотов интерфейса и генерация изображений для ВКР.

Генерирует (matplotlib): arch_diagram, fig1–fig4 (графики по демо-выборке).
Снимает (Playwright + системный Chrome): скриншоты вкладок ручного ввода
и научной аналитики запущенного Streamlit-приложения.

Примечание: порт 8501 на этой машине зарезервирован системой, поэтому
используется первый свободный порт из списка (8501 -> 8511 -> 8502 -> любой).
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import http.client
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent.parent
FIG = BASE / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# Перенаправляем временный каталог, т.к. Node-драйвер Playwright не может
# создавать временные каталоги в системном Temp.
_TMP = BASE / ".tmp"
_TMP.mkdir(exist_ok=True)
os.environ["TMP"] = str(_TMP)
os.environ["TEMP"] = str(_TMP)
os.environ["TMPDIR"] = str(_TMP)
_MPL = _TMP / "mplconfig"
_MPL.mkdir(exist_ok=True)
os.environ["MPLCONFIGDIR"] = str(_MPL)

sys.path.insert(0, str(BASE))
from core.stats_analyzer import load_cohort, spearman_correlation, roc_analysis  # noqa: E402

RISK_ORDER = ["Низкий", "Умеренный", "Высокий", "Очень высокий"]
RISK_COLORS = ["#2e7d32", "#f9a825", "#ef6c00", "#c62828"]
plt.rcParams["font.family"] = "DejaVu Sans"


def find_free_port(preferred=(8501, 8511, 8502)) -> int:
    for p in preferred:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", p)) != 0:
                return p
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_port(port: int, timeout: float = 120.0) -> bool:
    start = time.time()
    while time.time() - start < timeout:
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
            conn.request("GET", "/")
            resp = conn.getresponse()
            resp.read()
            if resp.status:
                return True
        except Exception:
            time.sleep(1)
    return False


def generate_plots() -> None:
    df = load_cohort()

    # fig1 — распределение риска
    counts = df["risk_level"].value_counts().reindex(RISK_ORDER).fillna(0).astype(int)
    plt.figure(figsize=(6.2, 4.2))
    plt.bar(RISK_ORDER, counts.values, color=RISK_COLORS)
    plt.ylabel("Число пациентов")
    plt.title("Распределение пациентов по категориям метаболического риска")
    for i, v in enumerate(counts.values):
        plt.text(i, v, str(v), ha="center", va="bottom", fontsize=10)
    plt.tight_layout()
    plt.savefig(FIG / "fig1_risk_distribution.png", dpi=150)
    plt.close()

    # fig2 — тепловая карта корреляций
    corr = spearman_correlation(df)
    labels = ["Глюкоза", "Триглицериды", "ЛПВП", "ИМТ", "САД", "ДАД", "TyG", "Балл риска"]
    plt.figure(figsize=(7.2, 6.0))
    im = plt.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    plt.colorbar(im, fraction=0.046)
    plt.xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=9)
    plt.yticks(range(len(labels)), labels, fontsize=9)
    for i in range(len(labels)):
        for j in range(len(labels)):
            plt.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=6.5)
    plt.title("Матрица ранговых корреляций Спирмена")
    plt.tight_layout()
    plt.savefig(FIG / "fig2_correlation_heatmap.png", dpi=150)
    plt.close()

    # fig3 — боксплот TyG по группам риска
    data = [df[df["risk_level"] == g]["tyg_index"].to_numpy() for g in RISK_ORDER]
    plt.figure(figsize=(6.2, 4.4))
    bp = plt.boxplot(data, tick_labels=RISK_ORDER, patch_artist=True)
    for patch, c in zip(bp["boxes"], RISK_COLORS):
        patch.set_facecolor(c)
        patch.set_alpha(0.55)
    plt.ylabel("Индекс TyG")
    plt.title("Значения индекса TyG в группах метаболического риска")
    plt.tight_layout()
    plt.savefig(FIG / "fig3_tyg_boxplot.png", dpi=150)
    plt.close()

    # fig4 — ROC-кривая
    roc = roc_analysis(df)
    plt.figure(figsize=(5.2, 5.2))
    plt.plot(roc["fpr"], roc["tpr"], lw=2.2, color="#1f77b4",
             label=f"AUC = {roc['auc']:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="gray", lw=1.2)
    plt.xlabel("1 — Специфичность (FPR)")
    plt.ylabel("Чувствительность (TPR)")
    plt.title("ROC-кривая индекса TyG")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(FIG / "fig4_roc_curve.png", dpi=150)
    plt.close()


def generate_arch() -> None:
    import matplotlib.patches as mpatches

    fig, ax = plt.subplots(figsize=(9.0, 6.2))
    ax.axis("off")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    def box(x, y, w, h, text, fc="#E0F2F1", ec="#006D77"):
        ax.add_patch(mpatches.FancyBboxPatch((x, y), w, h,
                                             boxstyle="round,pad=0.02",
                                             fc=fc, ec=ec, lw=1.6))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="->", color="#006D77", lw=1.6))

    box(0.34, 0.84, 0.32, 0.10, "Пользователь\n(браузер)", fc="#FFFFFF")
    box(0.28, 0.58, 0.44, 0.15, "app.py — слой представления\n(Streamlit, 5 вкладок)", fc="#FFFFFF")
    box(0.03, 0.20, 0.42, 0.26, "core/ — слой бизнес-логики\n\nrisk_engine.py — модель\nstats_analyzer.py — статистика\npdf_report.py — PDF-отчёты")
    box(0.55, 0.20, 0.42, 0.26, "Слой визуализации\nPlotly\n\ngauge, radar, heatmap,\nROC, boxplot")
    box(0.03, 0.03, 0.42, 0.11, "config/thresholds.json\n(пороговые значения)")
    box(0.55, 0.03, 0.42, 0.11, "data/sample_cohort.csv\n(демо-выборка, n = 150)")

    arrow(0.50, 0.84, 0.50, 0.735)
    arrow(0.50, 0.58, 0.24, 0.465)
    arrow(0.50, 0.58, 0.76, 0.465)
    arrow(0.24, 0.20, 0.24, 0.145)
    arrow(0.76, 0.20, 0.76, 0.145)

    plt.tight_layout()
    plt.savefig(FIG / "arch_diagram.png", dpi=150)
    plt.close()


def capture_ui(port: int) -> None:
    from playwright.sync_api import sync_playwright

    server = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "app.py",
         "--server.port", str(port), "--server.headless", "true",
         "--browser.gatherUsageStats", "false"],
        cwd=str(BASE),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        if not wait_port(port):
            raise RuntimeError("Streamlit не запустился за отведённое время")

        fills = {
            "Возраст, лет": "55",
            "Рост, см": "175",
            "Вес, кг": "105",
            "Глюкоза натощак, ммоль/л": "6.2",
            "Триглицериды, ммоль/л": "2.2",
            "ЛПВП, ммоль/л": "0.95",
            "САД, мм рт. ст.": "125",
            "ДАД, мм рт. ст.": "80",
        }

        with sync_playwright() as p:
            browser = p.chromium.launch(channel="chrome", headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 900})
            page.goto(f"http://localhost:{port}", wait_until="domcontentloaded", timeout=60000)
            page.wait_for_selector("text=Ручной ввод показателей", timeout=90000)

            for label, val in fills.items():
                # В DOM сайдбар идёт раньше формы, поэтому поле формы — второе вхождение.
                inp = page.locator(f'input[aria-label="{label}"]').nth(1)
                inp.click()
                inp.fill(val)
                inp.press("Tab")

            page.get_by_role("button", name="Рассчитать риск").click()
            page.wait_for_selector("text=Результаты расчёта", timeout=60000)
            page.wait_for_timeout(2500)
            page.screenshot(path=str(FIG / "ui_manual_input.png"))

            page.get_by_role("tab", name="Научная аналитика когорты").click()
            page.wait_for_selector("text=Описательная статистика", timeout=60000)
            page.wait_for_timeout(3500)
            page.screenshot(path=str(FIG / "ui_analytics.png"))

            browser.close()
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except Exception:
            server.kill()


def main() -> None:
    print("Генерация графиков (matplotlib)...")
    generate_plots()
    generate_arch()
    print("Снятие скриншотов интерфейса (Playwright)...")
    port = find_free_port()
    print(f"Используемый порт: {port}")
    capture_ui(port)
    print("\nГотово. Файлы в docs/figures/:")
    for f in sorted(FIG.glob("*.png")):
        print("  -", f.name)


if __name__ == "__main__":
    main()
