"""
post_missrate_group_bars.py
===========================
논문 5.4 "결측률 구간별 성능" 요약 그림 (0904 미팅 사양). 기존 dotplot 을 대체한다.

    타깃별 1장 (PHQ-9, GAD-7)
    한 장 = 4행(지표: Accuracy / F1 / AUROC / AUPRC) x 2열(모델: MTM / CoFormer)
    세로 막대, x = 조건, y = 값(0~1), 오차막대 = seed 표본표준편차(ddof=1, n=3)

본문에 얇게 깔리는 요약 그림이라 패널 높이를 낮추고 눈금을 0/0.5/1 로만 둔다.
x 라벨은 맨 아래 행, y 라벨은 왼쪽 열에만 — 8패널이 같은 축을 공유하므로 반복하면
잉크만 늘고 읽는 데 도움이 안 된다.

색: 조건 자체가 x축이라 범례를 두지 않고 색으로 계열만 구분한다.
    D_low  = 빨강      (결측 적은 사람만으로 학습)
    D_high = 진한 파랑 (결측 많은 사람만으로 학습)
    증강    = high 에서 파생된 조건이라 같은 파랑 계열을 점점 연하게

수치 출처는 post_missrate_group_table.py 와 같은 seed-level CSV 다.

    python -m src.analysis.post_missrate_group_bars
    python -m src.analysis.post_missrate_group_bars --targets phq9

출력: outputs/analysis/missrate_group_performance/figs/missrate_group_bars_{target}_{group}.{png,pdf}
      본문 = _high 2장, Appendix = _low 2장.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .. import paths

METRICS = [("accuracy", "Accuracy"), ("f1", "F1"), ("auroc", "AUROC"), ("auprc", "AUPRC")]
MODELS = [("mtm", "MTM"), ("coformer", "CoFormer")]
TARGET_NAME = {"phq9": "PHQ-9", "gad7": "GAD-7"}

# 조건 순서 = 막대 순서. 라벨은 0904 미팅 표기(D_low / D_high / +D*_...).
CONDITIONS = [
    ("low_missing", "D_low"),
    ("high_missing", "D_high"),
    ("augmented_uniform", "+D*_uniform"),
    ("augmented_age", "+D*_age"),
    ("augmented_age_sex", "+D*_age,sex"),
    ("augmented_full", "+D*_full"),
    ("augmented_rate_only", "+D*_rate"),
]
# D_low 빨강, D_high 진한 파랑, 증강 5개는 거기서 점점 연해지는 파랑.
COLORS = {
    "low_missing": "#C4443F",
    "high_missing": "#12395C",
    "augmented_uniform": "#215C8C",
    "augmented_age": "#3D7FAE",
    "augmented_age_sex": "#68A0C6",
    "augmented_full": "#97C0DA",
    "augmented_rate_only": "#C4DBEA",
}
TXT, TXT2, GRID = "#1a1a1a", "#6b6a67", "#e6e5e1"


def _load(in_dir: Path) -> pd.DataFrame:
    path = in_dir / "missrate_group_performance_seed_level_all.csv"
    if not path.exists():
        raise SystemExit(f"[!] {path} 없음 — post_missrate_group_performance 를 먼저 실행할 것")
    return pd.read_csv(path)


def _agg(d: pd.DataFrame, group: str) -> pd.DataFrame:
    conds = [c for c, _ in CONDITIONS]
    g = (d[(d.missrate_group == group) & d.condition.isin(conds)]
         .groupby(["model", "target", "condition"])[[m for m, _ in METRICS]]
         .agg(["mean", "std"]))
    g.columns = [f"{m}_{s}" for m, s in g.columns]
    return g.reset_index()


def draw(agg: pd.DataFrame, target: str, out_base: Path, title: str, note: str):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "axes.edgecolor": GRID, "axes.linewidth": 0.9,
        "text.color": TXT, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
    })
    conds = [c for c, _ in CONDITIONS]
    labels = [lab for _, lab in CONDITIONS]
    x = np.arange(len(conds))
    nrow, ncol = len(METRICS), len(MODELS)
    # 패널 높이를 낮게, 너비는 여유 있게 — 본문에 얇게 깔리는 요약 스트립.
    fig, axes = plt.subplots(nrow, ncol, figsize=(6.4 * ncol, 1.55 * nrow),
                             sharex=True, sharey=True, squeeze=False)

    for ri, (mcol, mname) in enumerate(METRICS):
        for ci, (model, model_name) in enumerate(MODELS):
            ax = axes[ri][ci]
            s = agg[(agg.model == model) & (agg.target == target)].set_index("condition")
            vals = [s.loc[c, f"{mcol}_mean"] if c in s.index else np.nan for c in conds]
            errs = [s.loc[c, f"{mcol}_std"] if c in s.index else np.nan for c in conds]
            ax.bar(x, vals, 0.72, yerr=errs, capsize=2,
                   color=[COLORS[c] for c in conds], linewidth=0,
                   error_kw={"elinewidth": 0.9, "ecolor": "#4a4a4a"})
            if mcol == "auroc":
                ax.axhline(0.5, color=TXT2, lw=0.8, ls=(0, (4, 3)), zorder=0)
            ax.set_ylim(0, 1.0)
            ax.set_yticks([0, 0.5, 1.0])
            ax.set_yticklabels(["0", ".5", "1"], fontsize=10)
            ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(length=0)
            if ri == 0:
                ax.set_title(model_name, fontsize=13, weight="bold", pad=8)
            if ci == 0:                              # y 라벨은 왼쪽 열에만
                ax.set_ylabel(mname, fontsize=12, weight="bold", labelpad=8)
            if ri == nrow - 1:                       # x 라벨은 맨 아래 행에만
                ax.set_xticks(x)
                ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=10.5)

    fig.suptitle(title, fontsize=15, weight="bold", y=1.005)
    fig.text(0.5, -0.055, note, ha="center", fontsize=9, color=TXT2)
    fig.align_ylabels(axes[:, 0])
    plt.tight_layout(h_pad=0.6, w_pad=1.6, rect=(0, 0, 1, 0.985))
    out_base.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        p = out_base.with_suffix(f".{ext}")
        plt.savefig(p, dpi=200, bbox_inches="tight")
        print(f"  saved: {p}")
    plt.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets", nargs="+", default=["phq9", "gad7"])
    ap.add_argument("--group", default="high", choices=["low", "high", "all"],
                    help="막대가 나타내는 평가 구간. x축이 조건이라 한 그림에 구간 하나만 담긴다.\n"
                         "본문 그림은 high (5.4 의 관심사가 결측 많은 환경에서의 성능 방어이고\n"
                         "ΔNLL 도 high 구간만 대상), Appendix 는 low. 통합(all)은 두 구간을 섞어\n"
                         "평균 내면서 증강 효과가 희석되므로 쓰지 않는다.")
    ap.add_argument("--in_dir", default=None)
    a = ap.parse_args()

    in_dir = (Path(a.in_dir) if a.in_dir
              else paths.OUTPUTS_ROOT / "analysis" / "missrate_group_performance")
    d = _load(in_dir)
    agg = _agg(d, a.group)
    n = d[d.missrate_group == a.group].iloc[0]
    where = ("the pooled test set (low + high)" if a.group == "all"
             else f"the {a.group} missing-rate group")
    note = (f"Bars = mean over 3 seeds, error bars = SD.  Evaluated on {where} "
            f"({int(n.n_windows):,} windows / {int(n.n_subjects):,} subjects); "
            "same canonical test pool for every condition.")
    for t in a.targets:
        head = TARGET_NAME.get(t, t) + (" — performance by training condition" if a.group == "all"
                                        else f" — {a.group} missing-rate group")
        draw(agg, t, in_dir / "figs" / f"missrate_group_bars_{t}_{a.group}", head, note)


if __name__ == "__main__":
    main()
