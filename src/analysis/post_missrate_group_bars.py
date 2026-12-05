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

# 조건 순서 = 막대 순서. 라벨은 짧게 — 라벨이 먹는 세로 공간을 줄이려 기울이지 않는다.
CONDITIONS = [
    ("low_missing", "D_low"),
    ("high_missing", "D_high"),
    ("augmented_uniform", "+uni"),
    ("augmented_age", "+age"),
    ("augmented_age_sex", "+age,sex"),
    ("augmented_full", "+full"),
    ("augmented_rate_only", "+rate"),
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
TXT, TXT2 = "#1a1a1a", "#6b6a67"
SPINE, GRID = "#8c8b88", "#dedcd8"   # 축선은 진하게(패널 구분), 격자는 옅게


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
        "font.family": "DejaVu Sans", "axes.edgecolor": SPINE, "axes.linewidth": 0.9,
        "text.color": TXT, "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2,
    })
    conds = [c for c, _ in CONDITIONS]
    labels = [lab for _, lab in CONDITIONS]
    x = np.arange(len(conds))
    nrow, ncol = len(METRICS), len(MODELS)
    # 패널 폭을 좁게(3.1in), 막대는 가늘게(0.5) — 가로로 늘어지면 막대가 뚱뚱해 보인다.
    # 높이는 폭에 맞춰 1.5in: 축을 자른 뒤라 막대 높이 차이는 이 정도면 읽힌다.
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.1 * ncol, 1.25 * nrow),
                             sharex=True, squeeze=False)

    for ri, (mcol, mname) in enumerate(METRICS):
        for ci, (model, model_name) in enumerate(MODELS):
            ax = axes[ri][ci]
            s = agg[(agg.model == model) & (agg.target == target)].set_index("condition")
            vals = [s.loc[c, f"{mcol}_mean"] if c in s.index else np.nan for c in conds]
            errs = [s.loc[c, f"{mcol}_std"] if c in s.index else np.nan for c in conds]
            ax.bar(x, vals, 0.5, yerr=errs, capsize=1.6,
                   color=[COLORS[c] for c in conds], linewidth=0,
                   error_kw={"elinewidth": 0.9, "ecolor": "#4a4a4a"})
            if mcol == "auroc":
                ax.axhline(0.5, color=TXT2, lw=0.8, ls=(0, (4, 3)), zorder=0)
            # 0904 사양: y 는 0~1 고정, 눈금은 0 / 0.5 / 1 만.
            ax.set_ylim(0, 1.0)
            ax.set_yticks([0, 0.5, 1.0])
            ax.set_yticklabels(["0", "0.5", "1.0"], fontsize=8.5)
            # 위 패널의 "0" 과 아래 패널의 "1.0" 이 패널 경계에서 맞붙어 보이므로
            # 끝 눈금 라벨을 축 안쪽으로 정렬한다("0" 은 위로, "1.0" 은 아래로).
            lo, _, hi = ax.get_yticklabels()
            lo.set_va("bottom"); hi.set_va("top")
            ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(length=0)
            if ri == 0:
                ax.set_title(model_name, fontsize=11, weight="bold", pad=5)
            if ci == 0:                              # y 라벨은 왼쪽 열에만
                ax.set_ylabel(mname, fontsize=10, weight="bold", labelpad=5)
            if ri == nrow - 1:                       # x 라벨은 맨 아래 행에만
                ax.set_xticks(x)
                # 폭 3.1in 에 라벨 7개라 수평이면 "+age,sex" 가 이웃과 붙는다 -> 살짝만 기울임.
                ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8)

    fig.suptitle(title, fontsize=12, weight="bold", y=1.0)
    fig.align_ylabels(axes[:, 0])
    plt.tight_layout(h_pad=1.1, w_pad=0.9, rect=(0, 0, 1, 0.99))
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
    note = (f"Bars = mean over 3 seeds, error bars = SD.  Evaluated on {where}\n"
            f"({int(n.n_windows):,} windows / {int(n.n_subjects):,} subjects); "
            "same canonical test pool for every condition.")
    for t in a.targets:
        head = TARGET_NAME.get(t, t)   # 구간(high/low)은 파일명과 논문 캡션이 말한다
        draw(agg, t, in_dir / "figs" / f"missrate_group_bars_{t}_{a.group}", head, note)


if __name__ == "__main__":
    main()
