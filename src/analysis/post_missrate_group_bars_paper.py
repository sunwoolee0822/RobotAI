"""
post_missrate_group_bars_paper.py
=================================
5.4 결측률 구간별 성능 막대그림의 **논문 제출용** 재작업 (0915). post_missrate_group_bars.py
(0904 사양, y 0~1 고정 / 컬러 / 4x2)는 그대로 두고 이 스크립트는 별도 파일명으로만 쓴다.

0904 판 대비 바뀐 것 세 가지 + 추가 한 가지:
  1. y축을 패널별 데이터 범위로 자른다 — [min(값-SD)-여유, max(값+SD)+여유], 여유는 범위의
     15%(최소 0.005). 논문이 논하는 차이가 AUROC 0.5점 수준이라 0~1 고정 축에서는 막대
     일곱 개가 같은 높이로 보인다. AUROC 0.5 기준선은 잘린 범위 밖이면 그리지 않는다.
  2. 흑백 인쇄 대응(ICASSP 템플릿 요구). D_low = 흰 바탕 + 사선 해치, D_high = 검정,
     증강 5조건 = 명도가 뚜렷이 다른 회색 5단계(진한 쪽이 uniform, 옅은 쪽이 rate).
     모든 막대에 검은 테두리를 둬 옅은 회색이 흰 배경에서 사라지지 않게 한다.
  3. 2x2 레이아웃(AUROC / AUPRC 행만) 추가. Accuracy 는 본문에서 신뢰하지 않는다고 했고
     F1 은 표에 있다. 4x2 도 같은 스타일로 함께 낸다.
  +. delta 모드: 각 조건 값 - D_high(같은 seed 끼리 짝지어 뺀 뒤 seed 평균·SD), y=0 에
     수평선(= D_high). 본문 서술("증강이 D_high 를 넘는가")을 직접 보여 주는 형태. D_high
     막대는 정의상 0 이라 그리지 않는다. D_low 의 -0.04~-0.07 이 축을 지배해 증강 6개의
     ±0.01 차이가 눌리므로, D_low 까지 뺀 delta_aug 모드도 함께 낸다(축이 ±0.015 로 잡힘).

폰트 9pt 이상(눈금·축 라벨·범례 전부), PDF 폰트 embed(fonttype 42). 폭은 단폭 86mm /
양단 178mm 두 가지.

    python -m src.analysis.post_missrate_group_bars_paper
    python -m src.analysis.post_missrate_group_bars_paper --groups high --layouts 2x2 --modes delta delta_aug

출력: outputs/analysis/missrate_group_performance/figs/paper/
      missrate_group_bars_paper_{target}_{group}_{4x2|2x2}_{abs|delta|delta_aug}_{single|double}.{pdf,png}
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from .. import paths

MM = 1 / 25.4
WIDTHS = {"single": 86 * MM, "double": 178 * MM}
LAYOUTS = {
    "4x2": [("accuracy", "Accuracy"), ("f1", "F1"), ("auroc", "AUROC"), ("auprc", "AUPRC")],
    "2x2": [("auroc", "AUROC"), ("auprc", "AUPRC")],
}
MODELS = [("mtm", "MTM"), ("coformer", "CoFormer")]
TARGET_NAME = {"phq9": "PHQ-9", "gad7": "GAD-7"}
REF = "high_missing"

CONDITIONS = [
    ("low_missing", "D_low"),
    ("high_missing", "D_high"),
    ("augmented_uniform", "+uni"),
    ("augmented_age", "+age"),
    ("augmented_age_sex", "+age,sex"),
    ("augmented_full", "+full"),
    ("augmented_rate_only", "+rate"),
]
# 흑백 스타일: (face, hatch). 회색 5단계는 L* 간격이 고르게 벌어지도록 골랐다.
STYLE = {
    "low_missing": ("#ffffff", "////"),
    "high_missing": ("#000000", None),
    "augmented_uniform": ("#3b3b3b", None),
    "augmented_age": ("#606060", None),
    "augmented_age_sex": ("#868686", None),
    "augmented_full": ("#adadad", None),
    "augmented_rate_only": ("#d6d6d6", None),
}
EDGE = "#000000"
FS = 9            # 최소 폰트(눈금)
FS_LABEL = 9      # 축 라벨
FS_TITLE = 10     # 열 제목 / 그림 제목


def _load(in_dir: Path) -> pd.DataFrame:
    path = in_dir / "missrate_group_performance_seed_level_all.csv"
    if not path.exists():
        raise SystemExit(f"[!] {path} 없음 — post_missrate_group_performance 를 먼저 실행할 것")
    return pd.read_csv(path)


def _agg(d: pd.DataFrame, group: str, mode: str) -> pd.DataFrame:
    """조건별 mean/std. delta 는 같은 seed 의 REF 값을 뺀 뒤 집계(짝지은 차이)."""
    conds = [c for c, _ in CONDITIONS]
    metrics = [m for m, _ in LAYOUTS["4x2"]]
    s = d[(d.missrate_group == group) & d.condition.isin(conds)].copy()
    if mode.startswith("delta"):
        ref = (s[s.condition == REF].set_index(["model", "target", "seed"])[metrics])
        key = pd.MultiIndex.from_frame(s[["model", "target", "seed"]])
        s[metrics] = s[metrics].values - ref.reindex(key).values
        s = s[s.condition != REF]
    if mode == "delta_aug":
        s = s[s.condition != "low_missing"]
    g = s.groupby(["model", "target", "condition"])[metrics].agg(["mean", "std"])
    g.columns = [f"{m}_{st}" for m, st in g.columns]
    return g.reset_index()


def _ylim(vals, errs, extra=()):
    v, e = np.asarray(vals, float), np.nan_to_num(np.asarray(errs, float))
    lo, hi = np.nanmin(v - e), np.nanmax(v + e)
    for z in extra:
        lo, hi = min(lo, z), max(hi, z)
    pad = max(0.15 * (hi - lo), 0.005)
    return lo - pad, hi + pad


def draw(agg: pd.DataFrame, target: str, layout: str, mode: str, width: str, out_base: Path):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": FS, "pdf.fonttype": 42, "ps.fonttype": 42,
        "axes.edgecolor": "#000000", "axes.linewidth": 0.7,
        "hatch.linewidth": 0.6, "hatch.color": "#000000",
    })
    metrics = LAYOUTS[layout]
    drop = {"abs": set(), "delta": {REF}, "delta_aug": {REF, "low_missing"}}[mode]
    conds = [c for c, _ in CONDITIONS if c not in drop]
    labels = [lab for c, lab in CONDITIONS if c in conds]
    x = np.arange(len(conds))
    nrow, ncol = len(metrics), len(MODELS)
    fig_w = WIDTHS[width]
    # 패널 높이: 단폭은 폭이 좁아 세로를 조금 더 줘야 막대 차이가 읽힌다.
    row_h = {"single": 1.25, "double": 1.45}[width]
    fig_h = row_h * nrow + 0.75   # x 라벨(기울임) + 제목 몫
    fig, axes = plt.subplots(nrow, ncol, figsize=(fig_w, fig_h), sharex=True, squeeze=False,
                             layout="constrained")
    fig.get_layout_engine().set(h_pad=0.03, w_pad=0.06, hspace=0.04, wspace=0.02)

    for ri, (mcol, mname) in enumerate(metrics):
        for ci, (model, model_name) in enumerate(MODELS):
            ax = axes[ri][ci]
            s = agg[(agg.model == model) & (agg.target == target)].set_index("condition")
            vals = [s.loc[c, f"{mcol}_mean"] if c in s.index else np.nan for c in conds]
            errs = [s.loc[c, f"{mcol}_std"] if c in s.index else np.nan for c in conds]
            bars = ax.bar(x, vals, 0.62, yerr=errs, capsize=2,
                          color=[STYLE[c][0] for c in conds], edgecolor=EDGE, linewidth=0.7,
                          error_kw={"elinewidth": 0.8, "ecolor": "#000000", "capthick": 0.8},
                          zorder=3)
            for b, c in zip(bars, conds):
                if STYLE[c][1]:
                    b.set_hatch(STYLE[c][1])
            if mode.startswith("delta"):
                # y=0 이 곧 D_high. 라벨은 y축 "ΔAUROC" + 그림 제목 "(Δ = value − D_high)" 로
                # 대신한다 — 축 안에 글자를 넣으면 막대와 겹치고, 긴 y 라벨은 패널 높이를 넘긴다.
                ax.axhline(0, color="#000000", lw=0.9, zorder=2)
                lo, hi = _ylim(vals, errs, extra=(0,))
                ax.set_ylim(lo, hi)
            else:
                lo, hi = _ylim(vals, errs)
                ax.set_ylim(lo, hi)
                if mcol == "auroc" and lo <= 0.5 <= hi:
                    ax.axhline(0.5, color="#000000", lw=0.7, ls=(0, (4, 3)), zorder=2)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
            ax.tick_params(axis="y", labelsize=FS, length=2.5, width=0.7)
            ax.tick_params(axis="x", length=0)
            ax.grid(axis="y", color="#d0d0d0", lw=0.6, zorder=0)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            if ri == 0:
                ax.set_title(model_name, fontsize=FS_TITLE, weight="bold", pad=4)
            if ci == 0:
                ylab = f"Δ{mname}" if mode.startswith("delta") else mname
                ax.set_ylabel(ylab, fontsize=FS_LABEL, weight="bold", labelpad=3)
            if ri == nrow - 1:
                ax.set_xticks(x)
                # 단폭 패널(약 1.3in)에 9pt 라벨 7개: 40° 면 이웃과 겹쳐 60° 로 세운다.
                ax.set_xticklabels(labels, rotation=60, ha="right", rotation_mode="anchor",
                                   fontsize=FS)

    head = TARGET_NAME.get(target, target)
    if mode.startswith("delta"):
        head += "  (Δ = value − D_high)"
    fig.suptitle(head, fontsize=FS_TITLE, weight="bold")
    fig.align_ylabels(axes[:, 0])
    out_base.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        p = out_base.with_suffix(f".{ext}")
        plt.savefig(p, dpi=300)
        print(f"  saved: {p}")
    plt.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets", nargs="+", default=["phq9", "gad7"])
    ap.add_argument("--groups", nargs="+", default=["high", "low"], choices=["low", "high", "all"])
    ap.add_argument("--layouts", nargs="+", default=list(LAYOUTS), choices=list(LAYOUTS))
    ap.add_argument("--modes", nargs="+", default=["abs", "delta", "delta_aug"],
                    choices=["abs", "delta", "delta_aug"])
    ap.add_argument("--widths", nargs="+", default=list(WIDTHS), choices=list(WIDTHS))
    ap.add_argument("--in_dir", default=None)
    a = ap.parse_args()

    in_dir = (Path(a.in_dir) if a.in_dir
              else paths.OUTPUTS_ROOT / "analysis" / "missrate_group_performance")
    d = _load(in_dir)
    out_dir = in_dir / "figs" / "paper"
    for group in a.groups:
        for mode in a.modes:
            agg = _agg(d, group, mode)
            for t in a.targets:
                for layout in a.layouts:
                    for width in a.widths:
                        name = f"missrate_group_bars_paper_{t}_{group}_{layout}_{mode}_{width}"
                        draw(agg, t, layout, mode, width, out_dir / name)


if __name__ == "__main__":
    main()
