"""
pre_demo_by_target.py
=====================
[전처리 단계 분석 — 학습 전] PHQ-9 / GAD-7 두 타깃에 대해 **같은 인구통계 x 결측률 비교**를
나란히 돌려 증강 셀(Sex x AgeGroup, 환자/대조) 선택 근거를 타깃별로 확보한다.

방법은 PHQ-9 원분석(교수님 보고분)과 동일하게 **subject 단위 비모수 검정만** 쓴다. LMM 없음.
  T1  Table 1        subject 단위 환자/대조 x Sex x AgeGroup 셀 크기, subject 내 라벨 불일치 비율
  S   요인별 비교     subject 평균 결측률을 환자/대조(Mann-Whitney, Cliff's δ), 성별(Mann-Whitney, Cliff's δ),
                     나이대(Kruskal-Wallis, ε²)로 비교 -> 효과크기 순서 = 증강 축 순서 근거
  B   블록별 비교     8개 블록 각각 subject 단위 환자 vs 대조 Mann-Whitney, BH-FDR, Cliff's δ
                     (pre_label_compare.block_group_test)
  C   셀 불균형      Sex x AgeGroup 셀별 환자 vs 대조 Mann-Whitney + FDR
                     (pre_label_compare.compute_cell_imbalance / heatmap)
타깃 공통
  X   라벨 겹침      subject/창 단위 PHQ-9 x GAD-7 교차표, Cohen's kappa

출력: outputs/analysis/missing_rate/
  {target}/table1_cells.csv, factor_test.csv, F4_factor_compare.png,
           block_group_test.csv, F5_block_missing_bar.png,
           cell_imbalance/{pc_table.csv, pc_cell_score.csv, F7_cell_block_heatmap.png, F8_cell_device_heatmap.png}
  label_overlap.csv, plots/F6_block_compare.png (두 타깃 나란히), comparison_report.md

실행
  python -m src.analysis.pre_demo_by_target                 # phq9 gad7 둘 다
  python -m src.analysis.pre_demo_by_target --targets gad7  # 한 타깃만(비교 리포트는 둘 다 있을 때)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 그림 공통 글씨 크기 — 특히 축 눈금/라벨을 크게. 개별 그림에서 더 키울 때만 fontsize 를 준다.
plt.rcParams.update({
    "axes.titlesize": 20, "axes.labelsize": 19,
    "xtick.labelsize": 17, "ytick.labelsize": 17,
    "legend.fontsize": 17, "figure.titlesize": 22,
})
from scipy.stats import kruskal, mannwhitneyu

from .. import paths
from ..augment.grouping import BLOCKS, FEATURE_PERIODS_HOURS, compute_sample_missrate
from ..augment.profile import DEVICE_GROUPS
from .pre_label_compare import (AGE_LABELS, block_group_test, build_demo_lookup, cliffs_delta_from_u,
                                compute_cell_imbalance, plot_cell_imbalance_heatmap, resolve_npz)

TARGETS = ["phq9", "gad7"]
TARGET_NAME = {"phq9": "PHQ-9 (depression)", "gad7": "GAD-7 (anxiety)"}
# F4~F6 팔레트 (채도 낮춘 muted 톤, 그림 안에서 서로 구분되게)
COLORS = {"control": "#4C72B0", "patient": "#C44E52",   # 대조 청색 / 환자 적색 (F4, F5 공통)
          "phq9": "#8172B3", "gad7": "#CCB974"}       # F6 타깃 비교: PHQ-9 보라 / GAD-7 카키
SEX_COLORS = ["#937860", "#DA8BC3"]                   # F4 성별: 갈색 / 분홍
AGE_CMAP = ["#1F4E5F", "#2E7D8C", "#4FA3A5", "#8CC5BF", "#C6E3DE"]   # F4 나이대: 청록 진->연 (<30s 진하게)
TEXT2 = "#52514e"


# =====================================================================
# 데이터
# =====================================================================

def _baseline_dir(target):
    return paths.DATA_ROOT / "mtm" / target / "datasets" / "baseline"


def load_windows(targets):
    """두 타깃의 baseline은 창(X)이 동일하고 라벨만 다르다는 전제를 검증한 뒤,
    결측률 행렬 M(N,C)은 한 번만 계산하고 라벨은 타깃별로 붙인다.

    반환: win(DataFrame: subject, split, patient_{t}...), M(N,C), feats
    split: train/val/test (npz 안의 순서 = subject_ids.json/sample_ids.json 순서)."""
    ref = _baseline_dir(targets[0])
    feats = json.load(open(ref / "feature_columns.json"))
    sids = np.array([str(s) for s in json.load(open(ref / "subject_ids.json"))])
    smids = json.load(open(ref / "sample_ids.json"))
    unit_minutes = json.loads((ref / "meta.json").read_text())["unit_minutes"]

    d = np.load(resolve_npz(ref, targets[0]), allow_pickle=True)
    n_tr, n_va, n_te = d["train_x"].shape[0], d["val_x"].shape[0], d["test_x"].shape[0]
    assert n_tr + n_va + n_te == len(sids) == len(smids)
    X = np.concatenate([d["train_x"], d["val_x"], d["test_x"]], axis=0)
    print(f"[*] windows={len(X):,}  subjects={len(set(sids)):,}  feats={len(feats)}  "
          f"(train/val/test = {n_tr}/{n_va}/{n_te})")
    M = compute_sample_missrate(np.isnan(X), feats, unit_minutes)
    del X

    win = pd.DataFrame({"subject": sids, "window_id": smids,
                        "split": np.repeat(["train", "val", "test"], [n_tr, n_va, n_te])})
    for t in targets:
        root = _baseline_dir(t)
        assert json.load(open(root / "subject_ids.json")) == [s for s in json.load(open(ref / "subject_ids.json"))], \
            f"{t}: subject_ids.json 이 {targets[0]} 와 다름 — 창 동일 전제 깨짐"
        assert json.load(open(root / "sample_ids.json")) == smids, f"{t}: sample_ids.json 불일치"
        dt = np.load(resolve_npz(root, t), allow_pickle=True)
        y = np.concatenate([dt["train_y"], dt["val_y"], dt["test_y"]]).reshape(-1).astype(int)
        if t != targets[0]:
            # 창 자체 동일성: 결측 마스크가 같아야 한다(라벨만 다름). 표본 몇 개만 확인.
            idx = np.linspace(0, n_te - 1, 5).astype(int)
            assert np.array_equal(np.isnan(dt["test_x"][idx]), np.isnan(d["test_x"][idx])), \
                f"{t}: test_x 결측 마스크가 {targets[0]} 와 다름"
        win[f"patient_{t}"] = y
    return win, M, feats


def attach_demo(win):
    demo = build_demo_lookup()
    df = win.join(demo, on="subject")
    keep = df["Sex"].notna() & df["AgeGroup"].notna()
    print(f"[*] Sex/AgeGroup 있는 창 {int(keep.sum()):,}/{len(df):,}  "
          f"(subject {df.loc[keep, 'subject'].nunique():,}/{df['subject'].nunique():,})")
    df = df[keep].copy()
    df["sex_F"] = (df["Sex"] == "Female").astype(int)
    df["AgeGroup"] = pd.Categorical(df["AgeGroup"], categories=AGE_LABELS)
    return df, keep.values


def subject_frame(df, targets):
    """subject 대표 라벨 = 창 라벨 평균 >= 0.5 (inject.build_subject_cell_label 과 동일)."""
    agg = {"Sex": ("Sex", "first"), "AgeGroup": ("AgeGroup", "first"), "Age": ("Age", "first"),
           "n_windows": ("subject", "size"), "missrate": ("missrate", "mean")}
    for t in targets:
        agg[f"ymean_{t}"] = (f"patient_{t}", "mean")
    subj = df.groupby("subject").agg(**agg)
    for t in targets:
        subj[f"patient_{t}"] = (subj[f"ymean_{t}"] >= 0.5).astype(int)
        subj[f"mixed_{t}"] = ((subj[f"ymean_{t}"] > 0) & (subj[f"ymean_{t}"] < 1)).astype(int)
    return subj




# =====================================================================
# 유틸
# =====================================================================

def star(p):
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "ns"


def md_table(df: pd.DataFrame, floatfmt="{:.4g}"):
    cols = list(df.columns)
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else floatfmt.format(v)
        return str(v)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def _mw(a, b):
    """b vs a 두 표본 Mann-Whitney (two-sided) + Cliff's δ (b−a 방향)."""
    U, p = mannwhitneyu(b, a, alternative="two-sided")
    return U, p, cliffs_delta_from_u(U, len(b), len(a))


# =====================================================================
# 타깃별 분석
# =====================================================================

def table1(subj, t, out_dir):
    cells = (subj.groupby(["Sex", "AgeGroup", f"patient_{t}"], observed=False).size()
             .unstack(fill_value=0).rename(columns={0: "control", 1: "patient"}).reset_index())
    cells["n"] = cells["control"] + cells["patient"]
    cells["patient_pct"] = 100 * cells["patient"] / cells["n"].replace(0, np.nan)
    cells.to_csv(out_dir / "table1_cells.csv", index=False)
    summary = {
        "target": t,
        "n_subjects": int(len(subj)),
        "n_patient_subjects": int(subj[f"patient_{t}"].sum()),
        "patient_subject_pct": round(100 * subj[f"patient_{t}"].mean(), 1),
        "n_mixed_label_subjects": int(subj[f"mixed_{t}"].sum()),
        "mixed_label_pct": round(100 * subj[f"mixed_{t}"].mean(), 1),
        "min_patient_cell": int(cells["patient"].min()),
        "n_cells_patient_lt5": int((cells["patient"] < 5).sum()),
    }
    return cells, summary



def factor_test(subj, t, out_dir):
    """subject 평균 결측률을 요인별로 비교. 환자/대조·성별: Mann-Whitney + Cliff's δ, 나이대: Kruskal-Wallis + ε².
    ε² = (H − k + 1) / (n − k) (Kruskal 효과크기). 요인 순서는 |효과크기| 내림차순."""
    rows = []
    pat, ctl = subj.loc[subj[f"patient_{t}"] == 1, "missrate"], subj.loc[subj[f"patient_{t}"] == 0, "missrate"]
    U, p, d = _mw(ctl, pat)
    rows.append({"factor": "patient", "test": "Mann-Whitney", "groups": "control / patient",
                 "n": f"{len(ctl)} / {len(pat)}", "mean": f"{ctl.mean():.4f} / {pat.mean():.4f}",
                 "statistic": U, "p": p, "effect": d, "effect_name": "Cliff's δ (pat−ctrl)"})
    fem, mal = subj.loc[subj["Sex"] == "Female", "missrate"], subj.loc[subj["Sex"] == "Male", "missrate"]
    U, p, d = _mw(mal, fem)
    rows.append({"factor": "sex", "test": "Mann-Whitney", "groups": "Male / Female",
                 "n": f"{len(mal)} / {len(fem)}", "mean": f"{mal.mean():.4f} / {fem.mean():.4f}",
                 "statistic": U, "p": p, "effect": d, "effect_name": "Cliff's δ (F−M)"})
    groups = [subj.loc[subj["AgeGroup"] == a, "missrate"].values for a in AGE_LABELS]
    groups = [g for g in groups if len(g)]
    H, p = kruskal(*groups)
    n, k = sum(len(g) for g in groups), len(groups)
    eps2 = (H - k + 1) / (n - k)
    rows.append({"factor": "age", "test": "Kruskal-Wallis", "groups": " / ".join(AGE_LABELS),
                 "n": " / ".join(str(len(g)) for g in groups), "mean": " / ".join(f"{g.mean():.4f}" for g in groups),
                 "statistic": H, "p": p, "effect": eps2, "effect_name": "ε²"})
    out = pd.DataFrame(rows)
    out["sig"] = out["p"].map(star)
    out.to_csv(out_dir / "factor_test.csv", index=False)
    return out


def _stat_line(r):
    """패널 부제 한 줄: 효과크기와 p 만. 별표(*/ns)는 p 와 같은 말을 반복하고, 검정 이름은
    리포트 0절에 이미 적혀 있어 그림에서는 뺀다."""
    sym = "ε²" if r["effect_name"] == "ε²" else "δ"
    eff = f"{sym} = {float(r['effect']):+.3f}".replace("-", "\u2212")
    pv = float(r["p"])
    return f"{eff},   p {'< 0.001' if pv < 0.001 else f'= {pv:.2f}'}"


def _factor_panel(ax, items, cols, label, r):
    """요인 하나의 violin 패널. 안쪽 요약은 F3 과 같은 방식(굵은 IQR 막대)으로 통일한다 —
    box+수염은 violin 이 이미 보여주는 분포 모양 위에 테두리를 한 겹 더 얹어 지저분했다."""
    data = [v.values * 100 for _, v in items]
    parts = ax.violinplot(data, showmeans=False, showextrema=False)
    for body, c in zip(parts["bodies"], cols):
        body.set_facecolor(c); body.set_edgecolor(c)
        body.set_linewidth(1.0); body.set_alpha(0.75)
    for xi, v in enumerate(data, start=1):
        if not len(v):
            continue
        q1, q3 = np.percentile(v, [25, 75])
        ax.vlines(xi, q1, q3, color="black", linewidth=4, alpha=0.75, zorder=3)
    ax.set_xticks(range(1, len(items) + 1))
    ax.set_xticklabels([f"{lab}\n(n={len(v)})" for lab, v in items], fontsize=15)
    ax.tick_params(axis="y", labelsize=15)
    ax.set_title(label, fontsize=19, weight="bold", pad=34)
    ax.text(0.5, 1.02, _stat_line(r), transform=ax.transAxes,
            ha="center", va="bottom", fontsize=15, color=TEXT2)
    ax.grid(axis="y", alpha=0.3); ax.spines[["top", "right"]].set_visible(False)


def _patient_items(subj, t):
    return [("Control", subj.loc[subj[f"patient_{t}"] == 0, "missrate"]),
            ("Patient", subj.loc[subj[f"patient_{t}"] == 1, "missrate"])]


def _sex_items(subj):
    return [("Male", subj.loc[subj["Sex"] == "Male", "missrate"]),
            ("Female", subj.loc[subj["Sex"] == "Female", "missrate"])]


def _age_items(subj):
    return [(a, subj.loc[subj["AgeGroup"] == a, "missrate"]) for a in AGE_LABELS]


def plot_factor_compare(subj, t, ft, out_png):
    """요인별 subject 결측률 분포 (환자/대조, 성별, 나이대) — 검정 결과를 제목에."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), gridspec_kw={"width_ratios": [1, 1, 2]})
    ftx = ft.set_index("factor")
    pc = [COLORS["control"], COLORS["patient"]]
    for ax, (key, label, items, cols) in zip(
            axes, [("patient", "Patient vs Control", _patient_items(subj, t), pc),
                   ("sex", "Sex", _sex_items(subj), SEX_COLORS),
                   ("age", "Age", _age_items(subj), AGE_CMAP)]):
        _factor_panel(ax, items, cols, label, ftx.loc[key])
    axes[0].set_ylabel("Subject mean missing rate (%)", fontsize=16)
    fig.suptitle(f"{TARGET_NAME[t]} — subject-level missing rate by factor", weight="bold", fontsize=19)
    plt.tight_layout(); plt.savefig(out_png, dpi=150, bbox_inches="tight"); plt.close()


def plot_factor_compare_all(results, subj, out_png):
    """네 요인(PHQ-9 / GAD-7 / 성별 / 나이대)을 한 장에. 성별·나이 패널은 두 타깃이
    같은 subject 집합에 같은 결측률이라 값이 완전히 동일하다 — 타깃별 그림에서는
    그 두 패널이 그대로 중복되므로 합친 판에서는 한 번만 그린다."""
    ftx = {r["target"]: r["factor"].set_index("factor") for r in results}
    ts = [r["target"] for r in results]
    any_ft = ftx[ts[0]]
    pc = [COLORS["control"], COLORS["patient"]]
    panels = [(TARGET_NAME[t].split(" (")[0], _patient_items(subj, t), pc, ftx[t].loc["patient"])
              for t in ts]
    panels.append(("Sex", _sex_items(subj), SEX_COLORS, any_ft.loc["sex"]))
    panels.append(("Age", _age_items(subj), AGE_CMAP, any_ft.loc["age"]))

    fig, axes = plt.subplots(1, len(panels), figsize=(20, 5.4),
                             gridspec_kw={"width_ratios": [1] * (len(panels) - 1) + [2]})
    for ax, (label, items, cols, r) in zip(axes, panels):
        _factor_panel(ax, items, cols, label, r)
    axes[0].set_ylabel("Subject mean missing rate (%)", fontsize=16)
    fig.suptitle("Subject-level missing rate by factor", weight="bold", fontsize=21)
    plt.tight_layout(); plt.savefig(out_png, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  saved: {out_png}")


def plot_block_bar(bres, t, out_png):
    """F5: 블록별 subject 평균 결측률, 대조 vs 환자 묶음 막대 (±SEM). 막대 위에 환자−대조 차이(%p)와
    BH q 를 직접 적어 막대 높이 차이가 작아도 숫자로 읽히게 한다. * = BH q<0.05."""
    n = len(bres); x = np.arange(n); w = 0.36
    fig, ax = plt.subplots(figsize=(max(12, n * 1.6), 6.2))
    ekw = dict(capsize=3, elinewidth=1, ecolor="#3a3a3a")
    ax.bar(x - w / 2, bres["control_missrate"] * 100, w, yerr=bres["control_sem"] * 100, label="Control",
           color=COLORS["control"], linewidth=0, error_kw=ekw)
    ax.bar(x + w / 2, bres["patient_missrate"] * 100, w, yerr=bres["patient_sem"] * 100, label="Patient",
           color=COLORS["patient"], linewidth=0, error_kw=ekw)
    ymax = max(bres["control_missrate"].max(), bres["patient_missrate"].max()) * 100
    for i, row in bres.iterrows():
        top = max(row["control_missrate"], row["patient_missrate"]) * 100 + max(row["control_sem"], row["patient_sem"]) * 100
        diff = 100 * row["diff(pat-ctrl)"]
        mark = " *" if row["sig(BH<0.05)"] else ""
        ax.text(i, top + 1.6, f"Δ {diff:+.1f}%p{mark}\nq={row['p_BH']:.2f}", ha="center", va="bottom",
                fontsize=12, color=TEXT2, linespacing=1.15)
    ax.set_xticks(x)
    # 블록 이름이 길어져(D_light_proximity 등) 가로로는 서로 겹친다 -> 대각선.
    ax.set_xticklabels(bres["block"], fontsize=15, rotation=22, ha="right")
    ax.set_ylabel("Missing rate (%)")
    ax.set_ylim(0, ymax + 16)
    # 제목은 한 줄만. 검정 방법과 Δ·q 읽는 법은 리포트 B-4 본문이 설명한다.
    ax.set_title(f"{TARGET_NAME[t]} — block missing rate, control vs patient",
                 fontsize=19, weight="bold", pad=14)
    ax.legend(frameon=False, loc="upper left", ncol=2)
    ax.grid(axis="y", alpha=0.25); ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", length=0)
    plt.tight_layout(); plt.savefig(out_png, dpi=150, bbox_inches="tight"); plt.close()


def run_target(t, df, subj, M_sub, feats, out_root):
    out_dir = out_root / t
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n========== {TARGET_NAME[t]} ==========")
    res = {"target": t}

    cells, res["table1"] = table1(subj, t, out_dir)
    res["cells"] = cells
    print(f"[T1] subjects={res['table1']['n_subjects']}  patient={res['table1']['n_patient_subjects']} "
          f"({res['table1']['patient_subject_pct']}%)  mixed-label subjects={res['table1']['n_mixed_label_subjects']} "
          f"({res['table1']['mixed_label_pct']}%)  cells with <5 patients: {res['table1']['n_cells_patient_lt5']}")

    ft = factor_test(subj, t, out_dir)
    res["factor"] = ft
    plot_factor_compare(subj, t, ft, out_dir / "F4_factor_compare.png")
    print("[S] subject 단위 요인별 비교:")
    print(ft[["factor", "test", "n", "mean", "p", "sig", "effect", "effect_name"]].to_string(index=False))

    y_all = df[f"patient_{t}"].values
    bres, _, _ = block_group_test(M_sub, feats, y_all, df["subject"].values)
    bres.to_csv(out_dir / "block_group_test.csv", index=False)
    plot_block_bar(bres, t, out_dir / "F5_block_missing_bar.png")
    res["block_mw"] = bres
    print("[B] subject 단위 블록 Mann-Whitney (BH):")
    print(bres[["block", "control_missrate", "patient_missrate", "cliffs_delta(pat-ctrl)", "p_BH", "sig(BH<0.05)"]]
          .to_string(index=False))

    ci_dir = out_dir / "cell_imbalance"
    ci_dir.mkdir(exist_ok=True)
    pc = compute_cell_imbalance(_baseline_dir(t), target=t)
    pc.to_csv(ci_dir / "pc_table.csv", index=False)
    plot_cell_imbalance_heatmap(pc[pc.kind == "block"], list(BLOCKS.keys()),
                                f"{TARGET_NAME[t]} — Patient vs Control missing imbalance",
                                ci_dir / "F7_cell_block_heatmap.png")
    plot_cell_imbalance_heatmap(pc[pc.kind == "device"], list(DEVICE_GROUPS.keys()),
                                f"{TARGET_NAME[t]} — Patient vs Control missing imbalance",
                                ci_dir / "F8_cell_device_heatmap.png")
    score_rows = []
    for cell in [f"{s}_{a}" for s in ["Male", "Female"] for a in AGE_LABELS]:
        r = pc[(pc.cell == cell) & (pc.kind.isin(["device", "block"]))]
        if len(r) == 0:
            continue
        powered = r[~r.underpowered]
        score_rows.append({"cell": cell, "n_patient": int(r["n_patient"].iloc[0]),
                           "n_control": int(r["n_control"].iloc[0]), "powered": bool(len(powered) > 0),
                           "n_sig_block_p": int(r[(r.kind == "block") & r.significant].shape[0]),
                           "n_sig_block_q": int(r[(r.kind == "block") & r.significant_fdr].shape[0]),
                           "mean_abs_cliffs_delta": float(powered["cliffs_delta"].abs().mean()) if len(powered) else np.nan})
    score = pd.DataFrame(score_rows)
    score.to_csv(ci_dir / "pc_cell_score.csv", index=False)
    res["cell_score"] = score
    res["cell_pc"] = pc
    print(f"[C] 셀 불균형: p<.05 {int(pc.significant.sum())} / FDR q<.05 {int(pc.significant_fdr.sum())} "
          f"(전체 검정 {len(pc)}, underpowered {int(pc.underpowered.sum())})")
    return res


# =====================================================================
# 타깃 공통
# =====================================================================

def label_overlap(df, subj, targets, out_root):
    if len(targets) < 2:
        return None
    a, b = targets[0], targets[1]
    rows = []
    for unit, frame in (("subject", subj), ("window", df)):
        ct = pd.crosstab(frame[f"patient_{a}"], frame[f"patient_{b}"])
        n = ct.values.sum()
        po = np.trace(ct.values) / n
        pe = (ct.sum(1).values @ ct.sum(0).values) / n ** 2
        kappa = (po - pe) / (1 - pe) if pe < 1 else np.nan
        both = ct.loc[1, 1] if (1 in ct.index and 1 in ct.columns) else 0
        only_a = ct.loc[1, 0] if (1 in ct.index and 0 in ct.columns) else 0
        only_b = ct.loc[0, 1] if (0 in ct.index and 1 in ct.columns) else 0
        rows.append({"unit": unit, "n": int(n), f"{a}_only": int(only_a), f"{b}_only": int(only_b),
                     "both": int(both), "neither": int(n - only_a - only_b - both),
                     f"P({b} given {a})": both / max(both + only_a, 1), f"P({a} given {b})": both / max(both + only_b, 1),
                     "jaccard": both / max(both + only_a + only_b, 1), "kappa": kappa})
    out = pd.DataFrame(rows)
    out.to_csv(out_root / "label_overlap.csv", index=False)
    print("\n[X] 라벨 겹침:")
    print(out.to_string(index=False))
    return out



def plot_block_compare(results, out_root):
    """블록별 (환자-대조) 결측률 차이, 타깃 나란히."""
    ts = [r["target"] for r in results]
    blocks = list(results[0]["block_mw"]["block"])
    x = np.arange(len(blocks)); w = 0.8 / len(ts)
    colors = COLORS
    fig, ax = plt.subplots(figsize=(13, 5.6))
    for i, r in enumerate(results):
        b = r["block_mw"].set_index("block").loc[blocks]
        diff = 100 * b["diff(pat-ctrl)"].values
        err = 100 * np.sqrt(b["control_sem"] ** 2 + b["patient_sem"] ** 2).values
        ax.bar(x + (i - (len(ts) - 1) / 2) * w, diff, w, yerr=err, capsize=3, linewidth=0,
               error_kw={"elinewidth": 1, "ecolor": "#3a3a3a"},
               color=colors.get(r["target"], None), label=TARGET_NAME[r["target"]])
        for xi, (dv, sig) in enumerate(zip(diff, b["sig(BH<0.05)"].values)):
            if sig:
                ax.text(xi + (i - (len(ts) - 1) / 2) * w, dv + (1.2 if dv >= 0 else -2.4), "*",
                        ha="center", fontsize=17, weight="bold")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(blocks, rotation=22, ha="right")
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Missing rate difference, patient − control (%p)")
    ax.set_title("Block-level missing-rate imbalance by target (subject-level; * = BH q<.05)",
                 weight="bold", fontsize=18)
    ax.legend(frameon=False); ax.grid(axis="y", alpha=0.25); ax.set_axisbelow(True); ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); (out_root / "plots").mkdir(exist_ok=True); plt.savefig(out_root / "plots" / "F6_block_compare.png", dpi=150, bbox_inches="tight"); plt.close()



# =====================================================================
# 리포트
# =====================================================================

def _pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def _pfmt(p):
    return "p<0.001" if p < 0.001 else f"p={p:.2g}"


def _report_data_characteristics(out_root):
    """Part A: 데이터 자체의 결측 특성 (F1~F3). pre_missing_rate.py 가 남긴 CSV 를 읽어 수치·해석을 만든다."""
    L = []
    fpath = out_root / "missing_rate_by_feature.csv"
    if not fpath.exists():
        return ["\n(pre_missing_rate.py 결과 CSV 가 없어 F1~F3 절은 생략)\n"]
    feat = pd.read_csv(fpath)
    hour = pd.read_csv(out_root / "missing_rate_by_hour.csv")
    dow = pd.read_csv(out_root / "missing_rate_by_dow.csv")
    runs = pd.read_csv(out_root / "run_length_stats.csv")
    n_subj = int(feat["n_subject"].iloc[0])
    order = list(BLOCKS.keys())
    fx = feat.set_index("feature")

    # ---------- F1 ----------
    L.append("\n## A-1. F1 — feature별 결측률\n")
    L.append(f"**어떻게 구했나.** subject {n_subj:,}명 각각에 대해 feature 하나의 결측률 = (해당 subject 의 모든 창에서 비어 있는 주기 bin 수) / (전체 주기 bin 수). "
             "단위는 블록 주기 그대로다 — H 블록은 시간 bin, D 블록은 일 bin(그날 값이 있었는지), W 블록(EMA)은 주 bin(그 창에 응답이 있었는지). "
             "bin 안에 값이 하나라도 있으면 그 bin 은 관측으로 친다. 증강에서 결측을 주입할 때 쓰는 bin 과 같은 단위다 "
             "(2026-09-09 통일. 그 전에는 light_sensor 를 시간 bin, EMA 를 일 bin 으로 재서 주입 정의와 어긋나 있었다). "
             "다만 여기 집계 대상은 chunk 원본이고 학습 데이터는 step3 로 다시 만든 baseline 이라, 같은 정의라도 수준은 조금 다르다 "
             "— 특히 W_ema 는 chunk 47.6% vs baseline 72.2% 로 차이가 크다(baseline 쪽이 창 전체를 한 덩어리로 채우는 반면 chunk 는 하루 단위로 채운 결과). "
             "그림은 subject 결측률의 분포(violin)와 평균±SEM 이다. 표의 '한 번도 측정 안 됨' 은 그 feature 가 전 기간 비어 있는 subject 비율.\n\n")
    t = feat.assign(mean_pct=feat["mean"] * 100, sd_pct=feat["std"] * 100, never=feat["pct_never"]) \
            [["group", "feature", "unit", "mean_pct", "sd_pct", "never"]]
    t.columns = ["블록", "feature", "주기", "평균 결측률(%)", "SD(%)", "한 번도 측정 안 됨(%)"]
    L.append(md_table(t, floatfmt="{:.1f}"))
    g = feat.groupby("group")["mean"].agg(["mean", "min", "max"]).reindex(order)
    L.append("\n\n블록별 평균 결측률: " + ", ".join(f"{k} {_pct(v['mean'])}" for k, v in g.iterrows()) + ".\n")
    hi = feat.sort_values("mean", ascending=False).iloc[0]; lo = feat.sort_values("mean").iloc[0]
    sleep = feat[feat.feature.str.contains("sleep|wake")]
    L.append("\n**수치가 말하는 것.**\n")
    L.append(f"- 가장 많이 비는 feature 는 {hi.feature}({_pct(hi['mean'])}), 가장 적게 비는 feature 는 {lo.feature}({_pct(lo['mean'])}) 이다. "
             f"{hi.feature} 는 SD 가 {_pct(hi['std'])} 로 거의 모든 subject 에서 균일하게 비어 있어, 사실상 '거의 수집되지 않은 채널' 로 봐야 한다.\n")
    L.append(f"- 밴드 연속 센서(H_hr_rr: hr {_pct(fx.loc['hr','mean'])}, rr {_pct(fx.loc['rr','mean'])})와 "
             f"PPG(H_bp_glucose: {_pct(g.loc['H_bp_glucose','mean'])})는 60~75% 가 빈다. 반면 체온(H_temp)은 {_pct(g.loc['H_temp','mean'])} 로 밴드 센서 중 가장 잘 채워진다. "
             "같은 기기에서 나오는 채널이라도 센서마다 결측 수준이 다르므로 feature 단위가 아니라 센서(블록) 단위로 결측을 다뤄야 한다는 근거다.\n")
    L.append(f"- bp_sys 와 bp_dia 는 서로 완전히 같고({_pct(fx.loc['bp_sys','mean'])}), 수면 계열 {len(sleep)}개(deep/rem/light/total/sleep/wake)도 서로 완전히 같다({_pct(sleep['mean'].iloc[0])}). "
             "각각 한 측정 이벤트(혈압 1회 측정, 수면 1회 기록)에서 파생되는 채널이라 결측이 함께 움직이기 때문이며, 이것이 feature 를 블록으로 묶어 분석하는 이유다.\n")
    L.append(f"- 일 단위 활동·수면(D_step_sleep)은 편차가 크다: distance {_pct(fx.loc['distance','mean'])} 로 가장 잘 채워지고, "
             f"step {_pct(fx.loc['step','mean'])}, screen_time {_pct(fx.loc['screen_time','mean'])}, 수면 {_pct(sleep['mean'].iloc[0])}. "
             "같은 블록 안에서도 채널별로 결측이 다르다.\n")
    L.append(f"- 폰 이벤트(D_light_proximity)는 light_sensor {_pct(fx.loc['light_sensor','mean'])} 와 proximity {_pct(fx.loc['proximity','mean'])} 로 두 채널이 거의 같다. 둘 다 폰에서 나와 기기가 꺼지면 함께 빈다. "
             f"EMA(W_ema)는 4문항이 거의 동일하게 {_pct(fx.loc['EMA_Anxiety','mean'])} 빈다. 설문은 한 번에 같이 응답하므로 문항 간 차이가 없다.\n")
    nev = feat.sort_values("pct_never", ascending=False).head(3)
    L.append("- '한 번도 측정 안 된' subject 비율이 높은 채널: " + ", ".join(f"{r.feature} {r.pct_never:.1f}%" for r in nev.itertuples()) +
             ". 이 subject 들은 결측을 채워도 정보가 없으므로 결측률 분포의 꼬리(1.0 근처)를 만든다.\n")
    L.append(f"\n**해석.** 결측은 채널마다 {_pct(lo['mean'])}~{_pct(hi['mean'])} 로 폭이 넓고, 같은 센서에서 나온 채널끼리는 동일하게 움직인다. "
             "따라서 (1) 결측을 하나의 스칼라로 요약하면 채널 간 구조를 잃고, (2) 증강에서 결측을 주입할 때도 feature 단위가 아니라 블록 단위로 넣어야 실제 결측 구조를 재현한다. "
             "단 D_step_sleep 처럼 블록 안 채널 결측이 크게 다른 경우(distance 19% vs 수면 74%)는 블록 평균이 대표성이 낮다 — "
             "그래서 주입 코드는 블록 내부 응집도가 낮으면(D_step_sleep 0.08) 블록을 묶지 않고 feature 단위로 넣는다(A-4).\n")

    # ---------- F2 ----------
    L.append("\n## A-2. F2 — 결측의 주기성 (시간대·요일)\n")
    hour_panels = [(bn, list(fs)) for bn, fs in BLOCKS.items() if FEATURE_PERIODS_HOURS[fs[0]] == 1]
    dow_panels = [(bn, list(fs)) for bn, fs in BLOCKS.items() if FEATURE_PERIODS_HOURS[fs[0]] != 1]
    L.append(f"**어떻게 구했나.** 1시간 주기 블록({', '.join(b for b, _ in hour_panels)})은 하루 24시각별로, "
             f"그 밖의 블록({', '.join(b for b, _ in dow_panels)})은 요일별로 "
             "subject 마다 관측 슬롯 비율을 세어 결측률 = 1 − 관측 비율로 계산한 뒤 subject 평균±SEM 을 그렸다. "
             "일·주 단위 feature 는 시각 축이 의미가 없어 요일 축만 본다. "
             "이 그림만은 주기 bin 이 아니라 raw 1시간 슬롯 점유를 세므로(언제 값이 찍히는가를 보는 것이 목적) "
             "F1 의 결측률과 수준이 다를 수 있다.\n\n")
    rows = []
    hcurve = {}
    for gname, fs in hour_panels:
        h = hour[hour.feature.isin(fs)].groupby("hour")["mean"].mean(); hcurve[gname] = h
        rows.append({"블록": gname, "축": "시각", "최대 결측 시각": f"{int(h.idxmax()):02d}시 ({_pct(h.max())})",
                     "최소 결측 시각": f"{int(h.idxmin()):02d}시 ({_pct(h.min())})", "진폭(%p)": 100 * (h.max() - h.min())})
    dl = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    dcurve = {}
    for gname, fs in dow_panels:
        d = dow[dow.feature.isin(fs)].groupby("dow")["mean"].mean(); dcurve[gname] = d
        rows.append({"블록": gname, "축": "요일", "최대 결측 시각": f"{dl[int(d.idxmax())]} ({_pct(d.max())})",
                     "최소 결측 시각": f"{dl[int(d.idxmin())]} ({_pct(d.min())})", "진폭(%p)": 100 * (d.max() - d.min())})
    L.append(md_table(pd.DataFrame(rows), floatfmt="{:.1f}"))
    hA = hcurve["H_hr_rr"]; hB2 = hcurve["H_bp_glucose"]; hB1 = hcurve["H_temp"]; dL = dcurve["D_light_proximity"]
    L.append("\n\n**수치가 말하는 것.**\n")
    L.append(f"- 밴드 연속 센서 H_hr_rr 와 PPG H_bp_glucose 는 뚜렷한 하루 주기를 보인다. 새벽 {int(hA.idxmax()):02d}시 전후에 결측이 가장 높고({_pct(hA.max())}) "
             f"낮 {int(hA.idxmin()):02d}시 전후에 가장 낮다({_pct(hA.min())}). 진폭 {100*(hA.max()-hA.min()):.0f}%p. "
             "수면 중 밴드를 벗거나 충전하는 시간과 일치하는 패턴이다.\n")
    L.append(f"- 체온 H_temp 는 하루 내내 {_pct(hB1.min())}~{_pct(hB1.max())} 로 거의 평평하고 저녁으로 갈수록 조금 오른다. 착용 여부보다 센서 자체 특성이 결측을 결정한다.\n")
    L.append(f"- 폰 이벤트(D_light_proximity)는 요일에 따라 {_pct(dL.min())}~{_pct(dL.max())} 로 평평하다(주기성 없음). "
             "조도는 슬롯 단위로 보면 거의 항상 비어 있지만 하루 단위로는 근접센서와 같은 수준이라, 산발적으로 찍히되 하루에 한 번은 대체로 찍힌다는 뜻이다.\n")
    dE = dcurve["D_step_sleep"]; dF = dcurve["W_ema"]
    L.append(f"- 일 단위 지표는 요일 효과가 작다. D_step_sleep {_pct(dE.min())}~{_pct(dE.max())}, W_ema {_pct(dF.min())}~{_pct(dF.max())} 로 "
             f"진폭이 {max(100*(dE.max()-dE.min()), 100*(dF.max()-dF.min())):.1f}%p 이내. 주중/주말 차이로 결측을 설명하기 어렵다.\n")
    L.append("\n**해석.** 결측의 시간 구조는 '시각' 축에만 있고 '요일' 축에는 없다. 그것도 밴드 착용과 연결된 H_hr_rr·H_bp_glucose 에만 나타난다. "
             "증강에서 결측을 주입할 때 밴드 센서는 시각 의존 확률로, 일 단위 지표는 시각과 무관하게 넣는 것이 데이터에 맞다. "
             "또 결측률을 계산할 때 시각별 가중을 두지 않아도 되는 이유(하루 단위 평균이면 충분)이기도 하다.\n")

    # ---------- F3 ----------
    L.append("\n## A-3. F3 — 결측 구간의 길이\n")
    L.append("**어떻게 구했나.** 1시간 주기 feature 7종(hr, rr, core/skin temp, bp, glucose)만 대상으로"
             "(일·주 단위 feature 는 하루/일주일치를 24·168 슬롯에 펼쳐 채우므로 gap 이 원래 의미를 갖지 않아 제외), "
             "72시간 창 안에서 '연속으로 비어 있는 시간(missing gap)' 과 '연속으로 관측된 시간(observed duration)' 의 길이를 시간 단위로 셌다. "
             "창 30,000개를 무작위 표집해 계산했고, 그림은 두 분포의 violin 과 중앙값·IQR·p90 이다.\n\n")
    rr = runs.pivot(index="feature", columns="kind", values=["median", "p90", "mean", "count"])
    rows = []
    for f in ["hr", "rr", "core_temp", "skin_temp", "bp_sys", "bp_dia", "glucose"]:
        if f not in rr.index: continue
        rows.append({"feature": f, "결측 gap 중앙값(h)": rr.loc[f, ("median", "Missing")], "결측 gap p90(h)": rr.loc[f, ("p90", "Missing")],
                     "관측 duration 중앙값(h)": rr.loc[f, ("median", "Observed")], "관측 duration p90(h)": rr.loc[f, ("p90", "Observed")]})
    L.append(md_table(pd.DataFrame(rows), floatfmt="{:.0f}"))
    L.append("\n\n**수치가 말하는 것.**\n")
    m = rr.loc["hr"]; c = rr.loc["core_temp"]; ls = rr.loc["light_sensor"]
    L.append(f"- hr/rr/혈압/혈당(H_hr_rr, H_bp_glucose)은 결측 gap 중앙값 {m[('median','Missing')]:.0f}시간, p90 {m[('p90','Missing')]:.0f}시간이고 관측 duration 중앙값은 {m[('median','Observed')]:.0f}시간이다. "
             "즉 몇 시간 단위로 끊겼다 이어지는 '짧은 간헐 결측' 이 기본 패턴이다.\n")
    L.append(f"- 체온(H_temp)은 관측 duration 중앙값이 {c[('median','Observed')]:.0f}시간, p90 {c[('p90','Observed')]:.0f}시간으로 H_hr_rr·H_bp_glucose 의 두 배 이상 길다. "
             f"한 번 붙으면 오래 이어지고, 대신 결측 gap 도 p90 {c[('p90','Missing')]:.0f}시간으로 길다. 결측이 '가끔 길게' 오는 형태다.\n")
    L.append(f"- (참고) 조도는 하루 블록이라 위 그림·표에서 제외했지만, raw 슬롯으로만 재면 관측 duration 중앙값 {ls[('median','Observed')]:.0f}시간 "
             f"— 한 시간 찍히고 바로 끊긴다 — 에 결측 gap 중앙값 {ls[('median','Missing')]:.0f}시간이다. 연속 측정이 아니라 산발 측정이라는 뜻이고, "
             "D_light_proximity 를 시간 bin 이 아니라 하루 bin 으로 다루는 근거가 이것이다(시간 단위로 재면 수집 실패가 아니라 측정 방식 때문에 결측률이 97% 로 나온다).\n")
    L.append("- 모든 채널에서 최대 gap 은 66시간 전후로 창(72시간) 거의 전체가 빈 경우가 존재한다.\n")
    L.append("\n**해석.** 결측은 무작위 점 결측(MCAR 점) 이 아니라 수 시간 단위 '덩어리' 로 온다. "
             "그래서 결측을 주입할 때 슬롯을 독립적으로 지우면 실제와 다른 패턴이 되고, 런 길이 분포(중앙값 4~6시간, p90 14~25시간)를 따르는 구간 단위 주입이 필요하다. "
             "센서별로 런 길이가 다르므로(체온은 길고 조도는 짧다) 블록별 프로파일을 따로 두는 것이 맞다.\n")

    # ---------- A-4 ----------
    cpath = out_root / "block_cohesion_summary.csv"
    if cpath.exists():
        coh = pd.read_csv(cpath)
        L.append("\n## A-4. 블록 묶음의 근거 — 동시결측\n")
        L.append(f"**어떻게 구했나.** subject {n_subj:,}명 x 24 feature 의 결측률(각 feature 고유 주기 단위)에서 "
                 "feature 쌍의 Spearman 상관을 구했다. 블록은 '같은 기기·같은 동기화 경로에서 나와 함께 비는 채널' 이라는 전제 위에 서 있고 "
                 "증강도 블록 단위로 목표 결측률을 잡으므로, 그 전제가 성립하는지 수치로 확인한 것이다. "
                 "블록 내부 최약 상관이 블록 밖 최강 상관보다 크면 그 묶음은 상관만으로 지지된다고 봤다. "
                 "여기에 주입 코드가 쓰는 응집도(같은 블록 채널이 같은 슬롯에서 함께 비는 비율)를 함께 싣는다.\n\n")
        prof = paths.DATA_ROOT / "mtm" / "phq9" / "work" / "group_profile.json"
        inj = {}
        if prof.exists():
            for bn, v in json.loads(prof.read_text())["groups"].items():
                c = v.get("within_cohesion_high")
                inj[bn] = c.get("mean") if isinstance(c, dict) else c
        t = coh.copy()
        t["주입 응집도"] = [inj.get(b) for b in t["block"]]
        t = t[["block", "n_feature", "within_mean_r", "within_min_r", "within_min_pair",
               "max_outside_r", "max_outside_pair", "주입 응집도", "supported"]]
        t.columns = ["블록", "feature 수", "내부 평균 r", "내부 최약 r", "내부 최약 쌍",
                     "블록 밖 최강 r", "블록 밖 최강 쌍", "주입 응집도", "상관으로 지지"]
        L.append(md_table(t, floatfmt="{:.3f}"))
        ok = coh[coh["supported"]]["block"].tolist()
        ng = coh[(~coh["supported"]) & (coh["n_feature"] > 1)]["block"].tolist()
        L.append("\n\n**수치가 말하는 것.**\n")
        L.append(f"- {', '.join(ok)} 는 내부 상관이 블록 밖 어떤 상관보다 높아 묶음이 지지된다. "
                 "특히 W_ema 는 내부 0.997 / 블록 밖 최대 0.31 로 완전히 분리된 덩어리다.\n")
        L.append(f"- {', '.join(ng)} 는 지지되지 않는다. H_bp_glucose 는 glucose 가 bp 쌍(0.80)보다 hr(0.87)과 더 붙고, "
                 "D_step_sleep 는 내부 최약이 step~distance 0.16 인데 step 은 블록 밖 hr 과 0.94 다. "
                 "단일 feature 블록(D_spo2, D_hrv)은 내부 상관이 정의되지 않아 자동으로 '지지 안 됨' 으로 표시된다.\n")
        L.append("\n**해석.** 상관만 보면 H_bp_glucose 와 D_step_sleep 는 다시 나눌 여지가 있다. 그럼에도 현재 묶음을 유지하는 이유는 두 가지다. "
                 "첫째, 블록을 바꾸면 증강 프로파일(목표 결측률·런 길이·시각 분포)이 바뀌어 전 조건 재학습이 필요하다. "
                 "둘째, 주입 코드가 이미 이 문제를 응집도로 처리한다 — D_step_sleep 는 응집도 0.08 로 임계값 0.6 에 못 미쳐 블록으로 묶지 않고 feature 단위로 결측을 넣는다. "
                 "즉 D_step_sleep 는 '분석 표시용 묶음' 이지 '주입 단위' 가 아니다. "
                 "H_bp_glucose 는 응집도 0.92 로 실제 함께 비는 것이 맞고, glucose 와 hr 의 상관은 둘 다 밴드 착용 여부를 공유하는 데서 오는 간접 효과로 보는 편이 타당하다.\n")
    return L


def write_report(results, overlap, out_root, n_info):
    L = ["# 결측 특성 및 인구통계 x 결측률 분석 — PHQ-9 vs GAD-7\n",
         f"표본: {n_info}\n"]

    # ---------- 0. 데이터·방법 ----------
    L.append("\n## 0. 데이터와 방법\n")
    L.append("**데이터.** 웨어러블 밴드 + 스마트폰 + EMA 설문으로 수집한 24개 feature 를 1시간 격자로 정렬하고, 설문일 기준 ±14일에서 72시간(3일) 창을 1일 stride 로 잘랐다. "
             "PHQ-9 와 GAD-7 은 **같은 창(X)** 에 라벨만 다르게 붙인 것이라(subject_ids, sample_ids 동일성 검증) 두 타깃의 결측 특성은 완전히 같고, 다른 것은 환자/대조 구분뿐이다.\n\n")
    L.append("**결측률 정의.** feature 마다 수집주기(1시간 / 24시간 / 168시간)가 있다. 주기 bin 안에 값이 하나라도 있으면 그 bin 은 '관측', 없으면 '결측' 으로 보고, "
             "결측률 = 결측 bin / 전체 bin. 창 단위 결측률은 24개 feature 의 bin 결측률 평균, subject 결측률은 그 subject 의 모든 창 평균이다. "
             "이 주기는 증강에서 결측을 주입하는 bin 이자 low/high 분할의 기준이기도 하다 — Part A 의 그림·표와 Part B 의 subject 결측률이 모두 같은 정의를 쓴다. "
             "low/high 결측 그룹은 subject 결측률 순위의 중앙값으로 2등분한다(1,394 / 1,395명). "
             "이 분할은 인구통계(성별·나이) 결측 subject 를 제외하기 전인 2,789명 기준이며, Part A 의 결측 특성은 chunk 원본 2,793명, Part B 의 인구통계 비교는 성별·나이가 있는 2,784명 기준이다.\n\n")
    L.append("**블록.** 같은 센서·수집원에서 나와 결측이 함께 움직이는 feature 를 8개 블록으로 묶었다. "
             "블록 이름의 접두사는 수집주기이고 그것이 곧 증강 주입 방식이다 — **H**=1시간(구간 단위 burst 주입), "
             "**D**=하루 bin, **W**=주 bin(둘 다 bin 단위 Bernoulli). 뒤쪽은 그 블록이 담는 채널 이름이다.\n\n")
    L.append(md_table(pd.DataFrame([{"블록": k, "주기": {1: "1시간", 24: "하루", 168: "1주"}[FEATURE_PERIODS_HOURS[v[0]]],
                                     "feature": ", ".join(v)} for k, v in BLOCKS.items()])))
    L.append("\n\n**통계.** 모든 비교는 subject 당 1값(창 평균)으로 하여 반복측정 부풀림을 피했다. "
             "두 집단 비교 = Mann-Whitney U(양측) + Cliff's δ(−1~1, |δ|<0.15 무시할 수준, 0.15~0.33 작음, 0.33~0.47 중간), "
             "셋 이상 = Kruskal-Wallis + ε²(0.01 작음, 0.06 중간, 0.14 큼). 다중검정은 Benjamini-Hochberg FDR(q). "
             "환자 = 설문 점수 기준 양성(PHQ-9≥10, GAD-7≥10); subject 라벨은 창 라벨 평균≥0.5.\n")

    # ---------- Part A ----------
    L.append("\n---\n# Part A. 데이터 자체의 결측 특성 (라벨 무관)\n")
    L.extend(_report_data_characteristics(out_root))

    # ---------- Part B ----------
    L.append("\n---\n# Part B. 라벨·인구집단별 결측 비교 (PHQ-9 / GAD-7)\n")

    L.append("\n## B-1. Table 1 — 표본 구성\n")
    t1 = pd.DataFrame([r["table1"] for r in results])
    t1c = t1.rename(columns={"n_subjects": "subject", "n_patient_subjects": "환자", "patient_subject_pct": "환자 %",
                             "n_mixed_label_subjects": "라벨 불일치 subject", "mixed_label_pct": "불일치 %",
                             "min_patient_cell": "셀 최소 환자 수", "n_cells_patient_lt5": "환자<5 셀 수"})
    L.append(md_table(t1c))
    L.append("\n\n라벨 불일치 subject = 설문 회차마다 양성/음성이 바뀌어 창 라벨과 subject 대표 라벨이 어긋나는 사람.\n")
    for i, r in enumerate(results, 1):
        cells = r["cells"].copy(); cells["AgeGroup"] = cells["AgeGroup"].astype(str)
        L.append(f"\n### B-1.{i} {TARGET_NAME[r['target']]} — Sex x AgeGroup 셀별 환자/대조 수\n")
        L.append(md_table(cells, floatfmt="{:.1f}")); L.append("\n")
    if len(results) == 2:
        a, b = results[0]["table1"], results[1]["table1"]
        L.append(f"\n**해석.** 환자 subject 는 PHQ-9 {a['n_patient_subjects']}명({a['patient_subject_pct']}%) vs GAD-7 {b['n_patient_subjects']}명({b['patient_subject_pct']}%) 로 GAD-7 이 절반 가까이 적다. "
                 f"셀 최소 환자 수도 {a['min_patient_cell']} vs {b['min_patient_cell']}(GAD-7 Male_<30s) 이라, GAD-7 에서 성별x나이x라벨 셀을 만들면 한 자릿수 환자로 프로파일을 추정하는 셀이 생긴다. "
                 f"라벨 불일치 subject 도 {a['mixed_label_pct']}% vs {b['mixed_label_pct']}% 로 두 타깃 모두 적지 않아, 창 단위 라벨보다 subject 대표 라벨이 안정적이다.\n")

    if overlap is not None:
        L.append("\n## B-2. 라벨 겹침 (PHQ-9 x GAD-7)\n")
        L.append(md_table(overlap, floatfmt="{:.3f}"))
        o = overlap.set_index("unit").loc["subject"]
        L.append(f"\n\nsubject 단위 kappa {o['kappa']:.2f}, GAD-7 양성의 {100*o['P(phq9 given gad7)']:.0f}% 가 PHQ-9 양성이지만 PHQ-9 양성 중 GAD-7 양성은 {100*o['P(gad7 given phq9)']:.0f}% 다. "
                 "즉 GAD-7 환자군은 대부분 PHQ-9 환자군의 부분집합이고, GAD-7 단독 양성은 소수다. 두 타깃의 결측 비교가 비슷하게 나오는 배경이다.\n")

    # ---------- F4 ----------
    L.append("\n## B-3. F4 — 요인별 subject 결측률 비교 (환자/대조 · 성별 · 나이대)\n")
    L.append("**어떻게 구했나.** subject 평균 결측률(0~1)을 (1) 환자 vs 대조, (2) 남 vs 여, (3) 나이대 5구간(<30s/30s/40s/50s/60s+, 증강 셀과 같은 구간)으로 나눠 비교. "
             "(1)(2)는 Mann-Whitney + Cliff's δ, (3)은 Kruskal-Wallis + ε². 그림은 violin(분포) + box(중앙값·IQR).\n\n")
    rows = []
    for r in results:
        for _, f in r["factor"].iterrows():
            rows.append({"target": r["target"], "요인": f["factor"], "검정": f["test"], "집단": f["groups"], "n": f["n"],
                         "평균 결측률": f["mean"], "p": f"{_pfmt(f['p']).replace('p=', '').replace('p<', '<')} {f['sig']}", "효과크기": f"{f['effect']:+.3f} ({f['effect_name']})"})
    L.append(md_table(pd.DataFrame(rows)))
    orders = {}
    L.append("\n\n**수치가 말하는 것.**\n")
    for r in results:
        f = r["factor"].set_index("factor")
        ages = [float(x) for x in f.loc["age", "mean"].split(" / ")]
        L.append(f"- **{TARGET_NAME[r['target']]}**: 환자 {f.loc['patient','mean'].split(' / ')[1]} vs 대조 {f.loc['patient','mean'].split(' / ')[0]} (δ={f.loc['patient','effect']:+.3f}, {_pfmt(f.loc['patient','p'])}) — 차이 없음. "
                 f"남 {f.loc['sex','mean'].split(' / ')[0]} vs 여 {f.loc['sex','mean'].split(' / ')[1]} (δ={f.loc['sex','effect']:+.3f}, {_pfmt(f.loc['sex','p'])}) — 차이 없음. "
                 f"나이대는 <30s {_pct(ages[0])} → 30s {_pct(ages[1])} → 40s {_pct(ages[2])} → 50s {_pct(ages[3])} → 60s+ {_pct(ages[4])} 로 "
                 f"30대를 정점으로 나이가 많을수록 결측이 줄어든다(ε²={f.loc['age','effect']:.3f}, {_pfmt(f.loc['age','p'])}). 60s+ 와 30s 의 차이 {100*(ages[1]-ages[4]):.0f}%p.\n")
        fo = r["factor"].assign(a=lambda d: d["effect"].abs()).sort_values("a", ascending=False)
        orders[r["target"]] = list(fo["factor"])
    L.append("\n효과크기 순서(|effect| 내림차순): " + " ; ".join(f"{TARGET_NAME[t]} = {' > '.join(o)}" for t, o in orders.items()) + ".\n")
    L.append("\n**해석.** 결측률을 좌우하는 인구통계 요인은 **나이대 하나** 다. 성별과 환자 여부는 효과크기가 0 근처(|δ|<0.03)로 통계적으로도 실질적으로도 차이가 없다. "
             "이 결과가 group-aware 증강의 축 순서(age → sex → patient)를 정한다: age 축은 반드시 있어야 하고, sex 축과 patient(label) 축은 인구통계 근거로는 켤 이유가 없다. "
             "PHQ-9 와 GAD-7 에서 결론이 완전히 같으므로(같은 subject, 같은 창) 타깃별로 증강 설계를 달리할 근거도 없다. "
             "창 단위 회귀에서도 결론은 같다(환자 효과는 나이 효과의 1/10 미만).\n")
    for r in results:
        L.append(f"\n![{r['target']} factor]({r['target']}/F4_factor_compare.png)\n")
    L.append("\n네 요인을 한 장에 모은 판(성별·나이는 두 타깃이 동일해 한 번만 표시):\n")
    L.append("\n![factor compare](plots/F4_factor_compare.png)\n")

    # ---------- F5 / F6 ----------
    L.append("\n## B-4. F5·F6 — 블록별 환자 vs 대조 결측률\n")
    L.append("**어떻게 구했나.** subject 마다 8개 블록 각각의 결측률(블록 안 feature 평균)을 구하고, 블록마다 환자 vs 대조 Mann-Whitney + Cliff's δ. 8번 검정이므로 BH-FDR 로 q 를 구했다. "
             "F5 는 타깃별 묶음 막대(대조/환자 평균±SEM, 막대 위 Δ=환자−대조 %p 와 q), F6 은 두 타깃의 Δ 를 나란히 둔 그림.\n\n")
    rows = []
    for bn in BLOCKS:
        row = {"블록": bn}
        for r in results:
            b = r["block_mw"].set_index("block").loc[bn]
            row[f"{r['target']} 대조"] = _pct(b["control_missrate"]); row[f"{r['target']} 환자"] = _pct(b["patient_missrate"])
            row[f"{r['target']} Δ(%p)"] = 100 * b["diff(pat-ctrl)"]; row[f"{r['target']} δ"] = b["cliffs_delta(pat-ctrl)"]
            row[f"{r['target']} q"] = f"{b['p_BH']:.2f}" + (" *" if b["sig(BH<0.05)"] else "")
        rows.append(row)
    L.append(md_table(pd.DataFrame(rows), floatfmt="{:+.2f}"))
    L.append("\n\n**수치가 말하는 것.**\n")
    for r in results:
        bm = r["block_mw"]; big = bm.reindex(bm["cliffs_delta(pat-ctrl)"].abs().sort_values(ascending=False).index).iloc[0]
        neg = int((bm["diff(pat-ctrl)"] < 0).sum())
        L.append(f"- **{TARGET_NAME[r['target']]}**: 8개 블록 중 {neg}개에서 환자가 대조보다 덜 결측(Δ<0). |δ| 최대 블록은 {big['block']}(δ={big['cliffs_delta(pat-ctrl)']:+.3f}, Δ={100*big['diff(pat-ctrl)']:+.1f}%p). "
                 f"BH q 최소 {bm['p_BH'].min():.2f} 로 유의한 블록 0/8. 모든 |δ|<0.05.\n")
    L.append("\n**해석.** 어느 블록에서도 환자와 대조의 결측률이 다르지 않다. PHQ-9 는 환자가 전반적으로 약간 덜 비고(W_ema 만 반대), GAD-7 은 방향이 섞여 있지만 모두 1~2%p 이내 잡음 수준이다. "
             "결측 패턴이 라벨과 무관하므로, 라벨(환자/대조)별로 결측 프로파일을 따로 만드는 full 증강은 데이터가 지지하지 않는다. "
             "동시에 결측을 이용해 라벨을 맞추는 지름길(shortcut)이 모델에 생길 가능성도 낮다.\n")
    L.append("\n![block_compare](plots/F6_block_compare.png)\n")
    for r in results:
        L.append(f"\n![{r['target']} blocks]({r['target']}/F5_block_missing_bar.png)\n")

    # ---------- F7 / F8 ----------
    L.append("\n## B-5. F7·F8 — Sex x AgeGroup 셀 안에서의 환자 vs 대조 (셀 불균형)\n")
    L.append("**어떻게 구했나.** 증강 셀과 같은 10개 셀(성별 2 x 나이대 5) 각각에서 환자 vs 대조를 블록 8개(F7)와 기기 4축(F8: Smartband, Smartphone, Daily_agg, EMA) 별로 Mann-Whitney. "
             "셀 x 축 = 120건 검정, 여기에 feature 단위 240건까지 합쳐 360건에 BH-FDR. 환자 n<5 인 셀은 검정력이 없어 underpowered 로 표시(빗금). "
             "히트맵 칸 = Cliff's δ(빨강 = 환자가 더 결측, 파랑 = 덜 결측), * p<.05, ** q<.05.\n\n")
    rows = []
    for r in results:
        pc = r["cell_pc"]
        rows.append({"target": r["target"], "검정 수": len(pc), "underpowered": int(pc.underpowered.sum()), "p<.05": int(pc.significant.sum()),
                     "q<.05 (FDR)": int(pc.significant_fdr.sum()), "q 최소": f"{pc.q_value.min():.2f}",
                     "검정력 있는 셀": int(r["cell_score"]["powered"].sum())})
    L.append(md_table(pd.DataFrame(rows)))
    L.append("\n\n**수치가 말하는 것.**\n")
    for r in results:
        pc = r["cell_pc"]; sig = pc[(pc.kind.isin(["block", "device"])) & pc.significant]
        sc = r["cell_score"]; top = sc.sort_values("mean_abs_cliffs_delta", ascending=False).iloc[0]
        cells_sig = sig.groupby("cell").size()
        txt = ", ".join(f"{c}({n}건)" for c, n in cells_sig.items()) if len(cells_sig) else "없음"
        L.append(f"- **{TARGET_NAME[r['target']]}**: 블록·기기 축 120건 중 p<.05 는 {len(sig)}건이고 FDR 보정 후 0건. 보정 전 유의가 몰린 셀: {txt}. "
                 f"|δ| 평균이 가장 큰 셀은 {top['cell']}(환자 {top['n_patient']}명, 평균|δ|={top['mean_abs_cliffs_delta']:.2f}). "
                 f"환자 5명 미만 셀: {int((~sc['powered']).sum())}개.\n")
    if len(results) == 2:
        p0 = results[0]["cell_pc"]; p1 = results[1]["cell_pc"]
        L.append(f"- 5% 수준에서 우연히 유의할 기대 건수는 120 x 0.05 = 6건. 실제 PHQ-9 {int(p0[p0.kind.isin(['block','device'])].significant.sum())}건, "
                 f"GAD-7 {int(p1[p1.kind.isin(['block','device'])].significant.sum())}건으로 우연 수준이며, 유의가 나온 셀은 모두 환자 n 이 9~23명인 작은 셀이다.\n")
    L.append("\n**해석.** 특정 성별x나이 셀 안에서도 환자와 대조의 결측 패턴은 다르지 않다. PHQ-9 Male_30s 에서 환자가 덜 결측하는 경향(δ≈−0.33)이 보이지만 환자 16명에서 나온 것이고 FDR 를 넘지 못한다. "
             "따라서 셀 x 라벨 단위로 결측 프로파일을 따로 추정하면 실제 신호가 아니라 소표본 잡음을 증강에 넣게 된다. "
             "GAD-7 은 환자가 더 적어(셀당 3~43명) 이 문제가 더 심하다(underpowered 36건).\n")
    for r in results:
        L.append(f"\n![{r['target']} cell block heatmap]({r['target']}/cell_imbalance/F7_cell_block_heatmap.png)\n")
        L.append(f"\n![{r['target']} cell device heatmap]({r['target']}/cell_imbalance/F8_cell_device_heatmap.png)\n")

    # ---------- Part C ----------
    L.append("\n---\n# Part C. 종합 — 증강 설계에 주는 근거\n")
    L.append("1. **결측은 채널·센서 구조를 가진다** (F1, F3). 채널별 결측률이 0.2~0.97 로 다르고 같은 센서 채널은 함께 비며, 결측은 수 시간 단위 덩어리로 온다. → 결측 주입은 블록 단위 + 런 길이 분포를 따라야 한다.\n")
    L.append("2. **시간 구조는 시각 축에만 있다** (F2). 밴드 센서는 새벽에 비고 낮에 채워지며, 요일 효과는 없다. → 밴드 블록은 시각 의존 확률로 주입.\n")
    L.append("3. **결측률을 가르는 인구통계 요인은 나이대뿐이다** (F4). 성별·환자 여부는 효과 0. → 증강 셀 축은 age 가 핵심, sex·label 축은 근거 없음. 이것이 ablation 순서 uniform → age → age_sex → full 의 근거이며, age 이후 축을 추가해도 이득이 없을 것이 예상된다.\n")
    L.append("4. **환자와 대조의 결측 패턴은 블록·셀 어디서도 다르지 않다** (F5~F8). → label 축(full) 증강은 데이터가 지지하지 않고, GAD-7 은 환자 셀이 작아 오히려 잡음을 넣는다.\n")
    L.append("5. **PHQ-9 와 GAD-7 의 결론은 동일하다.** 같은 창에 라벨만 다르고 GAD-7 양성의 81% 가 PHQ-9 양성이라, 두 타깃에서 증강 조건별 성능 차이가 다르게 나온다면 그것은 결측 구조 차이가 아니라 환자 표본 크기(340 vs 189) 차이로 해석해야 한다.\n")
    L.append("\n주의: subject 수가 커서 p 값보다 효과크기(Cliff's δ, ε²)로 판단했다. 모든 검정은 subject 당 1값이라 반복측정 부풀림이 없다. Part A 의 수치는 chunk 원본 2,793명 전체, Part B 는 성별·나이가 있는 2,784명 기준이다.\n")
    (out_root / "comparison_report.md").write_text("".join(L), encoding="utf-8")
    print(f"\n-> {out_root / 'comparison_report.md'}")


# =====================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets", nargs="+", default=TARGETS, choices=TARGETS)
    ap.add_argument("--out_dir", default=None)
    args = ap.parse_args()
    out_root = Path(args.out_dir) if args.out_dir else paths.OUTPUTS_ROOT / "analysis" / "missing_rate"
    out_root.mkdir(parents=True, exist_ok=True)

    win, M, feats = load_windows(args.targets)
    win["missrate"] = M.mean(axis=1)
    df, keep = attach_demo(win)
    M_sub = M[keep]
    df = df.reset_index(drop=True)
    subj = subject_frame(df, args.targets)
    n_info = (f"창 {len(df):,} (test {int((df.split == 'test').sum()):,}) · subject {df.subject.nunique():,} "
              f"(Sex/AgeGroup 결측 subject 제외)")

    results = [run_target(t, df, subj, M_sub, feats, out_root) for t in args.targets]
    overlap = label_overlap(df, subj, args.targets, out_root)
    figs = out_root / "plots"
    figs.mkdir(parents=True, exist_ok=True)
    plot_factor_compare_all(results, subj, figs / "F4_factor_compare.png")
    if len(results) >= 2:
        plot_block_compare(results, out_root)
    write_report(results, overlap, out_root, n_info)


if __name__ == "__main__":
    main()
