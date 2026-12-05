"""
pre_label_compare.py
=====================
[전처리 단계 분석 — 학습 전] 환자/대조 및 인구집단별 missing rate 비교 (증강 셀 결정 근거).
학습된 모델이 필요한 부분(성능 GEE, 전략 long LMM, CoFormer cross-check)은 post_lmm_performance.py 로 분리.

만드는 것
  - 나이x성별 셀별 결측률 불균형 히트맵
  - 블록별 환자 vs 대조 결측률 막대그래프
  - 환자/대조 결측률 CDF
  - subject x 블록 히트맵
  - 결측 패턴만으로 나눈 군집 그림
  - 인구통계 요약 (Table 1)
  - 검정 결과 CSV/JSON

무슨 분석
  - 결측이 질병과 관련 있나
      환자군과 대조군의 결측률이 블록 단위로 다른지 검정.
      다르면 결측이 잡음이 아니라 신호라는 뜻.
  - 결측이 인구집단별로 다른가
      나이/성별 조합마다 결측률이 치우쳐 있는지.
      치우쳐 있으면 증강을 그룹별로 나눠야 할 근거가 됨.
  - 시간대에 따라 다른가
      낮/밤 결측 차이가 라벨에 따라 다른지.
  - 결측만으로 환자를 가를 수 있나
      라벨 없이 결측 패턴만 군집화했을 때 PHQ9 그룹과 겹치는지.

조건
  - 학습 결과 없어도 됨
  - 검정은 Mann-Whitney + BH-FDR 다중검정 보정
  - 표본 부족한 셀은 따로 표시됨
  - 증강 데이터에도 그대로 돌릴 수 있음 -> 실험2 증강 전후 비교 가능
"""

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.stats import mannwhitneyu
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from .. import paths
# BLOCKS/FEATURE_PERIODS_HOURS/compute_sample_missrate의 단일 소스는 grouping.py
# (재정의 금지, 모듈 docstring 참고). DEVICE_GROUPS는 profile.py 소유.
# 예전에는 이 셋+DEVICE_GROUPS+conditional_missing_matrix/plot_cond_heatmap/
# plot_corr_heatmap/plot_dendrogram을 전부 missing_rate에서 import했으나,
# missing_rate.py에는 spearman_matrix만 실제로 있고 나머지는 이관되지 않아
# (BLOCKS 포함) 모듈 import 자체가 항상 실패했다(작업 0 조사 중 발견).
# conditional_missing_matrix/plot_cond_heatmap/plot_corr_heatmap/plot_dendrogram은
# 여전히 미이관 상태 — 이번 작업 범위 밖이라 손대지 않고, 실제로 쓰는
# generate_missing_pattern_by_label() 안으로 import를 옮겨 그 함수를 호출할
# 때만 실패하도록 격리한다(모듈 전체가 죽는 것 방지).
from ..augment.grouping import BLOCKS, FEATURE_PERIODS_HOURS, compute_sample_missrate
from ..augment.profile import DEVICE_GROUPS
from .pre_missing_rate import spearman_matrix

LABEL_NAMES = {0: "Control", 1: "Patient"}
LABEL_COLORS = {0: "#5B8DB8", 1: "#C0504D"}


# =====================================================================
# Shared demographic lookup (imbalance_by_subgroup.py: build_demo_lookup, AGE_LABELS)
# =====================================================================

AGE_BINS = [0, 30, 40, 50, 60, 150]
AGE_LABELS = ["<30s", "30s", "40s", "50s", "60s+"]


def encode_sex(x):
    """Handles inconsistent per-wave sex encodings (matches step3_mtm_v2.py's fix)."""
    if pd.isna(x):
        return np.nan
    x = str(x).strip()
    if x in ("남", "1"):
        return "Male"
    if x in ("여", "0", "2"):
        return "Female"
    return np.nan


def cliffs_delta_from_u(U, n1, n2):
    return 2.0 * U / (n1 * n2) - 1.0


def build_demo_lookup(cache_dir=None) -> pd.DataFrame:
    """subject_id -> (Sex, Age, AgeGroup) lookup, from survey_all.pkl.

    "age_years" 컬럼을 직접 참조했었는데 survey_all.pkl에 그 컬럼이 없고(작업 3
    스모크테스트 중 발견), 실제 "Age" 컬럼은 정제 전 원본이라 문자열 생년월일/
    Timestamp/datetime이 섞여 있어 pd.cut이 바로 못 씀. step3_mtm.py::get_age가
    이미 이 정확한 fallback 로직(age_years 우선, 없으면 Age를 생년월일로 파싱해
    오늘 기준 나이 계산)을 갖고 있어 그걸 재사용 — age 계산 로직이 preprocess/analysis
    두 곳에 따로 존재하면 안 됨."""
    from ..preprocess.step3_mtm import get_age

    cache_dir = Path(cache_dir) if cache_dir else paths.DATA_ROOT / "cache"
    survey_all = pickle.load(open(cache_dir / "survey_all.pkl", "rb"))
    first = survey_all.drop_duplicates("ID", keep="first").set_index("ID")
    demo = pd.DataFrame({"Sex": first["Sex"].apply(encode_sex),
                         "Age": first.apply(get_age, axis=1)})
    demo["AgeGroup"] = pd.cut(demo["Age"], bins=AGE_BINS, labels=AGE_LABELS)
    return demo


# =====================================================================
# Table 1 — basic demographics (analysis/v2_72/analysis0_demo.py)
# =====================================================================

def demographics_summary(data_root=None, sample_dir=None, out_dir=None) -> dict:
    """Subject-level sex/age + PHQ9/GAD7 window-level summary ("Table 1").

    data_root: folder with static.npy (cols: sex, age, height, weight) + subject_ids.json
    sample_dir: folder of per-sample metadata.json (phq9_label/score, gad7_label/score);
                if omitted, the PHQ9/GAD7 section is skipped.
    """
    data_root = Path(data_root) if data_root else paths.DATA_ROOT / "numpy_all_chunk_72_24feat"
    out_dir = Path(out_dir) if out_dir else paths.OUTPUTS_ROOT / "analysis" / "label_compare"
    out_dir.mkdir(parents=True, exist_ok=True)

    static = np.load(data_root / "static.npy")
    sids = [str(x) for x in json.load(open(data_root / "subject_ids.json"))]
    sdf = pd.DataFrame({"subject_id": sids, "sex": static[:, 0], "age": static[:, 1]})
    sdf = sdf.drop_duplicates("subject_id")

    summary = {
        "n_subjects_static": len(sdf),
        "sex_counts": sdf["sex"].value_counts().to_dict(),
        "age_mean": round(float(sdf["age"].mean()), 1),
        "age_median": round(float(sdf["age"].median()), 1),
        "age_sd": round(float(sdf["age"].std()), 1),
        "age_group_counts": pd.cut(sdf["age"], bins=[0, 30, 45, 60, 200],
                                   labels=["<30", "30-45", "45-60", "60+"],
                                   right=False).value_counts().sort_index().to_dict(),
    }

    if sample_dir is not None:
        rows = []
        for sd in sorted(p for p in Path(sample_dir).iterdir() if p.is_dir()):
            mp = sd / "metadata.json"
            if not mp.exists():
                continue
            m = json.loads(mp.read_text(encoding="utf-8"))
            rows.append({"subject_id": m.get("subject_id"), "sample_id": m.get("sample_id"),
                         "phq9_label": m.get("phq9_label"), "phq9_score": m.get("phq9_score"),
                         "gad7_label": m.get("gad7_label"), "gad7_score": m.get("gad7_score")})
        df = pd.DataFrame(rows)
        n_survey = len(df)
        n_dep = int((df["phq9_label"] == 1).sum())
        n_anx = int((df["gad7_label"] == 1).sum())
        summary.update({
            "n_windows": n_survey, "n_subjects": int(df["subject_id"].nunique()),
            "phq9_depressed": n_dep, "phq9_pct": round(100 * n_dep / max(n_survey, 1), 1),
            "phq9_score_mean": round(float(df["phq9_score"].mean()), 1),
            "gad7_anxious": n_anx, "gad7_pct": round(100 * n_anx / max(n_survey, 1), 1),
        })

    (out_dir / "demographics_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"  saved: {out_dir / 'demographics_summary.json'}")
    return summary


# =====================================================================
# CDF + subject x feature-group heatmap (analysis_demographic_missing.py, Step 1-2)
# =====================================================================

_FEATURE_GROUPS_1H_DAILY_WEEKLY = {
    "1h": ["hr", "rr", "core_temp", "skin_temp", "bp_sys", "bp_dia", "glucose"],
    "daily": ["spo2", "hrv", "light_sensor", "proximity", "step", "distance", "screen_time",
              "wake_time", "sleep_time", "deep_sleep_time", "rem_sleep_time",
              "light_sleep_time", "total_sleep_time"],
    "weekly": ["EMA_Anxiety", "EMA_Depression", "EMA_Sleep", "EMA_Stress"],
}
_GROUP_COLORS_1H_DAILY_WEEKLY = {"1h": "#4C72B0", "daily": "#DD8452", "weekly": "#55A868"}


def resolve_npz(data_dir, target=None, split="1"):
    """processed_data/{split}_{target}.npz (현재 target-suffixed 레이아웃) 또는
    구 레이아웃 {split}.npz 경로를 돌려준다. target=None이면 {split}.npz를 먼저 찾고,
    없으면 {split}_*.npz가 정확히 하나일 때만 그걸 쓴다(둘 이상이면 모호 -> 에러).
    compute_cell_imbalance/load_and_aggregate 등이 1.npz를 하드코딩해 gad7 분석에서
    항상 FileNotFoundError가 나던 문제의 공통 해결점(0908, GAD-7 인구통계 분석)."""
    pdir = Path(data_dir) / "processed_data"
    if target is not None:
        if target not in {"phq9", "gad7"}:
            raise ValueError(f"unsupported target: {target!r}")
        return pdir / f"{split}_{target}.npz"
    legacy = pdir / f"{split}.npz"
    if legacy.exists():
        return legacy
    cands = sorted(pdir.glob(f"{split}_*.npz"))
    if len(cands) == 1:
        return cands[0]
    raise FileNotFoundError(
        f"{pdir}: {split}.npz 없음, {split}_*.npz 후보 {len(cands)}개 — --target으로 지정하세요")


def load_and_aggregate(data_dir: Path, split: str = "1", target=None):
    """Load npz -> subject-level records (each subject = 1 observation; avoids
    inflating significance from within-subject correlated windows)."""
    data_dir = Path(data_dir)
    data = np.load(resolve_npz(data_dir, target, split), allow_pickle=True)
    feat_cols = json.load(open(data_dir / "feature_columns.json"))
    subject_ids = json.load(open(data_dir / "subject_ids.json"))

    X = np.concatenate([data["train_x"], data["val_x"], data["test_x"]], axis=0)
    Y = np.concatenate([data["train_y"], data["val_y"], data["test_y"]], axis=0)
    sub_ids = np.array(subject_ids)

    subject_records = []
    for sid in np.unique(sub_ids):
        mask = (sub_ids == sid)
        x_sub, y_sub = X[mask], Y[mask]
        label = int(y_sub[0])
        nan_mask = np.isnan(x_sub)
        subject_records.append({
            "subject_id": sid, "label": label,
            "feat_missing": nan_mask.mean(axis=(0, 1)),
            "time_missing": nan_mask.mean(axis=(0, 2)),
            "n_samples": int(mask.sum()),
        })
    return subject_records, feat_cols


def split_by_label(subject_records):
    ctrl = [s for s in subject_records if s["label"] == 0]
    pat = [s for s in subject_records if s["label"] == 1]
    return ctrl, pat


def _get_group_missing(subject_records, feat_cols, group_feats):
    idxs = [feat_cols.index(f) for f in group_feats if f in feat_cols]
    return np.array([s["feat_missing"][idxs].mean() for s in subject_records])


def plot_cdf(ctrl, pat, feat_cols, out_dir: Path):
    """CDF (not boxplot) of missing rate per feature-group: preserves distribution
    shape, robust to missing-rate values piling up at 0/1 or being bimodal."""
    out_dir = Path(out_dir)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    for ax, (gname, gfeats) in zip(axes, _FEATURE_GROUPS_1H_DAILY_WEEKLY.items()):
        c_vals = np.sort(_get_group_missing(ctrl, feat_cols, gfeats))
        p_vals = np.sort(_get_group_missing(pat, feat_cols, gfeats))
        ax.plot(c_vals, np.linspace(0, 1, len(c_vals)), label="Control", color=LABEL_COLORS[0])
        ax.plot(p_vals, np.linspace(0, 1, len(p_vals)), label="Patient", color=LABEL_COLORS[1])
        ax.set_title(f"{gname} feature group", fontsize=12, weight="bold")
        ax.set_xlabel("Missing rate"); ax.set_ylabel("CDF")
        ax.legend(); ax.grid(alpha=0.3)
    fig.suptitle("Missing-rate CDF by feature group: Patient vs Control (subject-level)", weight="bold")
    plt.tight_layout()
    out = out_dir / "cdf_missing_by_group.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved: {out}")


def plot_subject_heatmap(ctrl, pat, feat_cols, out_dir: Path, max_subjects=150):
    """Subject x feature-group missing-rate heatmap, Control block then Patient block,
    for eyeballing clustered patterns."""
    out_dir = Path(out_dir)
    rows, group_labels = [], []
    for group in (ctrl, pat):
        rng = np.random.default_rng(42)
        idx = rng.choice(len(group), min(max_subjects, len(group)), replace=False) if len(group) > max_subjects \
            else np.arange(len(group))
        for i in idx:
            s = group[i]
            row = {gname: s["feat_missing"][[feat_cols.index(f) for f in gfeats if f in feat_cols]].mean()
                   for gname, gfeats in _FEATURE_GROUPS_1H_DAILY_WEEKLY.items()}
            rows.append(row)
            group_labels.append(s["label"])
    mat = pd.DataFrame(rows).values
    fig, ax = plt.subplots(figsize=(6, max(8, len(rows) * 0.05)))
    sns.heatmap(mat * 100, ax=ax, cmap="YlOrRd_r", vmin=0, vmax=100, cbar_kws={"label": "Missing rate (%)"},
                xticklabels=list(_FEATURE_GROUPS_1H_DAILY_WEEKLY.keys()), yticklabels=False)
    split_at = sum(1 for g in group_labels if g == 0)
    ax.axhline(split_at, color="black", linewidth=2)
    ax.set_ylabel(f"Subjects (Control top {split_at}, Patient bottom {len(group_labels) - split_at})")
    ax.set_title("Subject x feature-group missing rate", weight="bold")
    plt.tight_layout()
    out = out_dir / "subject_feature_group_heatmap.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved: {out}")


# =====================================================================
# Layer 2 — block-level Patient vs Control missing rate
#   (MTM/analysis/missing_pattern_groups.py Layer 2)
# =====================================================================

def block_group_test(M, feats, y, subject_ids):
    """Subject-level mean missing rate per block -> Mann-Whitney U + BH-FDR + effect size."""
    fidx = {f: i for i, f in enumerate(feats)}
    block_names, block_sample = [], []
    for bname, bfeats in BLOCKS.items():
        cols = [fidx[f] for f in bfeats if f in fidx]
        if not cols:
            continue
        block_names.append(bname)
        block_sample.append(M[:, cols].mean(axis=1))
    block_sample = np.array(block_sample).T

    df = pd.DataFrame(block_sample, columns=block_names)
    df["subject"] = subject_ids
    df["y"] = y
    subj = df.groupby("subject").agg({**{b: "mean" for b in block_names}, "y": "mean"})
    subj["group"] = (subj["y"] >= 0.5).astype(int)

    rows, pvals = [], []
    for b in block_names:
        g0 = subj.loc[subj.group == 0, b].values
        g1 = subj.loc[subj.group == 1, b].values
        U, p = mannwhitneyu(g1, g0, alternative="two-sided")
        delta = cliffs_delta_from_u(U, len(g1), len(g0))
        rows.append({"block": b, "control_missrate": g0.mean(), "patient_missrate": g1.mean(),
                     "control_sem": g0.std(ddof=1) / np.sqrt(len(g0)),
                     "patient_sem": g1.std(ddof=1) / np.sqrt(len(g1)),
                     "diff(pat-ctrl)": g1.mean() - g0.mean(), "U": U, "p_raw": p,
                     "cliffs_delta(pat-ctrl)": delta, "n_ctrl": len(g0), "n_pat": len(g1)})
        pvals.append(p)

    pvals = np.array(pvals)
    order = np.argsort(pvals)
    m = len(pvals)
    p_adj = np.empty(m)
    prev = 1.0
    for rank, i in enumerate(order[::-1]):
        k = m - rank
        val = min(prev, pvals[i] * m / k)
        p_adj[i] = val
        prev = val
    for r, pa in zip(rows, p_adj):
        r["p_BH"] = pa
        r["sig(BH<0.05)"] = pa < 0.05

    return pd.DataFrame(rows), subj, block_names


def plot_block_bar(res, out_path):
    n = len(res)
    x = np.arange(n)
    w = 0.38
    fig, ax = plt.subplots(figsize=(max(10, n * 1.3), 6))
    ax.bar(x - w / 2, res["control_missrate"] * 100, w, label="Control (PHQ9<10)", color="#3498db",
           edgecolor="gray", yerr=res["control_sem"] * 100, capsize=4,
           error_kw={"elinewidth": 1.5, "ecolor": "#1a5276"})
    ax.bar(x + w / 2, res["patient_missrate"] * 100, w, label="Patient (PHQ9>=10)", color="#e74c3c",
           edgecolor="gray", yerr=res["patient_sem"] * 100, capsize=4,
           error_kw={"elinewidth": 1.5, "ecolor": "#922b21"})
    ymax = max(res["control_missrate"].max(), res["patient_missrate"].max()) * 100
    for i, row in res.iterrows():
        if row["sig(BH<0.05)"]:
            yy = max(row["control_missrate"], row["patient_missrate"]) * 100
            ax.text(i, yy + 1.5, f"*\nd={row['cliffs_delta(pat-ctrl)']:.2f}", ha="center", va="bottom", fontsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(res["block"], rotation=25, ha="right", fontsize=10)
    ax.set_ylabel("Missing rate (%)  [subject-level mean]", fontsize=12)
    ax.set_ylim(0, min(105, ymax + 12))
    ax.set_title("Block (collection-source) missing rate: Control vs Patient\n"
                 "* = BH-FDR p<0.05 ;  d = Cliff's delta (effect size)", fontsize=13)
    ax.legend(fontsize=11); ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved: {out_path}")


def plot_missing_vs_label_block(subj_block_missing: pd.DataFrame, out_path,
                                 blocks=("A", "B1", "B2", "C", "D", "E", "F")):
    """Polished variant of the block-bar figure driven off a precomputed per-subject
    per-block missing-rate table (as produced by pre_missing_rate.generate_hourly_missing_rate_figures
    + a block mapping), instead of a raw npz load. Columns required: subject_id, block, y.
    Ported from analysis/v2_72/analysis2_label.py.
    """
    def star(p):
        return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "n.s."

    rows, fig_data = [], []
    for b in blocks:
        d = subj_block_missing[subj_block_missing["block"] == b]
        a = d.loc[d["y"] == 0, "missing_rate"].values
        c = d.loc[d["y"] == 1, "missing_rate"].values
        if len(a) < 2 or len(c) < 2:
            continue
        u, p = mannwhitneyu(c, a, alternative="two-sided")
        rows.append({"block": b, "n_control": len(a), "n_patient": len(c),
                     "mean_control": a.mean(), "mean_patient": c.mean(), "U": u, "p": p, "sig": star(p)})
        fig_data.append((b, a, c, star(p)))
    tab = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(13, 7))
    x = np.arange(len(fig_data)); w = 0.34
    for i, (b, a, c, s) in enumerate(fig_data):
        ax.bar(x[i] - w / 2 - .01, a.mean(), w, yerr=a.std(ddof=1) / np.sqrt(len(a)), capsize=4,
               color="#5dade2", alpha=.5, edgecolor="#5dade2", hatch="//", linewidth=1.2)
        ax.bar(x[i] + w / 2 + .01, c.mean(), w, yerr=c.std(ddof=1) / np.sqrt(len(c)), capsize=4,
               color="#5dade2", alpha=1.0, edgecolor="#5dade2", linewidth=1.2)
        top = max(a.mean() + a.std(ddof=1) / np.sqrt(len(a)), c.mean() + c.std(ddof=1) / np.sqrt(len(c)))
        ax.text(x[i], top + .035, s, ha="center", fontsize=13, weight="bold" if s != "n.s." else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels([b for b, *_ in fig_data])
    ax.set_ylabel("Missing rate (mean ± SEM)")
    ax.set_title("Missing rate by feature block — patient vs control (Mann-Whitney U, two-sided)", weight="bold")
    ax.grid(alpha=.25, axis="y"); ax.set_axisbelow(True)
    handles = [mpatches.Patch(facecolor="#b0b0b0", edgecolor="#555", hatch="//", alpha=.55, label="Control"),
               mpatches.Patch(facecolor="#5dade2", edgecolor="#555", label="Patient")]
    ax.legend(handles=handles, loc="upper left")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  saved: {out_path}")
    return tab


# =====================================================================
# Layer 3 — diurnal + day/night pattern by label
#   (MTM/analysis/missing_pattern_groups.py Layer 3)
# =====================================================================

_HIGHFREQ_FEATS = ["hr", "rr", "core_temp", "skin_temp", "bp_sys", "bp_dia", "glucose"]


def _hour_missrate(mask_c, hours, idx):
    h = hours[idx].ravel()
    m = mask_c[idx].ravel().astype(np.float64)
    cnt = np.bincount(h, minlength=24)
    tot = np.bincount(h, weights=m, minlength=24)
    return tot / np.maximum(cnt, 1)


def plot_diurnal_by_label(mask, feats, y, hours, out_path):
    """Hour-of-day missing rate for high-frequency sensors, Control vs Patient."""
    fidx = {f: i for i, f in enumerate(feats)}
    cols = [fidx[f] for f in _HIGHFREQ_FEATS if f in fidx]
    sub = mask[:, :, cols].mean(axis=2)
    r0 = _hour_missrate(sub, hours, y == 0)
    r1 = _hour_missrate(sub, hours, y == 1)
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(range(24), r0 * 100, "-o", color=LABEL_COLORS[0], label="Control")
    ax.plot(range(24), r1 * 100, "-o", color=LABEL_COLORS[1], label="Patient")
    ax.axvspan(0, 6, color="navy", alpha=0.06); ax.axvspan(22, 23, color="navy", alpha=0.06)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("Hour of day (0-23)"); ax.set_ylabel("Missing rate (%)")
    ax.set_title("Diurnal missingness — high-frequency sensors (hr/rr/temp/bp/glucose)\nshaded = night")
    ax.legend(); ax.grid(linestyle="--", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved: {out_path}")


def daynight_test(mask, feats, y, hours):
    """Sample-level Mann-Whitney of day (7-21h) vs night (22-6h) missing rate, by label."""
    fidx = {f: i for i, f in enumerate(feats)}
    cols = [fidx[f] for f in _HIGHFREQ_FEATS if f in fidx]
    sub = mask[:, :, cols].mean(axis=2)
    night = (hours >= 22) | (hours <= 6)
    rows = []
    for label, sel in [("night(22-6)", night), ("day(7-21)", ~night)]:
        num = (sub * sel).sum(axis=1)
        den = sel.sum(axis=1)
        rate = num / np.maximum(den, 1)
        g0, g1 = rate[y == 0], rate[y == 1]
        U, p = mannwhitneyu(g1, g0, alternative="two-sided")
        rows.append({"period": label, "control": g0.mean(), "patient": g1.mean(),
                     "diff": g1.mean() - g0.mean(), "cliffs_delta": cliffs_delta_from_u(U, len(g1), len(g0)),
                     "p_raw": p})
    return pd.DataFrame(rows)


def generate_missing_pattern_by_label(data_dir, out_dir=None, split=1, unit_minutes=60, target=None):
    """Driver for Layer 1 (co-missing structure, control/patient/diff), Layer 2
    (block bar), and Layer 3 (diurnal + day/night) — the full 3-layer report from
    MTM/analysis/missing_pattern_groups.py."""
    # conditional_missing_matrix/plot_cond_heatmap/plot_corr_heatmap/plot_dendrogram는
    # missing_rate.py에 이관되지 않은 상태(작업 0 조사 결과) — 이 함수를 실제로 부를 때만
    # 실패하도록 로컬 import로 격리.
    from .pre_missing_rate import conditional_missing_matrix, plot_cond_heatmap, plot_corr_heatmap, plot_dendrogram

    data_dir = Path(data_dir)
    out_dir = Path(out_dir) if out_dir else paths.OUTPUTS_ROOT / "analysis" / "label_compare" / data_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)

    d = np.load(resolve_npz(data_dir, target, str(split)), allow_pickle=True)
    x = np.concatenate([d["train_x"], d["val_x"], d["test_x"]], axis=0)
    y = np.concatenate([d["train_y"], d["val_y"], d["test_y"]], axis=0)
    feats = json.load(open(data_dir / "feature_columns.json", encoding="utf-8"))
    sample_ids = json.load(open(data_dir / "sample_ids.json", encoding="utf-8"))
    subject_ids = json.load(open(data_dir / "subject_ids.json", encoding="utf-8"))

    mask = np.isnan(x)
    del x
    feat_period = {f: FEATURE_PERIODS_HOURS.get(f, 1) for f in feats}
    ordered = [f for bf in BLOCKS.values() for f in bf if f in feats]
    ordered += [f for f in feats if f not in ordered]
    ord_idx = [feats.index(f) for f in ordered]

    print("[Layer 1] co-missingness structure")
    M = compute_sample_missrate(mask, feats, unit_minutes)
    M_ord = M[:, ord_idx]
    R_all, R_ctrl, R_pat = spearman_matrix(M_ord), spearman_matrix(M_ord[y == 0]), spearman_matrix(M_ord[y == 1])
    plot_corr_heatmap(R_all, ordered, "Missingness Spearman corr — ALL", out_dir / "L1_corr_all.png")
    plot_corr_heatmap(R_ctrl, ordered, "Missingness Spearman corr — CONTROL", out_dir / "L1_corr_control.png")
    plot_corr_heatmap(R_pat, ordered, "Missingness Spearman corr — PATIENT", out_dir / "L1_corr_patient.png")
    plot_corr_heatmap(R_pat - R_ctrl, ordered, "Missingness corr DIFF (Patient - Control)",
                       out_dir / "L1_corr_diff.png")
    P_cond, _ = conditional_missing_matrix(M_ord)
    plot_cond_heatmap(P_cond, ordered, "Conditional missingness P(col|row) — ALL", out_dir / "L1_conditional.png")
    plot_dendrogram(R_all, ordered, feat_period, out_dir / "L1_dendrogram.png")

    print("[Layer 2] block-level group comparison")
    res, subj, block_names = block_group_test(M, feats, y, np.array(subject_ids))
    res.to_csv(out_dir / "L2_block_group_test.csv", index=False)
    plot_block_bar(res, out_dir / "L2_block_bar.png")

    print("[Layer 3] hour-of-day missingness")
    w_start = np.array([int(s.rsplit("_s", 1)[1]) for s in sample_ids], dtype=np.int64)
    T = mask.shape[1]
    hours = (w_start[:, None] + np.arange(T)[None, :]) % 24
    plot_diurnal_by_label(mask, feats, y, hours, out_dir / "L3_diurnal_highfreq.png")
    dn = daynight_test(mask, feats, y, hours)
    dn.to_csv(out_dir / "L3_daynight_test.csv", index=False)

    print(f"Done -> {out_dir}")
    return res, dn


# =====================================================================
# Cell-level (Sex x AgeGroup) imbalance heatmap
#   (MTM/analysis/imbalance_by_subgroup.py + missing_pattern_report.py, merged)
# =====================================================================

MIN_N = 5  # underpowered threshold


def mannwhitney_z_r(p_vals, c_vals, U):
    """Normal-approximation z (tie-corrected) and effect size r = |z|/sqrt(N)."""
    n1, n2 = len(p_vals), len(c_vals)
    N = n1 + n2
    allv = np.concatenate([np.asarray(p_vals), np.asarray(c_vals)])
    _, counts = np.unique(allv, return_counts=True)
    tie_term = (counts ** 3 - counts).sum()
    mu_U = n1 * n2 / 2.0
    var_U = (n1 * n2 / 12.0) * ((N + 1) - tie_term / (N * (N - 1))) if N > 1 else 0.0
    sigma_U = np.sqrt(var_U) if var_U > 0 else 0.0
    z = (U - mu_U) / sigma_U if sigma_U > 0 else 0.0
    r = abs(z) / np.sqrt(N) if N > 0 else 0.0
    return z, r


def bh_fdr(pvals):
    p = np.asarray(pvals, dtype=float)
    q = np.full_like(p, np.nan)
    idx = np.where(~np.isnan(p))[0]
    if len(idx) == 0:
        return q
    order = idx[np.argsort(p[idx])]
    m = len(order)
    prev = 1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        val = p[i] * m / (rank + 1)
        prev = min(prev, val)
        q[i] = prev
    return q


def compute_cell_imbalance(data_dir, cache_dir=None, target=None) -> pd.DataFrame:
    """Per (Sex, AgeGroup) cell: Patient vs Control missing-rate Mann-Whitney U +
    Cliff's delta + BH-FDR, at the feature / block / device axes. Cells with either
    group's N < MIN_N are flagged 'underpowered' (NaN stats)."""
    data_dir = Path(data_dir)
    d = np.load(resolve_npz(data_dir, target), allow_pickle=True)
    feats = json.load(open(data_dir / "feature_columns.json"))
    subject_ids = np.array(json.load(open(data_dir / "subject_ids.json")))
    X = np.concatenate([d["train_x"], d["val_x"], d["test_x"]], axis=0)
    Y = np.concatenate([d["train_y"], d["val_y"], d["test_y"]], axis=0)
    unit_minutes = 60
    meta_path = data_dir / "meta.json"
    if meta_path.exists():
        unit_minutes = json.loads(meta_path.read_text()).get("unit_minutes", 60)

    M = compute_sample_missrate(np.isnan(X), feats, unit_minutes)
    df = pd.DataFrame(M, columns=feats)
    for bn, bfeats in BLOCKS.items():
        cols = [f for f in bfeats if f in feats]
        df[f"block_{bn}"] = df[cols].mean(axis=1)
    for dv, dfeats in DEVICE_GROUPS.items():
        cols = [f for f in dfeats if f in feats]
        df[f"device_{dv}"] = df[cols].mean(axis=1)
    df["subject_id"] = subject_ids
    df["phq9_label"] = Y

    subj = df.groupby("subject_id").mean(numeric_only=True)
    subj["phq9_label"] = (subj["phq9_label"] >= 0.5).astype(int)
    demo = build_demo_lookup(cache_dir)
    subj = subj.join(demo, how="left").dropna(subset=["Sex", "AgeGroup"])

    axes = ([("feature", f) for f in feats] + [("block", f"block_{bn}") for bn in BLOCKS] +
            [("device", f"device_{dv}") for dv in DEVICE_GROUPS])

    rows = []
    for sex in ["Male", "Female"]:
        for ageg in AGE_LABELS:
            cell = subj[(subj["Sex"] == sex) & (subj["AgeGroup"] == ageg)]
            pat, ctl = cell[cell["phq9_label"] == 1], cell[cell["phq9_label"] == 0]
            for kind, col in axes:
                p_vals, c_vals = pat[col].dropna(), ctl[col].dropna()
                name = col.replace("block_", "").replace("device_", "")
                base = {"sex": sex, "age_group": ageg, "cell": f"{sex}_{ageg}", "kind": kind, "name": name,
                        "n_patient": len(p_vals), "n_control": len(c_vals)}
                if len(p_vals) < MIN_N or len(c_vals) < MIN_N:
                    rows.append({**base, "patient_mean": np.nan, "control_mean": np.nan, "diff": np.nan,
                                 "cliffs_delta": np.nan, "U": np.nan, "z_value": np.nan, "effect_r": np.nan,
                                 "p_value": np.nan, "q_value": np.nan, "significant": False,
                                 "significant_fdr": False, "underpowered": True})
                    continue
                U, p = mannwhitneyu(p_vals, c_vals, alternative="two-sided")
                z, r = mannwhitney_z_r(p_vals, c_vals, U)
                delta = cliffs_delta_from_u(U, len(p_vals), len(c_vals))
                rows.append({**base, "patient_mean": p_vals.mean(), "control_mean": c_vals.mean(),
                             "diff": p_vals.mean() - c_vals.mean(), "cliffs_delta": delta, "U": float(U),
                             "z_value": z, "effect_r": r, "p_value": p, "q_value": np.nan,
                             "significant": bool(p < 0.05), "significant_fdr": False, "underpowered": False})
    res = pd.DataFrame(rows)
    res["q_value"] = bh_fdr(res["p_value"].values)
    res["significant_fdr"] = res["q_value"] < 0.05
    return res


def plot_cell_imbalance_heatmap(res: pd.DataFrame, col_names: list, title: str, out_path):
    """Sex-split (Male | Female) x AgeGroup heatmap of Cliff's delta, with
    underpowered cells hatched and non-significant cells white-washed."""
    # 컬러바는 두 패널이 같은 스케일이라 오른쪽 하나만 둔다(왼쪽 것은 중복).
    fig = plt.figure(figsize=(max(9, len(col_names) * 1.5) * 2, 5.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.03], wspace=0.14)
    axes = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])]
    cax = fig.add_subplot(gs[0, 2])
    for ax, sex in zip(axes, ["Male", "Female"]):
        rows = AGE_LABELS
        mat = np.full((len(rows), len(col_names)), np.nan)
        annot = np.full((len(rows), len(col_names)), "", dtype=object)
        under = np.zeros((len(rows), len(col_names)), dtype=bool)
        nonsig = np.zeros((len(rows), len(col_names)), dtype=bool)
        for i, ageg in enumerate(rows):
            cell = f"{sex}_{ageg}"
            for j, cn in enumerate(col_names):
                r = res[(res.cell == cell) & (res.name == cn)]
                if len(r) == 0:
                    continue
                row = r.iloc[0]
                nP, nC = int(row["n_patient"]), int(row["n_control"])
                if row["underpowered"]:
                    under[i, j] = True
                    annot[i, j] = f"n={nP}/{nC}"
                    continue
                mat[i, j] = row["cliffs_delta"]
                star = "**" if row["significant_fdr"] else ("*" if row["significant"] else "")
                annot[i, j] = f"{row['cliffs_delta']:+.2f}{star}\nn={nP}/{nC}"
                nonsig[i, j] = not row["significant"]

        last = sex == "Female"
        sns.heatmap(mat, ax=ax, xticklabels=col_names, yticklabels=rows, cmap="RdBu_r", vmin=-1, vmax=1,
                    center=0, annot=annot, fmt="", annot_kws={"size": 10},
                    cbar=last, cbar_ax=cax if last else None,
                    cbar_kws={"label": "Cliff's $\\delta$ (patient - control)"},
                    linewidths=0.5, linecolor="white")
        for i in range(len(rows)):
            for j in range(len(col_names)):
                if under[i, j]:
                    ax.add_patch(mpatches.Rectangle((j, i), 1, 1, fill=True, facecolor="#d0d0d0",
                                                     hatch="//", edgecolor="white", lw=0.5, zorder=3))
                elif nonsig[i, j]:
                    ax.add_patch(mpatches.Rectangle((j, i), 1, 1, fill=True, facecolor="white",
                                                     alpha=0.55, edgecolor="none", zorder=3))
        ax.set_title(sex, fontsize=17, weight="bold", pad=10)
        ax.tick_params(axis="both", labelsize=13)
        ax.tick_params(axis="x", rotation=25)
    # 제목은 무엇을 그린 그림인지 한 줄만. 색 의미는 컬러바가, 별표/음영 규칙은 리포트
    # 본문(B-5)이 설명하므로 그림에 범례를 중복해서 싣지 않는다.
    fig.suptitle(title, fontsize=18, weight="bold", y=1.04)
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved: {out_path}")


def generate_cell_imbalance_report(data_dir, out_dir=None, label="high", cache_dir=None, target=None):
    """Full report: pc_table.csv (all cells x axes x stats), device/block heatmaps,
    and a per-cell summary CSV. Re-runnable on augmented data via data_dir/label to
    verify that group-aware augmentation reproduced the target imbalance structure.
    """
    out_dir = Path(out_dir) if out_dir else paths.OUTPUTS_ROOT / "analysis" / "label_compare" / "cell_imbalance"
    out_dir = out_dir / label
    out_dir.mkdir(parents=True, exist_ok=True)

    res = compute_cell_imbalance(data_dir, cache_dir=cache_dir, target=target)
    res.to_csv(out_dir / "pc_table.csv", index=False)
    n_p_sig, n_q_sig = int(res["significant"].sum()), int(res["significant_fdr"].sum())
    print(f"  p<.05: {n_p_sig} -> BH-FDR q<.05 survive: {n_q_sig}")

    plot_cell_imbalance_heatmap(res[res.kind == "device"], list(DEVICE_GROUPS.keys()),
                                 f"Patient vs Control missing imbalance in {label.upper()}  |  cell x DEVICE",
                                 out_dir / "pc_device_heatmap.png")
    plot_cell_imbalance_heatmap(res[res.kind == "block"], list(BLOCKS.keys()),
                                 f"Patient vs Control missing imbalance in {label.upper()}  |  cell x BLOCK",
                                 out_dir / "pc_block_heatmap.png")

    cells = [f"{s}_{a}" for s in ["Male", "Female"] for a in AGE_LABELS]
    score_rows = []
    for cell in cells:
        r = res[(res.cell == cell) & (res.kind.isin(["device", "block"]))]
        rc = res[res.cell == cell]
        if len(rc) == 0:
            continue
        rc = rc.iloc[0]
        powered = r[~r.underpowered]
        score_rows.append({
            "cell": cell, "n_patient": int(rc["n_patient"]), "n_control": int(rc["n_control"]),
            "powered": bool(len(powered) > 0),
            "n_sig_device": int(r[(r.kind == "device") & r.significant].shape[0]),
            "n_sig_block": int(r[(r.kind == "block") & r.significant].shape[0]),
            "mean_abs_cliffs_delta": float(powered["cliffs_delta"].abs().mean()) if len(powered) else np.nan,
        })
    score = pd.DataFrame(score_rows)
    score.to_csv(out_dir / "pc_cell_score.csv", index=False)
    print(f"  saved: {out_dir / 'pc_cell_score.csv'}")
    return res, score


# =====================================================================
# Unsupervised structure check: does missingness alone separate Patient/Control?
#   (MTM/analysis/missing_unsupervised.py)
# =====================================================================

def load_phq9_continuous(cache_dir=None) -> pd.DataFrame:
    cache_dir = Path(cache_dir) if cache_dir else paths.DATA_ROOT / "cache"
    survey_all = pickle.load(open(cache_dir / "survey_all.pkl", "rb"))
    first = survey_all.drop_duplicates("ID", keep="first").set_index("ID")
    col = "PHQ9" if "PHQ9" in first.columns else next(
        (c for c in first.columns if c.upper().startswith("PHQ9")), None)
    if col is None:
        return pd.DataFrame({"subject": first.index, "phq9_mean": np.nan})
    return pd.DataFrame({"subject": first.index, "phq9_mean": first[col]}).reset_index(drop=True)


def patient_level(M, y, subject_ids, phq_df):
    """Sample-level missing rate matrix M (N,C) -> patient-level mean + PHQ9 join."""
    df = pd.DataFrame(M, columns=[f"f{i}" for i in range(M.shape[1])])
    df["subject"] = subject_ids
    df["y"] = y
    grp = df.groupby("subject").agg({**{f"f{i}": "mean" for i in range(M.shape[1])}, "y": "mean"}).reset_index()
    grp["phq9_binary"] = (grp["y"] >= 0.5).astype(int)
    grp = grp.merge(phq_df, on="subject", how="left")
    feat_cols = [f"f{i}" for i in range(M.shape[1])]
    return grp[feat_cols].values.astype(np.float32), grp


def plot_pca(X_scaled, grp, feats, out_dir):
    pca = PCA(n_components=2, random_state=42)
    emb = pca.fit_transform(X_scaled)
    var = pca.explained_variance_ratio_
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    ax = axes[0]
    phq_vals = grp["phq9_mean"].fillna(grp["y"] * 27).values
    sc = ax.scatter(emb[:, 0], emb[:, 1], c=phq_vals, cmap="RdYlBu_r", alpha=0.6, s=18, edgecolors="none")
    plt.colorbar(sc, ax=ax, label="PHQ9 score (patient mean)")
    ax.set_title(f"PCA — colored by continuous PHQ9\nPC1={var[0]*100:.1f}%  PC2={var[1]*100:.1f}%")
    ax.set_xlabel(f"PC1 ({var[0]*100:.1f}%)"); ax.set_ylabel(f"PC2 ({var[1]*100:.1f}%)")

    ax = axes[1]
    colors = {0: "#3498db", 1: "#e74c3c"}
    for g in [0, 1]:
        idx = grp["phq9_binary"].values == g
        ax.scatter(emb[idx, 0], emb[idx, 1], c=colors[g],
                   label=f"{'Control' if g == 0 else 'Patient'} (n={int(idx.sum())})",
                   alpha=0.6, s=18, edgecolors="none")
    ax.set_title(f"PCA — colored by PHQ9 group (binary)\nPC1={var[0]*100:.1f}%  PC2={var[1]*100:.1f}%")
    ax.set_xlabel(f"PC1 ({var[0]*100:.1f}%)"); ax.set_ylabel(f"PC2 ({var[1]*100:.1f}%)")
    ax.legend()

    loadings = pca.components_.T
    top5 = np.argsort(np.abs(loadings[:, 0]))[-5:]
    for i in top5:
        ax.annotate("", xy=(loadings[i, 0] * 3, loadings[i, 1] * 3), xytext=(0, 0),
                    arrowprops=dict(arrowstyle="->", color="gray", lw=1.2))
        ax.text(loadings[i, 0] * 3.3, loadings[i, 1] * 3.3, feats[i], fontsize=7, color="gray")

    plt.tight_layout()
    out = out_dir / "PCA_missingness.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved: {out}")
    return emb, pca


def run_kmeans(X_scaled, emb, grp, out_dir, k_range=(2, 3, 4)):
    sil_scores, best_k, best_sil = {}, 2, -1
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=20)
        lbl = km.fit_predict(X_scaled)
        if len(np.unique(lbl)) > 1:
            s = silhouette_score(X_scaled, lbl)
            sil_scores[k] = s
            if s > best_sil:
                best_sil, best_k = s, k

    km = KMeans(n_clusters=best_k, random_state=42, n_init=20)
    lbl = km.fit_predict(X_scaled)
    grp = grp.copy()
    grp["cluster"] = lbl

    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(9, 7))
    for c in range(best_k):
        idx = lbl == c
        ax.scatter(emb[idx, 0], emb[idx, 1], color=cmap(c), alpha=0.65, s=22, edgecolors="none",
                   label=f"Cluster {c}  (n={int(idx.sum())}, patient={int(grp.loc[idx, 'phq9_binary'].sum())})")
    ax.set_title(f"K-means (k={best_k}, silhouette={best_sil:.3f}) on PCA of patient-level missingness")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2"); ax.legend()
    plt.tight_layout()
    out = out_dir / f"kmeans_k{best_k}_PCA.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved: {out}")

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(list(sil_scores.keys()), list(sil_scores.values()), color="#3498db", alpha=0.8, edgecolor="gray")
    ax.set_xlabel("Number of clusters (k)"); ax.set_ylabel("Silhouette score")
    ax.set_title("K-means: Silhouette score by k")
    ax.set_xticks(list(sil_scores.keys()))
    plt.tight_layout()
    out = out_dir / "kmeans_silhouette.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved: {out}")

    grp[["subject", "cluster", "phq9_binary", "phq9_mean"]].to_csv(out_dir / "kmeans_patient_clusters.csv",
                                                                     index=False)
    return grp, best_k, sil_scores


def plot_patient_dendrogram(X_scaled, grp, out_dir, max_patients=200):
    n = len(X_scaled)
    if n > max_patients:
        rng = np.random.default_rng(42)
        idx = rng.choice(n, max_patients, replace=False)
        X_s, g_s = X_scaled[idx], grp.iloc[idx].reset_index(drop=True)
        title_note = f" (random {max_patients}/{n} patients)"
    else:
        X_s, g_s, title_note = X_scaled, grp.reset_index(drop=True), f" (all {n} patients)"

    Z = linkage(X_s, method="ward")
    fig, ax = plt.subplots(figsize=(max(12, len(X_s) * 0.12), 7))
    dn = dendrogram(Z, ax=ax, color_threshold=0.7 * max(Z[:, 2]), no_labels=True)
    palette = {0: "#3498db", 1: "#e74c3c"}
    for xi, leaf in enumerate(dn["leaves"]):
        g = int(g_s.loc[leaf, "phq9_binary"])
        ax.plot(10 + xi * 10, 0, "o", color=palette[g], markersize=4)
    ax.legend(handles=[mpatches.Patch(facecolor="#3498db", label="Control"),
                        mpatches.Patch(facecolor="#e74c3c", label="Patient")])
    ax.set_title(f"Hierarchical clustering of patients by missingness pattern{title_note}\ndot color = PHQ9 group")
    ax.set_ylabel("Ward distance")
    plt.tight_layout()
    out = out_dir / "hierarchical_patients.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  saved: {out}")


def generate_unsupervised_missingness_clustering(data_dir, out_dir=None, split=1, unit_minutes=60, cache_dir=None,
                                                 target=None):
    """Does missingness alone (no labels) cluster subjects consistent with PHQ9?
    PCA scatter + K-means (silhouette-selected k) + hierarchical dendrogram."""
    data_dir = Path(data_dir)
    out_dir = Path(out_dir) if out_dir else paths.OUTPUTS_ROOT / "analysis" / "label_compare" / "unsupervised"
    out_dir.mkdir(parents=True, exist_ok=True)

    d = np.load(resolve_npz(data_dir, target, str(split)), allow_pickle=True)
    x = np.concatenate([d["train_x"], d["val_x"], d["test_x"]], axis=0)
    y = np.concatenate([d["train_y"], d["val_y"], d["test_y"]], axis=0)
    feats = json.load(open(data_dir / "feature_columns.json"))
    subject_ids = json.load(open(data_dir / "subject_ids.json"))

    M = compute_sample_missrate(np.isnan(x), feats, unit_minutes)
    phq_df = load_phq9_continuous(cache_dir)
    X_pat, grp = patient_level(M, y, subject_ids, phq_df)
    X_scaled = StandardScaler().fit_transform(X_pat)

    emb, pca = plot_pca(X_scaled, grp, feats, out_dir)
    grp_clustered, best_k, sil_scores = run_kmeans(X_scaled, emb, grp, out_dir)
    plot_patient_dendrogram(X_scaled, grp, out_dir)
    print(f"Done -> {out_dir}")
    return grp_clustered, sil_scores


# =====================================================================
# Performance ~ demographics GEE partial-effect plot
#   (MTM/analysis/lmm_effect_size.py's build_df/run_inference machinery +
#   MTM/analysis/lmm_partial_effect_patient.py's headline-finding figure)
#
# Brought back in per explicit instruction: this shows "baseline model gets
# worse with more patient-group missingness, the augmented model flips to
# better" — a headline claim, not out of scope. `statsmodels` is imported
# lazily (function-local, not module-level) because this project's other
# conda env (coformer) does not have statsmodels installed and post_subgroup_cm.py
# imports AGE_LABELS/build_demo_lookup from this module in both envs — a
# module-level `import statsmodels` would break that shared import path.
#
# The other 9 MTM/analysis/lmm_*.py files were NOT migrated — see the
# migration report for a one-line summary of each and the reasoning.
# =====================================================================

def _load_test_arrays(datapath, target):
    """target: "phq9"|"gad7" — processed_data/1_{target}.npz 파일명에 필요
    (예전엔 1.npz로 하드코딩돼 있어서 지금의 target-suffixed 레이아웃에서 항상
    FileNotFoundError였다 — 작업 1/3 진행 중 발견해 같이 고침).

    test_smids(window_id): sample_ids.json이 subject_ids.json과 같은 순서(train+val+test
    concat)로 저장돼 있다는 전제(build._combine_mtm/step3_mtm 참고)로 같은 방식(뒤
    n_test개)으로 슬라이스 — 작업 0821 A-2, CoFormer 쪽 window_id와 동일 개념."""
    if target not in {"phq9", "gad7"}:
        raise ValueError(f"unsupported target: {target}")
    datapath = Path(datapath)
    d = np.load(datapath / "processed_data" / f"1_{target}.npz", allow_pickle=True)
    feats = json.load(open(datapath / "feature_columns.json"))
    all_sids = np.array(json.load(open(datapath / "subject_ids.json")))
    all_smids = json.load(open(datapath / "sample_ids.json"))
    n_train, n_val = d["train_x"].shape[0], d["val_x"].shape[0]
    test_x = d["test_x"]
    test_y = d["test_y"].reshape(-1)
    test_sids = all_sids[n_train + n_val:]
    test_smids = all_smids[n_train + n_val:]
    unit_minutes = json.loads((datapath / "meta.json").read_text())["unit_minutes"]
    return test_x, test_y, test_sids, test_smids, feats, unit_minutes



# =====================================================================
# LMM effect-size (full CLI + forest plot + GLMM option)
#   (MTM/analysis/lmm_effect_size.py, in full)
# =====================================================================

LMM_FACTOR_LABELS = {
    "age_z": "Age (older→)", "sex_F": "Sex (Female)",
    "patient": "Patient (vs Control)", "missrate_z": "Missing rate (higher→)",
    "patient:missrate_z": "Patient x Missing rate",
}


def build_lmm_missingness_df(datapath, target):
    """Window-level dataframe (missrate continuous + age/sex/patient covariates)
    for a MixedLM missingness~demographics fit — no checkpoint/inference needed
    (Y=missrate itself). Ported from lmm_effect_size.py's
    `build_df(mode="missingness")`; shares `_load_test_arrays`/`build_demo_lookup`
    with `build_lmm_performance_df` above (mode="performance")."""
    test_x, test_y, test_sids, _test_smids, feats, unit_minutes = _load_test_arrays(datapath, target)
    M = compute_sample_missrate(np.isnan(test_x), feats, unit_minutes)
    win_missrate = M.mean(axis=1)

    df = pd.DataFrame({"subject": [str(s) for s in test_sids],
                       "label": test_y.astype(int), "missrate": win_missrate})
    demo = build_demo_lookup()
    df = df.join(demo, on="subject").dropna(subset=["Sex", "AgeGroup"])
    df["age_ord"] = df["AgeGroup"].map({a: i for i, a in enumerate(AGE_LABELS)}).astype(float)
    df["sex_F"] = (df["Sex"] == "Female").astype(int)
    df["patient"] = df["label"]
    df["age_z"] = (df["age_ord"] - df["age_ord"].mean()) / df["age_ord"].std()
    df["missrate_z"] = (df["missrate"] - df["missrate"].mean()) / df["missrate"].std()
    return df


def lmm_forest_plot(coef, title, out_path):
    c = coef[coef.index != "Intercept"].iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.7 * len(c) + 1.5))
    y = np.arange(len(c))
    ax.errorbar(c["estimate"], y, xerr=1.96 * c["SE"], fmt="o", color="#2c3e50",
                ecolor="#7f8c8d", elinewidth=2, capsize=4, ms=7)
    ax.axvline(0, color="#e74c3c", ls="--", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels([LMM_FACTOR_LABELS.get(i, i) for i in c.index])
    for yi, (_, r) in zip(y, c.iterrows()):
        star = "***" if r["p"] < .001 else "**" if r["p"] < .01 else "*" if r["p"] < .05 else "ns"
        ax.text(r["estimate"], yi + 0.18, f"z={r['z']:+.2f} {star}", fontsize=8, ha="center")
    ax.set_ylim(-0.6, len(c) - 1 + 0.6)  # 맨 위 점의 z값 텍스트가 title과 안 겹치게 여백 확보
    ax.set_xlabel("coefficient (log-odds / std outcome)  ±95% CI")
    ax.set_title(title, fontsize=12, weight="bold", pad=16)
    ax.grid(axis="x", alpha=0.3); ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(out_path, dpi=150, bbox_inches="tight"); plt.close()
    print(f"  saved: {out_path}")
    return out_path


def run_lmm_effect_size(mode, datapath, target, ckpt_path=None, tag="", glmm=False,
                        interaction=False, out_dir=None):
    """"어떤 요인(나이·성별·환자여부·결측률)이 결과를 좌우하는가"를 셀별 쪼개기 대신
    전체 표본을 한 모형에 넣어 통계적으로 추정 (셀별 Mann-Whitney의 BH-FDR 다중비교
    탈락 문제를 full-N mixed model로 대체). Ported from MTM/analysis/lmm_effect_size.py
    in full (CLI options, GLMM, forest plot) — no hardcoded datapath/ckpt defaults
    (the original hardcoded a specific baseline dataset/checkpoint under
    `/home/hail/robot_ai/MTM/...`; both are now required-by-mode arguments).

    mode="performance": Y=window-level correct(0/1) from a trained MTM checkpoint
      (GEE logistic, subject cluster-robust SE; --ckpt required).
    mode="missingness": Y=window-level period-adjusted missing rate (continuous)
      (MixedLM, subject random intercept; no checkpoint needed).
    tag: output filename suffix (e.g. "_augmented") so per-model results don't overwrite.
    glmm: also fit BinomialBayesMixedGLM (random intercept) for mode="performance"
      (slow, off by default — GEE cluster-robust SE already handles repeated measures).
    interaction: adds patient:missrate_z to mode="performance" — distinguishes
      "patient accuracy gain is proportional to missingness" from a pure patient effect.
    """
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    out_dir = Path(out_dir) if out_dir else paths.OUTPUTS_ROOT / "analysis" / "lmm_effect_size"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[*] mode={mode}  datapath={datapath}  building analysis frame ...")
    if mode == "performance":
        if ckpt_path is None:
            raise ValueError("mode='performance' requires ckpt_path")
        from .post_lmm_performance import build_lmm_performance_df  # 학습 후 분석 모듈 (순환 import 방지용 지연 import)
        df = build_lmm_performance_df(datapath, ckpt_path, target)
    elif mode == "missingness":
        df = build_lmm_missingness_df(datapath, target)
    else:
        raise ValueError(f"unknown mode: '{mode}'")
    print(f"  n_windows={len(df)}  n_subjects={df['subject'].nunique()}  "
          f"patient_windows={int(df.patient.sum())}")

    factors = "C(AgeGroup) + sex_F + patient + missrate_z"
    if mode == "performance" and interaction:
        factors += " + patient:missrate_z"

    if mode == "performance":
        formula = f"correct ~ {factors}"
        print(f"[*] GEE logistic (cluster=subject): {formula}")
        gee = smf.gee(formula, groups="subject", data=df,
                      family=sm.families.Binomial(),
                      cov_struct=sm.cov_struct.Exchangeable()).fit()
        coef = pd.DataFrame({"estimate": gee.params, "SE": gee.bse,
                             "z": gee.tvalues, "p": gee.pvalues})
        coef["OR"] = np.exp(coef["estimate"])
        if glmm:
            try:
                from statsmodels.genmod.bayes_mixed_glm import BinomialBayesMixedGLM
                print("[*] BinomialBayesMixedGLM (random intercept=subject) ...")
                glmm_fit = BinomialBayesMixedGLM.from_formula(
                    formula, {"subject": "0 + C(subject)"}, df).fit_vb()
                fe = list(glmm_fit.model.exog_names)
                coef["glmm_estimate"] = [glmm_fit.fe_mean[fe.index(n)] if n in fe else np.nan
                                         for n in coef.index]
            except Exception as e:
                print(f"  (GLMM 생략: {e})")
        outcome_desc = "P(correct)"
    else:
        formula = f"missrate ~ {factors.replace('missrate_z + ', '').replace(' + missrate_z', '')}"
        print(f"[*] MixedLM (random intercept=subject): {formula}")
        md = smf.mixedlm(formula, df, groups=df["subject"]).fit()
        coef = pd.DataFrame({"estimate": md.params, "SE": md.bse,
                             "z": md.tvalues, "p": md.pvalues})
        # random effect var("Group Var") 행만 제외 — 예전 str.contains("Group")은 C(AgeGroup) 고정효과
        # 계수까지 같이 지워서 missingness 모형 결과표/forest plot에서 나이 항이 통째로 빠졌다(0908 수정).
        coef = coef[~coef.index.str.endswith(" Var")]
        outcome_desc = "period-adjusted missing rate"

    coef.index.name = "term"
    coef.to_csv(out_dir / f"lmm_{mode}{tag}_coef.csv")
    print(f"  saved: {out_dir / f'lmm_{mode}{tag}_coef.csv'}")

    rank = coef[coef.index != "Intercept"].reindex(
        coef[coef.index != "Intercept"]["z"].abs().sort_values(ascending=False).index)
    print(f"\n[effect size 순위 — outcome={outcome_desc}, |z| 내림차순]")
    for term, r in rank.iterrows():
        star = "***" if r["p"] < .001 else "**" if r["p"] < .01 else "*" if r["p"] < .05 else "ns"
        lab = LMM_FACTOR_LABELS.get(term, term)
        extra = f", OR={r['OR']:.2f}" if "OR" in coef.columns else ""
        print(f"  {lab:24s} estimate={r['estimate']:+.3f}{extra} "
              f"z={r['z']:+.2f} p={r['p']:.3g} {star}")

    lmm_forest_plot(coef, f"Effect sizes on {outcome_desc}  ({mode}{tag})",
                    out_dir / f"lmm_{mode}{tag}_forest.png")
    print("\nDone.")
    return coef


# =====================================================================
# LMM robustness checks (VIF / residuals / convergence / ANOVA triangulation /
# omitted-covariate check) — validates lmm_effect_size's conclusions, doesn't
# produce new ones.
#   (MTM/analysis/lmm_robustness_checks.py, in full)
# =====================================================================

def _build_lmm_base_df(datapath, target):
    """Base window-level frame (AgeGroup/sex_F/patient only — no missrate/correct
    outcome column yet, callers add their own Y). Ported from
    MTM/analysis/lmm_effect_size_by_block.py's `build_base_df()` — only this one
    function is migrated from that file (not its own block-heatmap CLI), since
    lmm_robustness_checks.py needs it as a hard dependency and that file itself
    wasn't in scope for this migration.

    age는 연속형 age_z가 아니라 범주형 C(AgeGroup)으로 모형에 들어간다(작업 4) —
    증강 자체가 age group로 정의되므로. age_ord는 남겨둠: _lmm_check_vif의 collinearity
    체크용(VIF는 스케일 불변이라 age_z든 age_ord든 결과 동일)과, 이 df를 안 쓰는
    _plot_partial_effect_patient_panel류의 다른 continuous-age 플롯과는 무관."""
    test_x, test_y, test_sids, _test_smids, feats, unit_minutes = _load_test_arrays(datapath, target)
    M = compute_sample_missrate(np.isnan(test_x), feats, unit_minutes)

    demo = build_demo_lookup()
    base = pd.DataFrame({"subject": [str(s) for s in test_sids]})
    base = base.join(demo, on="subject")
    keep = base["Sex"].notna() & base["AgeGroup"].notna()
    base = base[keep].reset_index(drop=True)
    M = M[keep.values]

    base["age_ord"] = base["AgeGroup"].map({a: i for i, a in enumerate(AGE_LABELS)}).astype(float)
    base["sex_F"] = (base["Sex"] == "Female").astype(int)
    base["patient"] = test_y[keep.values].astype(int)
    return base, M, feats


def _lmm_check_vif(base, cols=("age_ord", "sex_F", "patient")):
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    cols = list(cols)
    X = base[cols].copy()
    X["const"] = 1.0
    rows = []
    for i, col in enumerate(cols):
        rows.append({"term": col, "VIF": variance_inflation_factor(X.values, i)})
    df = pd.DataFrame(rows)
    df["flag"] = df["VIF"].apply(lambda v: "OK" if v < 5 else "주의" if v < 10 else "위험")
    return df


def _lmm_check_residuals(base, M, feats, blocks=None):
    """8개 블록 전부(수렴 성공한 것만) 잔차 진단 — H_hr_rr 하나만 보면 8개 중 가장
    연속형에 가까운 블록만 보는 셈이라, Y가 4~6종류뿐인 블록의 위반이 더 클 위험을 놓친다."""
    import statsmodels.formula.api as smf
    from scipy import stats as sps

    if blocks is None:
        blocks = list(BLOCKS)
    rows = []
    for block in blocks:
        cols = [feats.index(f) for f in BLOCKS[block] if f in feats]
        df = base.copy()
        df["missrate"] = M[:, cols].mean(axis=1)
        if df["missrate"].nunique() < 3:
            continue  # 사실상 상수 -> MixedLM 자체가 의미 없음
        try:
            md = smf.mixedlm("missrate ~ C(AgeGroup) + sex_F + patient", df, groups=df["subject"]).fit()
        except Exception as e:
            rows.append({"block": block, "n_resid": len(df), "resid_mean": np.nan,
                         "skew": np.nan, "kurtosis": np.nan, "shapiro_p": np.nan,
                         "shapiro_n_sampled": 0, "verdict": f"fit 실패: {e}"})
            continue
        resid = md.resid
        n_sample = min(5000, len(resid))
        _, shap_p = sps.shapiro(resid.sample(n_sample, random_state=0))
        ok = abs(resid.skew()) < 0.5 and abs(resid.kurtosis()) < 0.5
        rows.append({
            "block": block, "n_resid": len(resid), "resid_mean": resid.mean(),
            "skew": resid.skew(), "kurtosis": resid.kurtosis(),
            "shapiro_p": shap_p, "shapiro_n_sampled": n_sample,
            "verdict": "형식적 위반이나 |skew|,|kurtosis|<0.5로 경미" if ok else "위반 크기 큼 — 재검토 필요",
        })
    return pd.DataFrame(rows)


def _lmm_check_omitted_covariates(base, M, cache_dir=None):
    """build_demo_lookup()이 Sex/Age만 뽑아써서, 여태 모델에 한 번도 안 들어간
    BMI(Height/Weight)/GAD7(불안)/source(설문회차, 잠재적 배치효과)를 통제 변수로
    추가했을 때 age/sex/patient 계수가 버티는지 확인."""
    import statsmodels.formula.api as smf

    cache_dir = Path(cache_dir) if cache_dir else paths.DATA_ROOT / "cache"
    survey = pickle.load(open(cache_dir / "survey_all.pkl", "rb"))
    first = survey.drop_duplicates("ID", keep="first").set_index("ID")
    ext = pd.DataFrame({
        "bmi": first["Weight"] / (first["Height"] / 100) ** 2,
        "gad7": first["GAD7_Score"],
        "source_grp": first["source"].astype(str).str.split("_").str[0],
    })
    df = base.copy()
    df["missrate"] = M.mean(axis=1)
    df = df.join(ext, on="subject").dropna(subset=["bmi", "gad7", "source_grp"])
    df["bmi_z"] = (df.bmi - df.bmi.mean()) / df.bmi.std()
    df["gad7_z"] = (df.gad7 - df.gad7.mean()) / df.gad7.std()

    m0 = smf.mixedlm("missrate ~ C(AgeGroup) + sex_F + patient", df, groups=df["subject"]).fit()
    m1 = smf.mixedlm("missrate ~ C(AgeGroup) + sex_F + patient + bmi_z + gad7_z + C(source_grp)",
                     df, groups=df["subject"]).fit()

    rows = []
    for t in list(m0.params.index):
        if t == "Intercept" or "Group Var" in t:
            continue
        rows.append({"term": t, "model": "baseline(공변량 없음)",
                     "estimate": m0.params[t], "z": m0.tvalues[t], "p": m0.pvalues[t]})
    for t in list(m1.params.index):
        if t == "Intercept" or "Group Var" in t:
            continue
        rows.append({"term": t, "model": "BMI+GAD7+회차 통제 후",
                     "estimate": m1.params[t], "z": m1.tvalues[t], "p": m1.pvalues[t]})
    out = pd.DataFrame(rows)
    out["n_windows"] = len(df)
    out["n_subjects"] = df["subject"].nunique()
    return out


def _lmm_check_convergence(base, M, feats):
    import warnings

    import statsmodels.formula.api as smf

    rows = []
    for bn, bfeats in BLOCKS.items():
        cols = [feats.index(f) for f in bfeats if f in feats]
        df = base.copy()
        df["missrate"] = M[:, cols].mean(axis=1)
        with warnings.catch_warnings(record=True) as wlist:
            warnings.simplefilter("always")
            md = smf.mixedlm("missrate ~ C(AgeGroup) + sex_F + patient", df, groups=df["subject"]).fit()
        rows.append({"block": bn, "converged": md.converged, "n_warnings": len(wlist),
                     "n_unique_y": df["missrate"].nunique()})
    return pd.DataFrame(rows)


def _lmm_fema_gee_reanalysis(base, M, feats):
    """W_ema는 window당 값이 5개뿐인 사실상 이산변수라 연속형 MixedLM이 부적합
    (수렴 실패) -> 성능 LMM과 동일하게 GEE 로지스틱으로 대체."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    cols = [feats.index(f) for f in BLOCKS["W_ema"] if f in feats]
    df = base.copy()
    df["missrate"] = M[:, cols].mean(axis=1)
    df["any_ema"] = (df["missrate"] < 1.0).astype(int)
    gee = smf.gee("any_ema ~ C(AgeGroup) + sex_F + patient", groups="subject", data=df,
                  family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
    return (pd.DataFrame({"estimate": gee.params, "SE": gee.bse, "z": gee.tvalues, "p": gee.pvalues})
            .reset_index().rename(columns={"index": "term"}))


def _lmm_anova_subject_level(base, M):
    from statsmodels.formula.api import ols
    from statsmodels.stats.anova import anova_lm

    base = base.copy()
    base["missrate"] = M.mean(axis=1)
    subj = base.groupby("subject").agg(
        missrate=("missrate", "mean"), AgeGroup=("AgeGroup", "first"),
        Sex=("Sex", "first"), patient=("patient", lambda y: int(y.mean() >= 0.5)),
    ).reset_index()
    subj["patient_f"] = subj["patient"].map({0: "Control", 1: "Patient"})
    model = ols("missrate ~ C(AgeGroup) + C(Sex) + C(patient_f)", data=subj).fit()
    table = anova_lm(model, typ=2).reset_index().rename(columns={"index": "term"})
    table.attrs["n_subjects"] = len(subj)
    return table


def run_lmm_robustness_checks(datapath, target, out_dir=None, cache_dir=None):
    """"돌려보니 되던데요"가 아니라 논문에 실릴 수 있는 수준인지 확인하기 위한 5가지
    체크(VIF/잔차진단/수렴여부/ANOVA삼각검증/누락공변량). 이 함수 자체는 새 결론을
    만들지 않고, lmm_effect_size의 기존 결론이 버티는지 확인한다. Ported from
    MTM/analysis/lmm_robustness_checks.py in full — no hardcoded datapath/cache_dir
    (both are now arguments)."""
    out_dir = Path(out_dir) if out_dir else paths.OUTPUTS_ROOT / "analysis" / "lmm_effect_size"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("[*] building base frame (baseline test split) ...")
    base, M, feats = _build_lmm_base_df(datapath, target)
    print(f"  n_windows={len(base)}  n_subjects={base['subject'].nunique()}")

    print("\n[1/5] VIF (다중공선성)")
    vif = _lmm_check_vif(base)
    vif.to_csv(out_dir / "robustness_vif.csv", index=False)
    print(vif.to_string(index=False))

    print("\n[2/5] 8개 블록 MixedLM 수렴 여부")
    conv = _lmm_check_convergence(base, M, feats)
    conv.to_csv(out_dir / "robustness_convergence.csv", index=False)
    print(conv.to_string(index=False))

    print("\n[3/5] 잔차 진단 — 8개 블록 전부 (수렴 성공한 블록만)")
    converged_blocks = conv.loc[conv.converged, "block"].tolist()
    resid = _lmm_check_residuals(base, M, feats, blocks=converged_blocks)
    resid.to_csv(out_dir / "robustness_residual_diagnostics.csv", index=False)
    print(resid.to_string(index=False))

    fema = None
    if not conv.loc[conv.block == "W_ema", "converged"].iloc[0]:
        print("\n  -> W_ema 수렴 실패 확인됨. GEE 로지스틱(Y=any_ema)으로 재분석:")
        fema = _lmm_fema_gee_reanalysis(base, M, feats)
        fema.to_csv(out_dir / "robustness_fema_gee_reanalysis.csv", index=False)
        print(fema.to_string(index=False))

    print("\n[4/5] ANOVA 삼각검증 (subject 단위, 반복측정 없음)")
    anova = _lmm_anova_subject_level(base, M)
    anova.to_csv(out_dir / "robustness_anova_subject_level.csv", index=False)
    print(f"  n_subjects={anova.attrs['n_subjects']}")
    print(anova.to_string(index=False))

    print("\n[5/5] 누락 공변량 체크 (BMI/GAD7/설문회차 통제 후 age/sex/patient 버티는지)")
    omitted = _lmm_check_omitted_covariates(base, M, cache_dir=cache_dir)
    omitted.to_csv(out_dir / "robustness_omitted_covariates.csv", index=False)
    print(f"  n_windows={omitted['n_windows'].iloc[0]}  n_subjects={omitted['n_subjects'].iloc[0]}")
    print(omitted.to_string(index=False))

    lines = ["# LMM Robustness Checks\n"]
    lines.append(f"- 표본: baseline test split, n_windows={len(base)}, n_subjects={base['subject'].nunique()}\n")
    lines.append("\n## 1. VIF (다중공선성)\n")
    lines.append(vif.to_markdown(index=False) + "\n")
    lines.append("\n## 2. 수렴 여부 (8개 블록)\n")
    lines.append(conv.to_markdown(index=False) + "\n")
    lines.append("\n## 3. 잔차 진단 (수렴 성공한 블록 전부)\n")
    lines.append(resid.to_markdown(index=False) + "\n")
    if fema is not None:
        lines.append("\n## 3-1. W_ema GEE 재분석 (수렴 실패로 인한 대체)\n")
        lines.append(fema.to_markdown(index=False) + "\n")
    lines.append("\n## 4. ANOVA 삼각검증 (subject 단위)\n")
    lines.append(anova.to_markdown(index=False) + "\n")
    lines.append("\n## 5. 누락 공변량 체크 (BMI/GAD7/설문회차)\n")
    lines.append(omitted.to_markdown(index=False) + "\n")
    (out_dir / "robustness_summary.md").write_text("".join(lines))
    print(f"\n  saved summary: {out_dir / 'robustness_summary.md'}")
    print("\nDone.")
    return {"vif": vif, "convergence": conv, "residuals": resid, "fema": fema,
            "anova": anova, "omitted_covariates": omitted}




if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["pattern_by_label", "cell_imbalance", "unsupervised",
                                       "demographics", "lmm_effect_size", "lmm_robustness_checks"],
                    default="pattern_by_label")
    ap.add_argument("--data_dir", type=str, default=None)
    ap.add_argument("--out_dir", type=str, default=None)
    ap.add_argument("--label", type=str, default="high")
    ap.add_argument("--lmm_mode", choices=["missingness", "performance"], default="missingness",
                    help="--mode lmm_effect_size only (performance 는 학습 후 분석: post_lmm_performance.py 참조)")
    ap.add_argument("--datapath", type=str, default=None, help="--mode lmm_effect_size/lmm_robustness_checks")
    ap.add_argument("--ckpt", type=str, default=None, help="--lmm_mode performance 일 때만")
    ap.add_argument("--tag", type=str, default="", help="--mode lmm_effect_size output filename suffix")
    ap.add_argument("--glmm", action="store_true")
    ap.add_argument("--interaction", action="store_true")
    ap.add_argument("--target", choices=["phq9", "gad7"], default=None,
                    help="processed_data/1_{target}.npz 파일명에 필요 (생략 시 1.npz 또는 유일한 1_*.npz 자동 탐색)")
    args = ap.parse_args()

    if args.mode == "pattern_by_label":
        generate_missing_pattern_by_label(args.data_dir, args.out_dir, target=args.target)
    elif args.mode == "cell_imbalance":
        generate_cell_imbalance_report(args.data_dir, args.out_dir, label=args.label, target=args.target)
    elif args.mode == "unsupervised":
        generate_unsupervised_missingness_clustering(args.data_dir, args.out_dir, target=args.target)
    elif args.mode == "lmm_effect_size":
        if args.datapath is None or args.target is None:
            raise SystemExit("--datapath 와 --target 이 필요함 (--mode lmm_effect_size)")
        if args.lmm_mode == "performance" and args.ckpt is None:
            raise SystemExit("--ckpt is required for --lmm_mode performance")
        run_lmm_effect_size(args.lmm_mode, args.datapath, args.target, args.ckpt, tag=args.tag,
                            glmm=args.glmm, interaction=args.interaction, out_dir=args.out_dir)
    elif args.mode == "lmm_robustness_checks":
        if args.datapath is None or args.target is None:
            raise SystemExit("--datapath 와 --target 이 필요함 (--mode lmm_robustness_checks)")
        run_lmm_robustness_checks(args.datapath, args.target, out_dir=args.out_dir)
    else:
        demographics_summary(out_dir=args.out_dir)
