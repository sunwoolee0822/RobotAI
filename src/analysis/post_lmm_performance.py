"""
post_lmm_performance.py
=======================
[학습 후 분석] 학습된 MTM/CoFormer 체크포인트의 창 단위 예측을 인구통계·결측률과 함께 회귀에 넣는 부분.
원래 pre_label_compare.py 에 같이 있던 것을 "학습 전 / 학습 후" 로 나누면서 분리했다.
  - build_lmm_performance_df / _run_mtm_inference : MTM 체크포인트 -> baseline test 창 단위 df (correct, nll, missrate_group ...)
  - plot_partial_effect_patient                   : baseline vs augmented 모델의 환자 결측률 partial-effect 그림
  - build_lmm_coformer_df / run_lmm_effect_size_coformer : CoFormer 추론 CSV 로 같은 GEE 재현
  - build_strategy_long_df / run_strategy_lmm      : strategy 를 예측변수로 넣은 단일 long-format LMM
공용 헬퍼(AGE_LABELS, build_demo_lookup, _load_test_arrays, lmm_forest_plot, run_lmm_effect_size ...)는
pre_label_compare 에서 가져온다.

사용:
  python -m src.analysis.post_lmm_performance --mode lmm_effect_size --datapath ... --ckpt ... --target phq9
  python -m src.analysis.post_lmm_performance --mode lmm_effect_size_coformer --tag baseline
  python -m src.analysis.post_lmm_performance --mode partial_effect_patient --baseline_datapath ... --baseline_ckpt ... --augmented_datapath ... --augmented_ckpt ... --target phq9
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
from scipy.stats import mannwhitneyu

from .. import paths
from ..augment.grouping import BLOCKS, FEATURE_PERIODS_HOURS, compute_sample_missrate
from ..augment.profile import DEVICE_GROUPS
from .pre_label_compare import (  # noqa: F401  (공용 헬퍼/상수)
    AGE_BINS, AGE_LABELS, LABEL_NAMES, LABEL_COLORS, LMM_FACTOR_LABELS, MIN_N,
    build_demo_lookup, encode_sex, cliffs_delta_from_u, resolve_npz, load_and_aggregate,
    _load_test_arrays, bh_fdr, mannwhitney_z_r, lmm_forest_plot, run_lmm_effect_size,
    build_lmm_missingness_df, _build_lmm_base_df, _lmm_check_vif,
)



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

def _report_test_split_mismatch_mtm(strategy_root, canonical_root):
    """CoFormer 쪽 attention_viz._report_test_split_mismatch와 동일한 목적/근거/한계(그
    docstring의 "subject 집합뿐 아니라 window 집합까지" 설명 참고)의 MTM 버전 — dense
    npz(train_x/val_x/test_x split 경계)로 test subject/window(sample_id) 집합을 비교해
    stdout에 보고만 한다(중단하지 않음). grouping.split_low_high()/build._combine_mtm()이
    CoFormer와 같은 이유로 strategy마다 다른 test population을 만든다(모듈 docstring 참고)."""
    def _test_windows(root):
        npzs = sorted((root / "processed_data").glob("1_*.npz"))
        if not npzs:
            return None
        d = np.load(npzs[0], allow_pickle=True)
        sids = np.array(json.load(open(root / "subject_ids.json")))
        smids = json.load(open(root / "sample_ids.json"))
        n_tr, n_va = d["train_x"].shape[0], d["val_x"].shape[0]
        return (set(sids[n_tr + n_va:].astype(str).tolist()),
                set(smids[n_tr + n_va:]))

    own = _test_windows(strategy_root)
    can = _test_windows(canonical_root)
    if own is None or can is None:
        missing = strategy_root if own is None else canonical_root
        print(f"[!] test split 비교 건너뜀 (processed_data/1_*.npz 없음: {missing})")
        return
    own_test_subjects, own_test_windows = own
    can_test_subjects, can_test_windows = can

    if own_test_windows == can_test_windows:
        print(f"  test split 확인: strategy own test windows == canonical test windows "
              f"({len(own_test_windows)}개, subject {len(own_test_subjects)}명) — 우연히 완전히 "
              f"일치, 그래도 canonical 소스를 계속 사용")
        return
    only_own_w = own_test_windows - can_test_windows
    only_can_w = can_test_windows - own_test_windows
    only_own_s = own_test_subjects - can_test_subjects
    only_can_s = can_test_subjects - own_test_subjects
    print(f"[!] test split 불일치 확인됨 — window 단위: strategy own={len(own_test_windows)}개, "
          f"canonical(baseline)={len(can_test_windows)}개, own에만={len(only_own_w)}개, "
          f"canonical에만={len(only_can_w)}개 | subject 단위: own={len(own_test_subjects)}명, "
          f"canonical={len(can_test_subjects)}명, own에만={len(only_own_s)}명, "
          f"canonical에만={len(only_can_s)}명 "
          f"-> canonical(baseline)만 사용해 strategy 간 평가를 통일함")


def _run_mtm_inference(datapath, ckpt_path, target, test_datapath=None, gpu=0):
    """Run a trained MTM checkpoint, return (preds, labels, prob_true).

    Uses `src.models.mtm.MTMModule`/`RunConfigView`/`load_run_config` — NOT
    pristine `tasks.clsf_module.ClassificationModule`/`config.mtm_clsf_config.
    MTM_Custom_V2_Auto` (the original `lmm_effect_size.py::run_inference` used
    those, but neither exists/works against the pristine `external/mtm`
    submodule the way the old working copy's modified versions did — see
    `src.analysis.post_attention_viz.resolve_config`'s docstring for the full
    explanation; this is the same fix applied there and in post_subgroup_cm.py).

    target: "phq9"|"gad7" — RaindropDataModule의 split_idx는 train_mtm.py와 동일하게
    f"1_{target}"(processed_data/1_{target}.npz를 가리키는 문자열 키)이어야 한다.
    이전엔 정수 1을 그대로 넘겨 processed_data/1.npz(존재하지 않음)를 찾다가
    UEA가 아닌 데이터셋 분기(_setup_raindrop, P12/P19/PAM 전용)로 빠져 KeyError가
    났다 — 작업 3 스모크테스트 중 발견해 같이 고침.

    test_datapath: 실제 test 배열을 읽어올 데이터셋(기본값: datapath 자신). 모델 구조/
    하이퍼파라미터(config)는 여전히 datapath(체크포인트가 학습된 own dataset)에서 읽되,
    RaindropDataModule에는 test_datapath를 넘겨 test_dataloader가 그쪽 test split을 쓰게
    한다 — 작업 0821 B: strategy 간 test population을 단일 소스(보통 datasets/baseline)로
    통일하기 위함(build_lmm_performance_df 호출부 docstring 참고). num_chn/window 크기는
    같은 target 안에서 모든 strategy 데이터셋이 동일한 feature 전체집합을 쓰므로 architecture
    mismatch 위험은 없다.

    gpu: 추론에 쓸 (CUDA_VISIBLE_DEVICES 마스킹 이후) 논리적 GPU 인덱스. 체크포인트는
    학습 당시의 물리 GPU(cuda:N)를 그대로 저장하므로, 지금 프로세스에서 보이는 GPU
    개수가 그때와 다르면(예: CUDA_VISIBLE_DEVICES로 1개만 보이는데 체크포인트는 cuda:2
    에서 저장됨) map_location 없이 load_from_checkpoint를 부르면 "Attempting to
    deserialize object on CUDA device N but torch.cuda.device_count() is M" 에러가
    난다 — 그래서 map_location을 명시로 강제한다."""
    import torch

    from .. import paths as _paths
    from ..models.mtm import MTMModule, RunConfigView, load_run_config
    from ..vendor import vendor_ctx

    config = RunConfigView(load_run_config(str(datapath)))
    test_datapath = Path(test_datapath) if test_datapath else Path(datapath)
    with vendor_ctx(_paths.EXTERNAL_MTM):
        from data_modules.raindrop import RaindropDataModule
        # compact=True: train_mtm.py도 config가 아니라 리터럴로 넘김(custom_v2.yaml에
        # compact 키 자체가 없어 config.compact는 항상 AttributeError였다 — 작업 3
        # 스모크테스트 중 발견해 같이 고침).
        rdm = RaindropDataModule(str(test_datapath), f"1_{target}", config.batch_size,
                                 dataset=config.dataset, compact=True)
        test_loader = rdm.test_dataloader()

    device = f"cuda:{gpu}" if torch.cuda.is_available() else "cpu"
    model = MTMModule.load_from_checkpoint(
        str(ckpt_path), model=config.get_model(), forward_fn=config.forward_fn,
        map_location=device).to(device)
    model.eval()
    preds, labels, prob_true = [], [], []
    with torch.no_grad():
        for batch in test_loader:
            x, x_mask, t, y, x_static, _ = batch
            x, x_mask, t = x.to(device), x_mask.to(device), t.to(device)
            x_static = x_static.to(device) if x_static is not None else None
            logits = model.model(x, x_mask, t, x_static)
            probs = torch.softmax(logits, dim=-1)
            preds.append(logits.argmax(-1).cpu().numpy())
            labels.append(y.numpy())
            prob_true.append(probs.gather(1, y.to(device).long().unsqueeze(1)).squeeze(1).cpu().numpy())
    return np.concatenate(preds), np.concatenate(labels), np.concatenate(prob_true)


def build_lmm_performance_df(datapath, ckpt_path, target, strategy=None, seed=None,
                             test_datapath=None, missrate_group=None, out_dir=None, gpu=0):
    """Window-level dataframe (correct 0/1, prob_true_class, age/sex/patient/missrate
    + block별 missrate_{block} covariates) for a GEE performance~demographics fit.
    Ported from lmm_effect_size.py's `build_df(mode="performance")` — the
    missingness-mode branch (Y=missrate itself, used by lmm_effect_size.py's
    `--mode missingness`) wasn't needed by lmm_partial_effect_patient.py so isn't
    ported here. missrate_{block} 컬럼명은 grouping.BLOCKS 키(H_hr_rr/H_temp/...)와
    post_attention_viz.generate_coformer_infer_for_lmm 쪽 컬럼명이 반드시 일치해야 함
    (두 conda env에서 따로 도는 코드라 런타임에 이름 불일치를 못 잡음).
    target: "phq9"|"gad7" — datapath/processed_data/1_{target}.npz를 읽는 데 필요.

    테스트셋 통일 (작업 0821 B — CoFormer 쪽 attention_viz.generate_coformer_infer_for_lmm과
    동일한 문제/근거, 그 함수 docstring 및 `_report_test_split_mismatch_mtm` 참고):
    strategy별 자기 own datapath(DATA_ROOT/mtm/{target}/datasets/{strategy})의 test split은
    strategy마다 population이 다르다(low_missing/high_missing은 window-count-matched
    부분집합, augmented_*는 low.test ∪ high.test). 그래서 실제 test 배열은 항상
    test_datapath(기본값: DATA_ROOT/mtm/{target}/datasets/baseline)에서 읽고, 모델
    구조/체크포인트만 datapath/ckpt_path에서 가져온다(_run_mtm_inference의
    test_datapath 인자로 전달).

    레거시 재현: 이 통일 전 결과(기존 partial_effect_patient/lmm_effect_size 그림·표)를
    그대로 다시 뽑아야 하면 test_datapath에 datapath(strategy 자기 own dataset)를 그대로
    넘기면 된다 — 그러면 이 fix 이전과 동일하게 그 데이터셋 own test split만 사용한다(신규
    컬럼 추가 외에는 수치가 동일). test_datapath를 생략(기본값=baseline)했을 때만 통일된
    평가가 적용된다 — _plot_partial_effect_patient_panel/run_lmm_effect_size는 지금 이
    인자를 안 넘기므로 기본값(baseline 통일)이 자동 적용됨에 유의.

    gpu: _run_mtm_inference로 그대로 전달되는 논리적 GPU 인덱스(map_location 강제용 —
    그 함수 docstring 참고). CUDA_VISIBLE_DEVICES로 GPU를 마스킹해 돌릴 때 반드시 맞는
    값을 넘길 것(기본값 0).

    strategy: 결과 CSV 파일명(mtm_infer_{strategy}.csv)과 strategy 컬럼에 씀. 생략하면
    Path(datapath).name을 씀(DATA_ROOT/mtm/{target}/datasets/{strategy} 관례와 일치할 때만
    유효 — 다른 경로 레이아웃이면 명시적으로 넘길 것).
    seed: 넘기면 seed 컬럼을 추가하고 파일명이 mtm_infer_{strategy}_seed{seed}.csv가 된다
    (안 넘기면 mtm_infer_{strategy}.csv — 여러 seed를 돌리면서 덮어쓰기 방지, ΔNLL을 같은
    seed끼리 짝짓기 위해 build_lmm_input.py가 이 컬럼을 읽음. 교수님 지시, 0821: pseudoreplication
    방지를 위해 3-seed로 학습했으니 ΔNLL도 seed 평균이 아니라 seed-matched로 계산할 것).
    missrate_group: {subject_id: "low"|"high"}. 생략하면 pre_missing_rate.subject_missrate_group()를
    이 target의 MTM baseline(기본적으로 test_datapath와 같은 경로)에 대해 돌려 계산한다 —
    grouping.split_low_high가 group_membership.json을 만든 것과 동일 데이터/계산이라
    diff=0(verify_missrate_group.py로 검증됨). CoFormer 쪽(attention_viz.
    generate_coformer_infer_for_lmm)도 기본값이 같은 MTM baseline 소스라 group가 모델 간
    자동으로 일치한다.

    출력에 신규 스키마 컬럼(subject_id/window_id/strategy/y_true/p_true_class/nll,
    nll = -log(clip(p_true_class, 1e-7, 1-1e-7)))도 추가하고 CSV로 저장한다
    (mtm_infer_{strategy}.csv — attention_viz.generate_coformer_infer_for_lmm의
    coformer_infer_{strategy}.csv와 같은 컬럼 스키마, post_build_lmm_input.py --model
    coformer|mtm이 둘 다 읽을 수 있게 맞춤). 기존 반환값(DataFrame, 구 컬럼들)은 그대로라
    _plot_partial_effect_patient_panel/run_lmm_effect_size/build_strategy_long_df 등
    기존 호출부는 변경 없이 계속 동작."""
    if target not in {"phq9", "gad7"}:
        raise ValueError(f"unsupported target: {target}")
    datapath = Path(datapath)
    strategy = strategy or datapath.name
    test_datapath = Path(test_datapath) if test_datapath else (
        paths.DATA_ROOT / "mtm" / target / "datasets" / "baseline")
    out_dir = Path(out_dir) if out_dir else paths.OUTPUTS_ROOT / "analysis" / "lmm_effect_size"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[*] strategy={strategy!r} target={target!r} — test windows sourced from single "
          f"canonical data_root (all strategies share this): {test_datapath}")
    if datapath != test_datapath:
        _report_test_split_mismatch_mtm(datapath, test_datapath)

    test_x, test_y, test_sids, test_smids, feats, unit_minutes = _load_test_arrays(test_datapath, target)
    M = compute_sample_missrate(np.isnan(test_x), feats, unit_minutes)
    win_missrate = M.mean(axis=1)

    df = pd.DataFrame({"subject": [str(s) for s in test_sids], "window_id": list(test_smids),
                       "label": test_y.astype(int), "missrate": win_missrate})
    M_df = pd.DataFrame(M, columns=feats)
    for bn, bfeats in BLOCKS.items():
        cols = [f for f in bfeats if f in feats]
        df[f"missrate_{bn}"] = M_df[cols].mean(axis=1).values
    preds, labels, prob_true = _run_mtm_inference(datapath, ckpt_path, target,
                                                  test_datapath=test_datapath, gpu=gpu)
    assert len(preds) == len(df), f"{len(preds)} vs {len(df)}"
    assert np.array_equal(labels, test_y[:len(labels)]), "order mismatch"
    df["correct"] = (preds == labels).astype(int)
    df["prob_true_class"] = prob_true

    if missrate_group is None:
        from .pre_missing_rate import subject_missrate_group
        group_source = paths.DATA_ROOT / "mtm" / target / "datasets" / "baseline"
        print(f"[*] computing subject missrate group from MTM baseline {group_source} "
              f"(pre_missing_rate.subject_missrate_group — must match grouping.split_low_high's "
              f"own group_membership.json exactly, diff=0 verified via pre_verify_missrate_group.py) ...")
        missrate_group = subject_missrate_group(group_source, target)["missrate_group"].to_dict()
    df["missrate_group"] = df["subject"].map(missrate_group)

    demo = build_demo_lookup()
    df = df.join(demo, on="subject").dropna(subset=["Sex", "AgeGroup"])
    df["age_ord"] = df["AgeGroup"].map({a: i for i, a in enumerate(AGE_LABELS)}).astype(float)
    df["sex_F"] = (df["Sex"] == "Female").astype(int)
    df["patient"] = df["label"]  # subject phq9 window label(0/1)
    df["missrate_z"] = (df["missrate"] - df["missrate"].mean()) / df["missrate"].std()

    # 신규 스키마 (작업 0821 A-2) — CoFormer 쪽과 동일 컬럼명
    df["subject_id"] = df["subject"]
    df["strategy"] = strategy
    df["y_true"] = df["label"]
    df["p_true_class"] = df["prob_true_class"]
    df["nll"] = -np.log(np.clip(df["prob_true_class"], 1e-7, 1 - 1e-7))
    if seed is not None:
        df["seed"] = seed  # ΔNLL을 같은 seed끼리 짝짓기 위함(교수님 지시, 0821) — build_lmm_input.py가 읽음

    out_path = out_dir / (f"mtm_infer_{strategy}_seed{seed}.csv" if seed is not None
                          else f"mtm_infer_{strategy}.csv")
    df.to_csv(out_path, index=False)
    print(f"[*] n_windows={len(df)} n_subjects={df['subject'].nunique()} "
          f"mean_nll={df['nll'].mean():.4f}")
    print(f"  saved: {out_path}")
    return df


_PATIENT_COLOR = {"Control": "#2980b9", "Patient": "#c0392b"}


def _plot_partial_effect_patient_panel(ax, datapath, ckpt_path, target, title):
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    df = build_lmm_performance_df(datapath, ckpt_path, target)
    gee = smf.gee("correct ~ age_ord + sex_F + patient + missrate", groups="subject", data=df,
                 family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
    df["patient_f"] = df["patient"].map({0: "Control", 1: "Patient"})

    binned = df.groupby(["age_ord", "patient_f"], as_index=False)["correct"].mean()
    for grp, color in _PATIENT_COLOR.items():
        sub = binned[binned.patient_f == grp]
        ax.scatter(sub["age_ord"], sub["correct"], s=90, color=color, label=grp,
                  edgecolors="white", linewidths=1, zorder=3)

    x_grid = np.linspace(0, 4, 50)
    sex_mean, mr_mean = df["sex_F"].mean(), df["missrate"].mean()
    for grp, patient_v in [("Control", 0), ("Patient", 1)]:
        logit = (gee.params["Intercept"] + gee.params["age_ord"] * x_grid
                + gee.params["sex_F"] * sex_mean + gee.params["patient"] * patient_v
                + gee.params["missrate"] * mr_mean)
        prob = 1 / (1 + np.exp(-logit))
        ax.plot(x_grid, prob, color=_PATIENT_COLOR[grp], lw=2.5)

    z = gee.tvalues["patient"]
    star = "***" if gee.pvalues["patient"] < .001 else "**" if gee.pvalues["patient"] < .01 else "*" if gee.pvalues["patient"] < .05 else "ns"
    ax.set_xticks(range(5)); ax.set_xticklabels(AGE_LABELS)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Age group"); ax.set_ylabel("P(correct)")
    ax.set_title(f"{title}\npatient coef z={z:+.2f} {star}", fontsize=11, weight="bold")
    ax.legend(title="", fontsize=9)
    ax.grid(alpha=0.25); ax.spines[["top", "right"]].set_visible(False)


def plot_partial_effect_patient(baseline_datapath, baseline_ckpt,
                                augmented_datapath, augmented_ckpt, target, out_dir=None):
    """The project's headline finding: "baseline model gets worse with more
    patient-group missingness, the augmented model flips to better" — shown as
    two side-by-side GEE-logistic partial-effect panels (age on x-axis,
    P(correct) on y-axis, colored by patient/control). No hardcoded paths —
    all four dataset/checkpoint locations are required arguments (the original
    `lmm_partial_effect_patient.py` hardcoded a specific baseline/augmented
    checkpoint pair under `/home/hail/robot_ai/MTM/logs/...`; callers must now
    pass their own checkpoint paths explicitly). target: "phq9"|"gad7", 두 체크포인트
    공통(같은 target으로 학습된 baseline/augmented 비교)."""
    out_dir = Path(out_dir) if out_dir else paths.OUTPUTS_ROOT / "analysis" / "lmm_effect_size"
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    print("[*] panel (a) baseline ...")
    _plot_partial_effect_patient_panel(axes[0], baseline_datapath, baseline_ckpt, target,
                                       "(a) baseline — patient WORSE")
    print("[*] panel (b) augmented_plus_high ...")
    _plot_partial_effect_patient_panel(axes[1], augmented_datapath, augmented_ckpt, target,
                                       "(b) augmented_plus_high — patient BETTER")
    fig.suptitle("Performance ~ Age, split by Patient/Control — baseline vs augmented\n"
                "dots=empirical rate per bin, line=GEE logistic fit", fontsize=13, weight="bold")
    plt.tight_layout()
    out = out_dir / "lmm_partial_effect_patient_baseline_vs_augmented.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"  saved: {out}")
    return out


# =====================================================================
# LMM effect-size — CoFormer cross-check
#   (MTM/analysis/lmm_effect_size_coformer.py, in full)
#
# Fits the same GEE logistic as run_lmm_effect_size(mode="performance") but on
# CoFormer's own predictions — reads the CSV that
# post_attention_viz.generate_coformer_infer_for_lmm() (coformer env) wrote, since
# CoFormer's model/dataloader can only be loaded in that env (dgl etc), while
# fitting GEE needs statsmodels (mtm env). MTM baseline had a negative patient
# coefficient (patients scored worse) that flipped positive under
# augmented_plus_high — this checks whether CoFormer reproduces the same flip.
# =====================================================================

def build_lmm_coformer_df(infer_csv_path):
    """Reads a coformer_infer_{tag}.csv (from
    post_attention_viz.generate_coformer_infer_for_lmm) and joins demographics —
    ported from lmm_effect_size_coformer.py's build_df()."""
    df = pd.read_csv(infer_csv_path, dtype={"subject": str})
    demo = build_demo_lookup()
    df = df.join(demo, on="subject").dropna(subset=["Sex", "AgeGroup"])
    df["age_ord"] = df["AgeGroup"].map({a: i for i, a in enumerate(AGE_LABELS)}).astype(float)
    df["sex_F"] = (df["Sex"] == "Female").astype(int)
    df["missrate_z"] = (df["missrate"] - df["missrate"].mean()) / df["missrate"].std()
    return df


def run_lmm_effect_size_coformer(tag, infer_csv_path=None, out_dir=None):
    """tag: "baseline" or "augmented" (matches attention_viz.
    generate_coformer_infer_for_lmm's --tag). infer_csv_path defaults to
    OUTPUTS_ROOT/analysis/lmm_effect_size/coformer_infer_{tag}.csv (where that
    function writes it)."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    out_dir = Path(out_dir) if out_dir else paths.OUTPUTS_ROOT / "analysis" / "lmm_effect_size"
    out_dir.mkdir(parents=True, exist_ok=True)
    infer_csv_path = Path(infer_csv_path) if infer_csv_path else out_dir / f"coformer_infer_{tag}.csv"

    print(f"[*] mode=performance model=coformer_{tag}  building analysis frame ...")
    df = build_lmm_coformer_df(infer_csv_path)
    print(f"  n_windows={len(df)}  n_subjects={df['subject'].nunique()}  "
          f"patient_windows={int(df.patient.sum())}")

    formula = "correct ~ C(AgeGroup) + sex_F + patient + missrate_z"
    print(f"[*] GEE logistic (cluster=subject): {formula}")
    gee = smf.gee(formula, groups="subject", data=df,
                  family=sm.families.Binomial(),
                  cov_struct=sm.cov_struct.Exchangeable()).fit()
    coef = pd.DataFrame({"estimate": gee.params, "SE": gee.bse,
                         "z": gee.tvalues, "p": gee.pvalues})
    coef["OR"] = np.exp(coef["estimate"])
    coef.index.name = "term"

    tag_suffix = f"_coformer_{tag}"
    coef.to_csv(out_dir / f"lmm_performance{tag_suffix}_coef.csv")
    print(f"  saved: {out_dir / f'lmm_performance{tag_suffix}_coef.csv'}")

    rank = coef[coef.index != "Intercept"].reindex(
        coef[coef.index != "Intercept"]["z"].abs().sort_values(ascending=False).index)
    print(f"\n[effect size 순위 — outcome=P(correct), model=coformer_{tag}, |z| 내림차순]")
    for term, r in rank.iterrows():
        star = "***" if r["p"] < .001 else "**" if r["p"] < .01 else "*" if r["p"] < .05 else "ns"
        lab = LMM_FACTOR_LABELS.get(term, term)
        print(f"  {lab:24s} estimate={r['estimate']:+.3f}, OR={r['OR']:.2f} "
              f"z={r['z']:+.2f} p={r['p']:.3g} {star}")

    lmm_forest_plot(coef, f"Effect sizes on P(correct)  (CoFormer, {tag})",
                    out_dir / f"lmm_performance{tag_suffix}_forest.png")
    print("\nDone.")
    return coef


# =====================================================================
# Strategy long-format LMM (작업 3) — strategy를 예측변수로 넣은 단일 모형.
# run_lmm_effect_size/run_lmm_effect_size_coformer(전략별 개별 fit, 계수를 눈으로
# 비교)는 부록용으로 그대로 남겨두고, 이게 주분석이 된다.
# =====================================================================

def build_strategy_long_df(runs, target, export_csv=None):
    """runs: [{"strategy":..., "datapath":..., "ckpt":...}, ...] (MTM) 또는
    [{"strategy":..., "infer_csv":...}, ...] (CoFormer, attention_viz.
    generate_coformer_infer_for_lmm의 출력) — 섞어서 줘도 됨(strategy별로 소스가
    다를 수 있음). 정확히 하나는 strategy="baseline"이어야 함(Δ 계산 기준).

    subject 집합은 전략 간 완전히 동일하길 기대하지만, split_low_high의
    window-count-matching 랜덤 서브샘플 때문에 test window가 1개뿐인 subject가
    특정 전략 데이터셋에서만 통째로 빠지는 경우가 정상적으로 생긴다(조사 결과
    특정 인구집단/missrate group에 쏠리지 않음 확인). 그래서 정확히 일치하지 않아도
    죽지 않고 교집합만 써서 진행하되, 무엇이 얼마나 빠졌는지 항상 stdout에 출력하고
    (논문 N 표기용) 손실률이 5%를 넘으면(=순수 표본 변동으로 설명 안 될 정도면) assert.

    window-level -> subject-level 집계(acc/p_true=mean, patient/Sex/AgeGroup=first,
    missrate류=mean) 후 strategy 컬럼을 붙여 세로로 합치고, baseline 대비
    degradation_p_true/degradation_acc = baseline − strategy를 계산한다(기존 R
    분석/미팅로그와 방향 통일 — 양수=baseline 대비 성능 저하, 음수=개선).
    baseline 행 자체는 Δ 계산 후 제거(factor 수준으로 안 넣음 — 독립성 가정 위반 방지).

    missrate_group: 새로 median을 계산하지 않고 grouping.py::split_low_high가 만든
    data/mtm/{target}/group_membership.json(빌드 시점 rank-based median split)을
    그대로 재사용한다. 다만 이 함수의 test-subject 모집단으로 같은 방법(rank-based
    median)을 재계산해 membership 파일과 어긋나지 않는지 assert로 검증한다
    (전체 population median과 test-subject subset median이 다른 모집단이면 안 됨).

    z-score 표준화는 concat 후 한 번만(전략별로 따로 하면 스케일이 섞이는 버그).
    export_csv: 지정하면 long-format을 CSV로 저장(R lme4에서 바로 읽을 수 있게)."""
    if target not in {"phq9", "gad7"}:
        raise ValueError(f"unsupported target: {target}")
    strategies = [r["strategy"] for r in runs]
    if len(strategies) != len(set(strategies)):
        raise ValueError(f"strategy 중복: {strategies}")
    if "baseline" not in strategies:
        raise ValueError("runs에 strategy='baseline' 행이 반드시 있어야 함 (Δ 계산 기준)")

    block_cols = [f"missrate_{bn}" for bn in BLOCKS]
    agg = {"acc": ("correct", "mean"), "p_true": ("prob_true_class", "mean")}
    agg.update({c: (c, "first") for c in ["patient", "Sex", "AgeGroup"]})
    agg.update({c: (c, "mean") for c in ["missrate"] + block_cols})

    subj_dfs = {}
    for run in runs:
        strategy = run["strategy"]
        if "ckpt" in run:
            win_df = build_lmm_performance_df(run["datapath"], run["ckpt"], target, strategy=strategy)
        elif "infer_csv" in run:
            win_df = build_lmm_coformer_df(run["infer_csv"])
        else:
            raise ValueError(f"run에 ckpt 또는 infer_csv가 필요: {run}")
        missing_cols = [c for c in ["correct", "prob_true_class", "patient", "Sex",
                                    "AgeGroup", "missrate"] + block_cols if c not in win_df]
        if missing_cols:
            raise ValueError(f"strategy={strategy!r}: window df에 컬럼 없음 {missing_cols} "
                             f"— post_attention_viz.generate_coformer_infer_for_lmm / "
                             f"build_lmm_performance_df가 최신 스키마로 만들었는지 확인")
        subj_dfs[strategy] = win_df.groupby("subject").agg(**agg)

    # subject 집합 동일성 검증 — 완전 일치는 요구하지 않되(각 strategy 데이터셋이
    # split_low_high의 window-count-matching 랜덤 서브샘플을 거치면서, window 수가
    # 적은(주로 1개) subject가 통째로 빠지는 게 정상적으로 발생함 — 조사 결과 특정
    # 인구집단/missrate group에 쏠리지 않은 순수 표본 변동으로 확인됨), 교집합만
    # 쓰고 무엇이 얼마나 빠졌는지 항상 stdout에 보고한다(논문에 정확한 N을 적어야 함).
    subject_sets = {s: set(df.index) for s, df in subj_dfs.items()}
    union = set().union(*subject_sets.values())
    ref = set.intersection(*subject_sets.values())
    n_dropped_total = len(union) - len(ref)
    drop_rate = n_dropped_total / len(union) if union else 0.0
    print(f"[*] subject 집합 교집합: {len(ref)}/{len(union)} "
          f"(전략 합집합 대비 {n_dropped_total}명 제외, {drop_rate:.2%})")
    for s, subs in subject_sets.items():
        dropped = sorted(subs - ref)
        if dropped:
            print(f"  strategy={s!r}: {len(subs)}명 중 교집합에서 제외된 subject "
                 f"{len(dropped)}명 -> {dropped}")
    assert drop_rate <= 0.05, (
        f"교집합 손실률이 {drop_rate:.2%}로 너무 큼(5% 초과) — split_low_high 서브샘플로"
        f"설명되는 정상 범위(보통 <1%)를 넘어섬. 전처리/체크포인트 mismatch 의심, "
        f"union={len(union)} vs 교집합={len(ref)}.")
    ref_sorted = sorted(ref)
    base = subj_dfs["baseline"].loc[ref_sorted]

    # missrate_group: group_membership.json 재사용 + "같은 모집단(=baseline 전체
    # train+val+test, split_low_high가 median을 계산했던 바로 그 집합)"에서 같은
    # rank-based median split을 재계산해 일치하는지 assert. test-subject subset만으로
    # 재계산하면 모집단이 달라 median 자체가 어긋나므로(처음엔 이렇게 했다가 무의미한
    # 11% 불일치로 assert가 걸려 발견/수정함) 반드시 baseline 전체를 다시 로드한다.
    membership_path = paths.DATA_ROOT / "mtm" / target / "group_membership.json"
    membership = json.loads(membership_path.read_text())
    low_set, high_set = set(membership["low_subjects"]), set(membership["high_subjects"])
    not_covered = ref - (low_set | high_set)
    if not_covered:
        raise ValueError(f"{membership_path}에 없는 subject {len(not_covered)}명 존재 "
                         f"(예: {sorted(not_covered)[:5]}) — split_low_high 재실행 필요할 수 있음")
    membership_group = {s: ("low" if s in low_set else "high") for s in ref}

    baseline_run = next(r for r in runs if r["strategy"] == "baseline")
    if "datapath" in baseline_run:
        bp = Path(baseline_run["datapath"])
        d_full = np.load(bp / "processed_data" / f"1_{target}.npz", allow_pickle=True)
        full_sids = np.array(json.load(open(bp / "subject_ids.json")))
        full_feats = json.load(open(bp / "feature_columns.json"))
        full_unit_min = json.loads((bp / "meta.json").read_text())["unit_minutes"]
        X_full = np.concatenate([d_full["train_x"], d_full["val_x"], d_full["test_x"]], axis=0)
        M_full = compute_sample_missrate(np.isnan(X_full), full_feats, full_unit_min)
        full_df = pd.DataFrame({"subject_id": full_sids, "score": M_full.mean(axis=1)})
        full_subj = full_df.groupby("subject_id")["score"].mean().sort_values(kind="stable")
        half = len(full_subj) // 2
        recomputed_low = set(full_subj.iloc[:half].index)
        n_mismatch = sum(1 for s in ref if (s in recomputed_low) != (membership_group[s] == "low"))
        mismatch_rate = n_mismatch / len(ref)
        assert mismatch_rate <= 0.02, (
            f"missrate_group 재계산(baseline 전체 population, split_low_high와 동일 방법)이 "
            f"group_membership.json과 {n_mismatch}/{len(ref)}명({mismatch_rate:.1%}) 불일치 — "
            f"group_membership.json의 source={membership['source']!r}와 baseline_run['datapath']="
            f"{bp!s}가 같은 baseline 데이터인지 확인할 것(다른 빌드/버전이면 재실행 필요).")
        print(f"[*] missrate_group: baseline 전체 population({len(full_subj)}명) 재계산이 "
              f"group_membership.json과 {len(ref) - n_mismatch}/{len(ref)}명 일치 "
              f"({mismatch_rate:.1%} 불일치, threshold=2%)")
    else:
        print("[!] missrate_group: baseline run에 datapath가 없어(CoFormer infer_csv만 줌) "
              "재계산 검증 생략 — group_membership.json을 그대로 신뢰함")

    long_rows = []
    for strategy, subj in subj_dfs.items():
        if strategy == "baseline":
            continue
        d = subj.loc[ref_sorted].copy()
        # degradation = baseline - strategy (양수=성능 저하, 음수=baseline 대비 개선)
        d["degradation_p_true"] = base["p_true"].to_numpy() - d["p_true"].to_numpy()
        d["degradation_acc"] = base["acc"].to_numpy() - d["acc"].to_numpy()
        d["strategy"] = strategy
        d["missrate_group"] = [membership_group[s] for s in d.index]
        d["subject"] = d.index
        long_rows.append(d.reset_index(drop=True))
    long_df = pd.concat(long_rows, ignore_index=True)

    # z-score는 concat 후 한 번만
    long_df["missrate_z"] = (long_df["missrate"] - long_df["missrate"].mean()) / long_df["missrate"].std()
    for c in block_cols:
        long_df[f"{c}_z"] = (long_df[c] - long_df[c].mean()) / long_df[c].std()
    long_df["age_ord"] = long_df["AgeGroup"].map({a: i for i, a in enumerate(AGE_LABELS)}).astype(float)
    long_df["sex_F"] = (long_df["Sex"] == "Female").astype(int)

    print(f"[*] long_df: n_rows={len(long_df)} (strategies={sorted(set(long_df.strategy))} "
          f"x n_subjects={len(ref)}), missrate_group=[{(long_df.missrate_group=='low').sum()} low / "
          f"{(long_df.missrate_group=='high').sum()} high] (전략 수만큼 중복 카운트)")

    if export_csv:
        export_csv = Path(export_csv)
        export_csv.parent.mkdir(parents=True, exist_ok=True)
        long_df.to_csv(export_csv, index=False)
        print(f"  long-format CSV(R lme4용) 저장 -> {export_csv}")
    return long_df


def run_strategy_lmm(long_df, sig_blocks, y="degradation_p_true", out_dir=None, tag=""):
    """strategy를 예측변수로 넣은 단일 MixedLM(주모형). build_strategy_long_df()의
    출력을 그대로 받는다.

    sig_blocks: Section 4 결측 분석에서 유의했던 블록 이름 리스트(예: ["H_bp_glucose"],
    BLOCKS 키 중에서 고름) — 그 missrate_{block}_z만 covariate로 추가한다. 전부
    넣으면 다중공선성 위험이 크므로 일부러 필수 인자로 뒀다: 이 함수 안에서
    "무엇이 유의한 블록인지" 추측하지 않음 — Section 4 결과를 보고 호출자가 정할 것.
    빈 리스트([])를 넘기면 블록 covariate 없이 적합.

    y: "degradation_p_true"(주분석, softmax 확률 기반) 또는 "degradation_acc"
    (민감도 분석, 0/1 정확도). 둘 다 baseline − strategy 방향(양수=성능 저하,
    음수=baseline 대비 개선 — 기존 R 분석/미팅로그와 방향 통일).

    회귀식: y ~ C(strategy) * missrate_group + C(AgeGroup) + sex_F + (block covariates)
    + (1|subject). 적합 후 _lmm_check_vif로 공선성을 확인해 참고용으로 출력한다."""
    import statsmodels.api as sm
    import statsmodels.formula.api as smf

    if y not in ("degradation_p_true", "degradation_acc"):
        raise ValueError(f"y는 'degradation_p_true' 또는 'degradation_acc'만 지원: {y!r}")
    unknown = [b for b in sig_blocks if b not in BLOCKS]
    if unknown:
        raise ValueError(f"BLOCKS에 없는 블록: {unknown} (가능한 값: {list(BLOCKS)})")

    out_dir = Path(out_dir) if out_dir else paths.OUTPUTS_ROOT / "analysis" / "lmm_effect_size"
    out_dir.mkdir(parents=True, exist_ok=True)

    block_terms = " + ".join(f"missrate_{bn}_z" for bn in sig_blocks)
    formula = f"{y} ~ C(strategy) * missrate_group + C(AgeGroup) + sex_F"
    if block_terms:
        formula += f" + {block_terms}"
    print(f"[*] MixedLM (random intercept=subject): {formula}")
    md = smf.mixedlm(formula, long_df, groups=long_df["subject"]).fit()
    print(md.summary())

    fe_names = list(md.fe_params.index)
    coef = pd.DataFrame({"estimate": md.fe_params, "SE": md.bse_fe,
                         "z": md.tvalues[fe_names], "p": md.pvalues[fe_names]})
    coef.index.name = "term"
    out_csv = out_dir / f"strategy_lmm_{y}{tag}_coef.csv"
    coef.to_csv(out_csv)
    print(f"  saved: {out_csv}")

    if sig_blocks:
        vif_cols = ["missrate_group_bin"] + [f"missrate_{bn}_z" for bn in sig_blocks]
        vif_df = long_df.assign(missrate_group_bin=(long_df["missrate_group"] == "high").astype(int))
        vif = _lmm_check_vif(vif_df, cols=vif_cols)
        print(f"[*] VIF (block covariates 공선성 확인용):\n{vif}")

    lmm_forest_plot(coef, f"Strategy effect on {y}", out_dir / f"strategy_lmm_{y}{tag}_forest.png")
    return md, coef


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=["lmm_effect_size", "partial_effect_patient", "lmm_effect_size_coformer"],
                    default="lmm_effect_size")
    ap.add_argument("--out_dir", type=str, default=None)
    ap.add_argument("--baseline_datapath", type=str, default=None)
    ap.add_argument("--baseline_ckpt", type=str, default=None)
    ap.add_argument("--augmented_datapath", type=str, default=None)
    ap.add_argument("--augmented_ckpt", type=str, default=None)
    ap.add_argument("--datapath", type=str, default=None, help="--mode lmm_effect_size")
    ap.add_argument("--ckpt", type=str, default=None, help="--mode lmm_effect_size")
    ap.add_argument("--tag", type=str, default="",
                    help="--mode lmm_effect_size output filename suffix; --mode lmm_effect_size_coformer 'baseline'/'augmented'")
    ap.add_argument("--glmm", action="store_true", help="--mode lmm_effect_size: also fit BinomialBayesMixedGLM")
    ap.add_argument("--interaction", action="store_true", help="--mode lmm_effect_size: add patient:missrate_z")
    ap.add_argument("--target", choices=["phq9", "gad7"], default=None)
    args = ap.parse_args()

    if args.mode == "partial_effect_patient":
        for req in ("baseline_datapath", "baseline_ckpt", "augmented_datapath", "augmented_ckpt", "target"):
            if getattr(args, req) is None:
                raise SystemExit(f"--{req} is required for --mode partial_effect_patient")
        plot_partial_effect_patient(args.baseline_datapath, args.baseline_ckpt,
                                    args.augmented_datapath, args.augmented_ckpt, args.target, args.out_dir)
    elif args.mode == "lmm_effect_size":
        if args.datapath is None or args.target is None or args.ckpt is None:
            raise SystemExit("--datapath, --target, --ckpt 가 필요함 (--mode lmm_effect_size, performance)")
        run_lmm_effect_size("performance", args.datapath, args.target, args.ckpt, tag=args.tag,
                            glmm=args.glmm, interaction=args.interaction, out_dir=args.out_dir)
    elif args.mode == "lmm_effect_size_coformer":
        if not args.tag:
            raise SystemExit("--tag ('baseline' or 'augmented') is required for --mode lmm_effect_size_coformer")
        run_lmm_effect_size_coformer(args.tag, out_dir=args.out_dir)
