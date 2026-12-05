"""
post_missrate_group_performance.py
====================
공용 시험지(baseline test, 모든 strategy가 공유하는 단일 캐노니컬 pool) 기준으로
조건(strategy) x 결측률 그룹(low/high) x 지표(Accuracy/F1/AUROC/AUPRC) 표를 만든다.

이미 있는 것 (재사용, 새로 안 만듦):
  - post_lmm_performance.build_lmm_performance_df()      MTM 체크포인트를 baseline test에
    돌려 window-level df(subject_id/y_true/correct/p_true_class/missrate_group 포함) 저장.
  - post_attention_viz.generate_coformer_infer_for_lmm() CoFormer 쪽 동일 역할.
  두 함수 다 test_datapath/test_data_root 기본값이 이미 DATA_ROOT/{mtm,coformer}/
  {target}/datasets/baseline로 고정되어 있어(0821 B 작업), 여기서 새로 그 로직을
  건드릴 필요가 없다 — ckpt_path만 넘기면 항상 baseline test로 평가된다.

여기서 새로 만드는 것 (없던 것):
  - score_by_missrate_group()   위 두 함수의 출력 df -> strategy x group x metric 표.
    torch/coformer/mtm 어느 것도 import하지 않는 순수 pandas/sklearn 함수라 어떤
    conda env에서도(또는 --merge 모드로 env 없이도) 실행 가능.
  - run_missrate_group_performance()     전 조건 x seed에 대해 체크포인트를 찾아 추론+집계를
    일괄 실행하는 드라이버. --model {mtm,coformer} 중 하나만 처리한다 — MTM/CoFormer가
    서로 다른 conda env(각자 pristine 서브모듈 의존성)라 한 프로세스에서 둘 다 못 돌리기
    때문(subgroup_cm.py의 --mode {mtm,coformer} 관례와 동일 이유).

지표 계산 시 주의 (둘 다 이진 분류 전제):
  - 예측 라벨:      pred     = y_true if correct==1 else 1-y_true
  - 양성 클래스 확률: prob_pos = p_true_class if y_true==1 else 1-p_true_class
    (prob_true_class는 "정답 클래스"의 확률이지 "양성 클래스" 확률이 아니므로,
    y_true==0인 행은 그대로 AUROC/AUPRC에 넣으면 안 되고 뒤집어야 한다.)

사용법 (체크포인트 준비된 뒤, 모델별로 각자의 conda env에서 따로 실행):
  conda activate mtm
  python -m src.analysis.post_missrate_group_performance --model mtm
  conda activate coformer
  python -m src.analysis.post_missrate_group_performance --model coformer
  # 둘 다 끝난 뒤, 아무 env에서나(torch 불필요):
  python -m src.analysis.post_missrate_group_performance --merge
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score

from .. import paths

# 채점 대상 조건.
#   baseline + augmented 5종: src/augment/build.py::ABLATIONS 키와 폴더명 일치.
#   low_missing / high_missing: 학습은 각자 low/high 그룹만으로 됐지만, 여기서는 다른
#     조건과 똑같이 canonical baseline test에 돌려서 창 단위 nll을 뽑는다 — ΔNLL
#     (전략 - 기준)의 빼기 기준 모델로 쓰기 위함. 재학습 없이 기존 체크포인트를 그대로
#     재사용한다. 주의: 이 두 모델은 자기 학습 모집단 밖(low 모델이 high group subject를,
#     또는 그 반대)까지 평가받게 되므로, 여기 나오는 수치는 학습 스크립트가 남긴
#     "자기 own test split" 성적과는 다른 것이다(비교 대상이 아님).
#   augmented_{sex,patient,age_patient,sex_patient}: 2026-09-10 추가된 off-ladder arm 4개
#     (build.py ABLATIONS). age/sex/patient 3축 2^3 큐브를 채우는 나머지 칸이다.
CONDITIONS = ["baseline", "low_missing", "high_missing", "augmented_uniform",
              "augmented_age", "augmented_sex", "augmented_patient",
              "augmented_age_sex", "augmented_age_patient", "augmented_sex_patient",
              "augmented_full", "augmented_rate_only"]
SEEDS = [2024, 2025, 2026]
TARGETS = ["phq9", "gad7"]
METRICS = ["accuracy", "f1", "auroc", "auprc"]
# group를 나누지 않은 전체 행의 라벨 (score_by_missrate_group(include_pooled=True))
POOLED_LABEL = "all"

# canonical test pool의 period-fill 여부 (--canonical_fill).
#   x   : 모든 조건을 datasets/baseline 에서 평가. (0904 이후 MTM baseline 은 fill 본이라 mtm 은 모드와 무관하게 O)
#   o   : 모든 조건을 grouping.apply_period_fill을 적용한 사본에서 평가.
#   own : 각 조건을 "그 모델이 학습한 전처리"와 같은 pool에서 평가(기본값).
#         baseline은 fill-X로 학습됐고(step3 출력 직접 사용), low/high/augmented_*는 전부
#         fill-O로 학습됐으므로(grouping.py:185 split_low_high가 저장 전에 fill),
#         baseline -> x, 나머지 -> o.
#   창 집합(window_id)은 세 모드 모두 동일하므로 창 단위 ΔNLL 짝짓기는 그대로 성립한다.
#
# 왜 own이 기본값인가 (실측, mtm/phq9/seed2024, fill_check/fill_check_2x2.csv):
#   MTM canonical test pool은 apply_period_fill로 전체 셀의 24.3%, 창의 99.4%가 바뀐다
#   (step3_mtm.py는 step2_arrays.py와 달리 구축 시점 daily/EMA fill이 없음). 그리고
#   external/mtm raindrop.py:37,53,67에서 x_mask = isnan(x)라 fill은 값뿐 아니라 모델이
#   보는 관측 마스크(=결측률) 자체를 바꾼다. 학습 전처리와 다른 pool에 넣으면:
#     high_missing(fill-O 학습): pool O AUROC 0.640 -> pool X 0.595 (-0.045), F1 -0.041
#     baseline    (fill-X 학습): pool X AUROC 0.691 -> pool O 0.671 (-0.020), nll +0.059
#   같은 창의 |Δnll|>0.1 이 52~65%. 즉 X 통일(0821 기본값)로 가면 8개 조건 중 7개가
#   분포 밖에서 평가돼 baseline-high AUROC 격차가 0.051 -> 0.096로 두 배 부풀려진다.
# CoFormer는 step2 출력이 daily 피처를 이미 채워 두어 fill 영향이 전체 셀 1.2%(EMA 4개만)
#   라 항상 x를 쓴다(own == x). o는 packed 포맷 사본이 없어 미구현.
CANONICAL_FILL_MODES = ("own", "x", "o")


# =====================================================================
# 1) strategy x group x metric 집계 (순수 pandas/sklearn, torch 불필요)
# =====================================================================

def score_by_missrate_group(df, group_cols=("strategy",), group_col="missrate_group",
                            label_col="y_true", correct_col="correct",
                            prob_col="p_true_class", subject_col="subject_id",
                            include_pooled=True):
    """build_lmm_performance_df / generate_coformer_infer_for_lmm 출력 df ->
    group_cols x group_col 별 Accuracy/F1/AUROC/AUPRC + n_windows/n_subjects 표.

    group_col이 NaN인 행(test pool 인구 밖 subject)은 제외한다 — 두 소스 함수 모두
    이런 행이 생기면 그렇게 남겨두고 경고만 찍는다고 문서화되어 있음(0821 C).

    include_pooled=True면 group를 나누지 않은 전체 행(group=POOLED_LABEL="all")도 같이
    낸다. 이유: 같은 값("이 체크포인트가 baseline test에서 낸 전체 성적")이 학습
    스크립트의 outputs/{model}/{target}/{condition}/seed_*/checkpoints/
    metrics_summary_*.csv에도 있지만, 그쪽은 trainer.test()가 학습 때 쓰던 저정밀
    (MTM=16-mixed, CoFormer=bf16-mixed)로 계산한 값이라 이 파일의 fp32 추론과 숫자가
    다르다(실측: mtm/phq9/baseline/seed2024에서 AUROC/AUPRC/F1은 0.002 이내로 일치하나
    accuracy는 0.6327 vs 0.6531로 2%p 차이 — 이 모델은 예측의 20.4%가 결정경계
    0.45~0.55에 몰려 있어 저정밀에서 경계 근처 예측이 쉽게 뒤집힌다). 두 트리의 숫자를
    한 표에 섞지 말고, 보고용 수치는 전부 이 파일(fp32, 전 조건 동일 경로)로 통일할 것.
    """
    missing = [c for c in (label_col, correct_col, prob_col, group_col, subject_col) if c not in df.columns]
    if missing:
        raise KeyError(f"score_by_missrate_group: 입력 df에 없는 컬럼: {missing}")

    work = df.dropna(subset=[group_col]).copy()
    y_true = work[label_col].astype(int).values
    correct = work[correct_col].astype(int).values
    prob_true_class = work[prob_col].astype(float).values

    # pred: 이진 분류라 correct/y_true만으로 복원 가능(맞았으면 pred==y_true, 틀렸으면 반대).
    work["_pred"] = np.where(correct == 1, y_true, 1 - y_true)
    # prob_pos: prob_true_class는 "정답 클래스" 확률이라 y_true==0인 행은 뒤집어야
    # "양성(1) 클래스일 확률"이 된다. correct로 뒤집으면 안 됨(정답 여부는 임계값
    # 0.5 기준 판정 결과일 뿐 확률값 자체의 근거가 아니다).
    work["_prob_pos"] = np.where(y_true == 1, prob_true_class, 1.0 - prob_true_class)

    def _metrics(g):
        y = g[label_col].astype(int).values
        pred = g["_pred"].values
        prob = g["_prob_pos"].values
        row = {
            "n_windows": int(len(g)),
            "n_subjects": int(g[subject_col].nunique()),
            "accuracy": accuracy_score(y, pred),
            "f1": f1_score(y, pred, zero_division=0),
        }
        if len(np.unique(y)) < 2:
            # 한 클래스만 있으면 AUROC/AUPRC는 정의 불가.
            row["auroc"] = np.nan
            row["auprc"] = np.nan
        else:
            row["auroc"] = roc_auc_score(y, prob)
            row["auprc"] = average_precision_score(y, prob)
        return row

    group_keys = list(group_cols) + [group_col]
    rows = []
    for keys, g in work.groupby(group_keys, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        rows.append({**dict(zip(group_keys, keys)), **_metrics(g)})

    if include_pooled:
        for keys, g in work.groupby(list(group_cols), dropna=False):
            if not isinstance(keys, tuple):
                keys = (keys,)
            row = dict(zip(list(group_cols), keys))
            row[group_col] = POOLED_LABEL
            rows.append({**row, **_metrics(g)})

    return pd.DataFrame(rows).sort_values(group_keys).reset_index(drop=True)


def summarize_across_seeds(seed_level_df, group_cols=("model", "target", "strategy", "missrate_group")):
    """seed별 score_by_missrate_group 결과를 이어붙인 df -> 조건별 mean±std 표.

    n_windows/n_subjects는 seed(=체크포인트)와 무관하게 항상 같은 baseline test
    pool/group 정의라 seed마다 동일해야 정상 — first()로 대표값만 남기고, 혹시
    seed마다 다르면(버그 신호) n_windows_seed_nunique로 바로 드러나게 한다.
    """
    agg_kwargs = {}
    for m in METRICS:
        agg_kwargs[f"{m}_mean"] = (m, "mean")
        agg_kwargs[f"{m}_std"] = (m, "std")
    agg_kwargs["n_windows"] = ("n_windows", "first")
    agg_kwargs["n_windows_seed_nunique"] = ("n_windows", "nunique")
    agg_kwargs["n_subjects"] = ("n_subjects", "first")
    agg_kwargs["n_seeds"] = ("seed", "nunique")
    if "canonical_pool" in seed_level_df.columns:
        # (model, condition) 안에서 상수 — 어느 pool로 평가했는지 요약표에도 남긴다
        agg_kwargs["canonical_pool"] = ("canonical_pool", "first")

    out = seed_level_df.groupby(list(group_cols)).agg(**agg_kwargs).reset_index()
    bad = out[out["n_windows_seed_nunique"] > 1]
    if len(bad):
        print(f"[!] 경고: n_windows가 seed마다 다른 (target,strategy,group) {len(bad)}개 발견 — "
              f"group/pool이 seed 사이에 안 일치할 수 있음:\n{bad}")
    return out.drop(columns=["n_windows_seed_nunique"])


# =====================================================================
# 2) 체크포인트 탐색 (기존 학습 run이 이미 골라둔 best-val-AUROC 체크포인트 재사용)
# =====================================================================

def find_best_val_auroc_checkpoint(model, target, condition, seed):
    """outputs/{model}/{target}/{condition}/seed_{seed}/checkpoints/
    metrics_summary_{target}_{condition}.csv 의 test-split 행에 기록된 checkpoint를
    그대로 읽는다 — 그 값 자체가 train_{coformer,mtm}.py가 trainer.test()에 실제로
    넘긴 ckpt_callback.best_model_path(monitor=val_auroc, mode=max)라서, 여기서
    "최고 성능"을 다시 판정할 필요가 없다(재판정하면 기존 학습 run의 선택과 어긋날
    위험만 생김)."""
    csv_path = (paths.OUTPUTS_ROOT / model / target / condition / f"seed_{seed}" /
                "checkpoints" / f"metrics_summary_{target}_{condition}.csv")
    if not csv_path.exists():
        return None, csv_path, "no_metrics_summary"
    m = pd.read_csv(csv_path)
    test_rows = m[m["split"] == "test"]
    if test_rows.empty:
        return None, csv_path, "no_test_rows"
    ckpts = test_rows["checkpoint"].dropna().unique().tolist()
    if len(ckpts) != 1:
        return None, csv_path, f"ambiguous_checkpoint:{ckpts}"
    ckpt_path = Path(ckpts[0])
    if not ckpt_path.exists():
        return None, csv_path, f"checkpoint_file_missing:{ckpt_path}"
    return ckpt_path, csv_path, "ok"


# =====================================================================
# 2b) canonical pool 결정 (--canonical_fill) + MTM fill-O 사본 보장
# =====================================================================

def _mtm_baseline_is_period_filled(target):
    """datasets/baseline/meta.json 의 period_filled 플래그 (0904 fill 통일 이후 true)."""
    meta_path = paths.DATA_ROOT / "mtm" / target / "datasets" / "baseline" / "meta.json"
    try:
        return bool(json.loads(meta_path.read_text()).get("period_filled", False))
    except FileNotFoundError:
        return False


def ensure_mtm_periodfilled_baseline(target):
    """DATA_ROOT/mtm/{target}/datasets/baseline_periodfilled 를 없으면 만든다(멱등).
    baseline 자체가 이미 fill 본이면(meta.period_filled) 그 경로를 그대로 돌려준다.
    grouping.split_low_high가 학습 데이터에 한 것과 동일하게 train/val/test를 concat한
    전체 배열에 apply_period_fill을 한 번 적용한다(정규화 통계까지 fill-O 세계와 맞추기
    위해 test만 채우지 않는다). 나머지 메타 파일은 baseline에서 복사."""
    import shutil
    from ..augment.grouping import apply_period_fill

    base = paths.DATA_ROOT / "mtm" / target / "datasets" / "baseline"
    if _mtm_baseline_is_period_filled(target):
        return base
    filled = paths.DATA_ROOT / "mtm" / target / "datasets" / "baseline_periodfilled"
    npz = filled / "processed_data" / f"1_{target}.npz"
    if npz.exists():
        return filled
    print(f"[*] building fill-O canonical pool copy: {filled}")
    (filled / "processed_data").mkdir(parents=True, exist_ok=True)
    d = np.load(base / "processed_data" / f"1_{target}.npz", allow_pickle=True)
    feats = json.load(open(base / "feature_columns.json"))
    unit = json.load(open(base / "meta.json"))["unit_minutes"]
    n_tr, n_va = len(d["train_x"]), len(d["val_x"])
    X = np.concatenate([d["train_x"], d["val_x"], d["test_x"]], axis=0)
    Xf = apply_period_fill(X, feats, unit)
    save = {k: d[k] for k in d.files if not k.endswith("_x")}
    save.update(train_x=Xf[:n_tr], val_x=Xf[n_tr:n_tr + n_va], test_x=Xf[n_tr + n_va:])
    np.savez(npz, **save)
    for f in ("feature_columns.json", "subject_ids.json", "sample_ids.json", "meta.json"):
        shutil.copy(base / f, filled / f)
    meta = json.loads((filled / "meta.json").read_text())
    meta["_note"] = ("baseline + grouping.apply_period_fill(train/val/test 전체) — "
                     "missrate_group_performance --canonical_fill o/own 용 fill-O canonical pool")
    (filled / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    return filled


def resolve_canonical_pool(model, target, condition, canonical_fill="own"):
    """(model, condition, canonical_fill) -> (pool_dir, pool_label 'X'|'O')."""
    if canonical_fill not in CANONICAL_FILL_MODES:
        raise ValueError(f"canonical_fill must be one of {CANONICAL_FILL_MODES}, got {canonical_fill!r}")
    base = paths.DATA_ROOT / model / target / "datasets" / "baseline"
    if model == "coformer":
        if canonical_fill == "o":
            raise NotImplementedError(
                "coformer는 fill-O canonical pool(packed 사본)이 없습니다. 실측상 fill 영향이 "
                "전체 셀 1.2%(EMA 4개만)라 x를 씁니다 — own/x 를 사용하세요.")
        return base, "X"
    # mtm — 0904 이후: datasets/baseline 자체가 period-fill 본(구본은 baseline_nofill).
    # meta.period_filled 가 true 면 모든 조건이 같은 fill 상태이므로 모드와 무관하게 baseline 하나를 'O' 로 쓴다.
    if _mtm_baseline_is_period_filled(target):
        return base, "O"
    # (레거시: baseline 팩이 fill 안 된 상태일 때만 아래 분기)
    if canonical_fill == "x":
        return base, "X"
    if canonical_fill == "o":
        return ensure_mtm_periodfilled_baseline(target), "O"
    # own: baseline만 fill-X로 학습됨, 나머지는 fill-O로 학습됨
    if condition == "baseline":
        return base, "X"
    return ensure_mtm_periodfilled_baseline(target), "O"


# =====================================================================
# 3) 드라이버 — 전 조건 x seed 일괄 추론 + 집계
# =====================================================================

def infer_csv_path(model, target, condition, seed, infer_out_dir):
    """창 단위 추론 CSV 경로: infer_out_dir/{target}/{model}_infer_{condition}_seed{seed}.csv

    build_lmm_performance_df / generate_coformer_infer_for_lmm 의 파일명 규칙
    ({model}_infer_{strategy}_seed{seed}.csv)에는 target 이 없어서, 두 target 을 같은 폴더에
    돌리면 gad7 pass 가 phq9 파일을 "이미 있음"으로 재사용/덮어쓰는 버그가 있었다
    (0903 실측: phq9/gad7 ΔNLL 이 4자리까지 동일). 함수의 파일명/strategy 라벨은 건드리지
    않고 target 별 하위 폴더로 격리한다."""
    return Path(infer_out_dir) / target / f"{model}_infer_{condition}_seed{seed}.csv"


def _infer_one(model, target, condition, seed, ckpt_path, missrate_group, gpu, infer_out_dir,
               pool_path, pool_label, skip_existing=True):
    """모델별 무거운 추론 함수를 함수 내부에서 지연 import — 이 파일 자체는
    torch/coformer/mtm 없이도 import 가능해야 함(--merge 모드용).

    pool_path/pool_label: 실제 test 창을 읽어올 canonical pool(resolve_canonical_pool 결과)과
    그 라벨('X'|'O'). 모델 구조/config는 여전히 조건 자기 datapath에서 읽는다.
    skip_existing: 같은 (model,condition,seed)의 창 단위 CSV가 이미 있고 그 안의
    canonical_pool 라벨이 지금 요청과 같으면 재추론하지 않고 그 CSV를 읽어 돌려준다
    (rate_only 합류 시 12개만 추가 추론, 중단된 sweep 이어가기). 라벨이 없거나 다르면
    (다른 --canonical_fill 로 만든 파일) 재추론해서 덮어쓴다."""
    csv_path = infer_csv_path(model, target, condition, seed, infer_out_dir)
    infer_out_dir = csv_path.parent            # target 별 하위 폴더 — 아래 두 함수가 여기에 쓴다
    infer_out_dir.mkdir(parents=True, exist_ok=True)
    if skip_existing and csv_path.exists():
        try:
            prev = pd.read_csv(csv_path)
        except Exception as e:                                   # 깨진/잘린 파일
            prev, prev_label = None, f"unreadable({type(e).__name__})"
        else:
            prev_label = prev["canonical_pool"].iloc[0] if "canonical_pool" in prev.columns and len(prev) else None
        # 0903 사고: 디스크 고갈 중 23행만 쓰인 CSV 를 pool 라벨만 보고 재사용할 뻔함.
        # 실제 canonical pool 은 항상 2만 행 이상이고 마지막 행이 완결돼야 한다.
        #   완결 판정은 핵심 열만 본다 — 블록별 결측률 열(missrate_H_* 등)은 해당 블록 채널이
        #   전부 결측인 창에서 정상적으로 NaN 이라, 전체 열로 보면 멀쩡한 파일도 "잘림"으로 오판해
        #   매번 재추론하게 된다(0921 실측: CoFormer 24개 전부 재추론 반복).
        core = [c for c in ("y_true", "p_true_class", "correct") if prev is not None and c in prev.columns]
        intact = prev is not None and len(prev) >= 1000 and bool(core) and not prev.iloc[-1][core].isna().any()
        if prev_label == pool_label and intact:
            print(f"    reuse existing inference csv (pool={pool_label}, rows={len(prev)}): {csv_path.name}")
            return prev
        why = f"canonical_pool={prev_label!r} != {pool_label!r}" if prev_label != pool_label else \
              f"suspicious file (rows={len(prev) if prev is not None else 'n/a'}, last row complete={prev is not None and bool(core) and not prev.iloc[-1][core].isna().any()})"
        print(f"    existing csv {why} -> re-infer: {csv_path.name}")

    if model == "mtm":
        from .post_lmm_performance import build_lmm_performance_df
        datapath = paths.DATA_ROOT / "mtm" / target / "datasets" / condition
        df = build_lmm_performance_df(
            datapath=datapath, ckpt_path=ckpt_path, target=target,
            strategy=condition, seed=seed, test_datapath=pool_path,
            missrate_group=missrate_group, out_dir=infer_out_dir, gpu=gpu)
    elif model == "coformer":
        from .post_attention_viz import generate_coformer_infer_for_lmm
        out_path = generate_coformer_infer_for_lmm(
            ckpt_path=ckpt_path, strategy=condition, target=target, seed=seed,
            test_data_root=pool_path, missrate_group=missrate_group, gpu=gpu,
            out_dir=infer_out_dir)
        df = pd.read_csv(out_path)
    else:
        raise ValueError(f"unknown model: {model!r} (expected 'mtm' or 'coformer')")

    # 어느 pool로 만든 파일인지 창 단위 CSV 자체에 남긴다 (skip_existing 검증 + 추적용)
    df["canonical_pool"] = pool_label
    df.to_csv(csv_path, index=False)
    return df


def run_missrate_group_performance(model, targets=None, conditions=None, seeds=None, gpu=0,
                         out_dir=None, infer_out_dir=None, canonical_fill="own",
                         skip_existing=True):
    """model in {'mtm','coformer'} 하나에 대해 targets x conditions x seeds 전체를
    돌며 canonical test pool 기준 group별 성능을 집계한다.

    canonical_fill: 'own'(기본)|'x'|'o' — CANONICAL_FILL_MODES 주석 참고. 어느 pool을
    썼는지는 결과의 canonical_pool 컬럼('X'|'O')에 행마다 기록된다. 창 집합은 모드와
    무관하게 동일하므로(window_id 기준) 창 단위 ΔNLL 짝짓기에는 영향 없다.

    반환/저장:
      seed_level_df  -> out_dir/missrate_group_performance_seed_level_{model}.csv
      summary_df     -> out_dir/missrate_group_performance_summary_{model}.csv (mean±std)
      missing 목록   -> out_dir/missrate_group_performance_missing_{model}.csv (체크포인트 없어
                        건너뛴 (target,condition,seed) 목록 — 학습이 덜 끝났으면 여기 남음)
    """
    from .pre_missing_rate import subject_missrate_group

    if canonical_fill not in CANONICAL_FILL_MODES:
        raise ValueError(f"canonical_fill must be one of {CANONICAL_FILL_MODES}, got {canonical_fill!r}")
    targets = list(targets) if targets else TARGETS
    conditions = list(conditions) if conditions else CONDITIONS
    seeds = list(seeds) if seeds else SEEDS
    out_dir = Path(out_dir) if out_dir else paths.OUTPUTS_ROOT / "analysis" / "missrate_group_performance"
    infer_out_dir = Path(infer_out_dir) if infer_out_dir else paths.OUTPUTS_ROOT / "analysis" / "test_dataset"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[*] model={model} canonical_fill={canonical_fill}")

    seed_rows, missing = [], []
    for target in targets:
        print(f"[*] target={target}: computing subject missrate group from baseline (canonical, "
              f"shared by mtm/coformer/all strategies) ...")
        group_source = paths.DATA_ROOT / "mtm" / target / "datasets" / "baseline"
        missrate_group = subject_missrate_group(group_source, target)["missrate_group"].to_dict()

        for condition in conditions:
            pool_path, pool_label = resolve_canonical_pool(model, target, condition, canonical_fill)
            print(f"[*] {model}/{target}/{condition}: canonical pool = {pool_label} ({pool_path})")
            for seed in seeds:
                ckpt_path, csv_path, status = find_best_val_auroc_checkpoint(model, target, condition, seed)
                if ckpt_path is None:
                    print(f"[!] skip {model}/{target}/{condition}/seed_{seed}: {status} ({csv_path})")
                    missing.append({"model": model, "target": target, "condition": condition,
                                    "seed": seed, "reason": status, "expected_csv": str(csv_path)})
                    continue

                print(f"[*] {model}/{target}/{condition}/seed_{seed}: ckpt={ckpt_path}")
                df = _infer_one(model, target, condition, seed, ckpt_path, missrate_group, gpu,
                                infer_out_dir, pool_path, pool_label, skip_existing=skip_existing)
                scored = score_by_missrate_group(df, group_cols=("strategy",))
                scored.insert(0, "model", model)
                scored.insert(1, "target", target)
                scored.insert(2, "seed", seed)
                scored.insert(3, "canonical_pool", pool_label)
                scored = scored.rename(columns={"strategy": "condition"})
                seed_rows.append(scored)

    key = ["model", "target", "condition", "seed"]
    new_df = (pd.concat(seed_rows, ignore_index=True) if seed_rows
              else pd.DataFrame(columns=key + ["canonical_pool", "missrate_group"] + METRICS))

    # seed-level 은 실행마다 덮어쓰지 않고 (model,target,condition,seed) 단위로 누적/갱신한다 —
    # gad7 만 다시 돌리거나 rate_only 만 추가할 때 다른 행이 날아가지 않도록.
    # per-model 파일이 없으면(merge 뒤 정리로 지웠을 때) 합본 _all 에서 이 model 행을 꺼내 누적 기준으로 쓴다.
    seed_level_path = out_dir / f"missrate_group_performance_seed_level_{model}.csv"
    all_path = out_dir / "missrate_group_performance_seed_level_all.csv"
    old = None
    if seed_level_path.exists() and seed_level_path.stat().st_size > 0:
        old = pd.read_csv(seed_level_path)
    elif all_path.exists() and all_path.stat().st_size > 0:
        old = pd.read_csv(all_path)
        old = old[old["model"] == model].reset_index(drop=True)
        print(f"[*] per-model seed-level 없음 -> 합본에서 {model} {len(old)}행을 누적 기준으로 사용: {all_path}")
    if old is not None:
        if len(new_df):
            done = set(map(tuple, new_df[key].drop_duplicates().itertuples(index=False)))
            old = old[~old[key].apply(tuple, axis=1).isin(done)]
        seed_level_df = pd.concat([old, new_df], ignore_index=True)
    else:
        seed_level_df = new_df
    seed_level_df = seed_level_df.sort_values(key + ["missrate_group"]).reset_index(drop=True)
    seed_level_df.to_csv(seed_level_path, index=False)
    print(f"[*] saved seed-level -> {seed_level_path} ({len(new_df)} new/updated rows, {len(seed_level_df)} total)")

    summary_df = (summarize_across_seeds(seed_level_df, group_cols=("model", "target", "condition", "missrate_group"))
                  if len(seed_level_df) else seed_level_df)
    summary_path = out_dir / f"missrate_group_performance_summary_{model}.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"[*] saved summary (mean+-std over seeds, 누적 전체 기준) -> {summary_path} ({len(summary_df)} rows)")

    # 비어 있어도 헤더는 쓴다 (빈 파일은 read_csv 가 EmptyDataError 로 죽음)
    missing_df = pd.DataFrame(missing, columns=["model", "target", "condition", "seed", "reason", "expected_csv"])
    missing_path = out_dir / f"missrate_group_performance_missing_{model}.csv"
    missing_df.to_csv(missing_path, index=False)
    if len(missing_df):
        print(f"[!] {len(missing_df)}개 (target,condition,seed) 체크포인트 없어 건너뜀 -> {missing_path}")

    return seed_level_df, summary_df, missing_df


def merge_models(out_dir=None, models=("mtm", "coformer")):
    """run_missrate_group_performance()를 model별로 따로 실행(각자 conda env)한 뒤, 저장된
    per-model CSV들을 하나로 합친다. torch/mtm/coformer 전혀 import 안 함 — 아무
    env에서나 실행 가능."""
    out_dir = Path(out_dir) if out_dir else paths.OUTPUTS_ROOT / "analysis" / "missrate_group_performance"
    seed_parts, summary_parts, missing_parts = [], [], []
    for model in models:
        sp = out_dir / f"missrate_group_performance_seed_level_{model}.csv"
        mp = out_dir / f"missrate_group_performance_summary_{model}.csv"
        xp = out_dir / f"missrate_group_performance_missing_{model}.csv"
        if sp.exists():
            seed_parts.append(pd.read_csv(sp))
        else:
            print(f"[!] not found, skipping: {sp}")
        if mp.exists():
            summary_parts.append(pd.read_csv(mp))
        else:
            print(f"[!] not found, skipping: {mp}")
        if xp.exists() and xp.stat().st_size > 0:
            df = pd.read_csv(xp)
            if len(df):
                missing_parts.append(df)

    seed_all = pd.concat(seed_parts, ignore_index=True) if seed_parts else pd.DataFrame()
    summary_all = pd.concat(summary_parts, ignore_index=True) if summary_parts else pd.DataFrame()
    seed_all.to_csv(out_dir / "missrate_group_performance_seed_level_all.csv", index=False)
    summary_all.to_csv(out_dir / "missrate_group_performance_summary_all.csv", index=False)
    print(f"[*] merged -> {out_dir / 'missrate_group_performance_seed_level_all.csv'} ({len(seed_all)} rows)")
    print(f"[*] merged -> {out_dir / 'missrate_group_performance_summary_all.csv'} ({len(summary_all)} rows)")

    if missing_parts:
        missing_all = pd.concat(missing_parts, ignore_index=True)
        missing_all.to_csv(out_dir / "missrate_group_performance_missing_all.csv", index=False)
        print(f"[!] 미완료 run {len(missing_all)}건 -> {out_dir / 'missrate_group_performance_missing_all.csv'}")
        print(missing_all.to_string(index=False))
    return seed_all, summary_all


# =====================================================================
# CLI
# =====================================================================

def build_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=["mtm", "coformer"], default=None,
                    help="mtm 또는 coformer 중 하나 (필수, --merge와는 배타적)")
    ap.add_argument("--targets", nargs="+", default=None, help=f"기본값: {TARGETS}")
    ap.add_argument("--conditions", nargs="+", default=None, help=f"기본값: {CONDITIONS}")
    ap.add_argument("--seeds", nargs="+", type=int, default=None, help=f"기본값: {SEEDS}")
    ap.add_argument("--gpu", type=int, default=0,
                    help="추론용 논리적 GPU 인덱스(CUDA_VISIBLE_DEVICES 마스킹 이후 기준). "
                         "mtm/coformer 둘 다 이 값으로 map_location까지 강제된다.")
    ap.add_argument("--out_dir", type=str, default=None)
    ap.add_argument("--infer_out_dir", type=str, default=None,
                    help="build_lmm_performance_df/generate_coformer_infer_for_lmm이 저장하는 "
                         "window-level CSV 위치. 기본값: outputs/analysis/test_dataset")
    ap.add_argument("--canonical_fill", choices=list(CANONICAL_FILL_MODES), default="own",
                    help="canonical test pool의 period-fill 모드. own(기본)=각 조건을 자기 학습 "
                         "전처리와 같은 pool에서 평가(mtm: baseline->X, 나머지->O; coformer: 항상 X). "
                         "근거 수치는 CANONICAL_FILL_MODES 주석 참고.")
    ap.add_argument("--no_skip_existing", dest="skip_existing", action="store_false",
                    help="이미 있는 창 단위 CSV도 무시하고 전부 재추론 (기본: 같은 pool 라벨이면 재사용)")
    ap.add_argument("--merge", action="store_true",
                    help="추론 없이 --model mtm/coformer로 각각 만들어둔 결과만 합친다")
    return ap.parse_args()


if __name__ == "__main__":
    args = build_args()
    if args.merge:
        merge_models(out_dir=args.out_dir)
    else:
        if args.model is None:
            raise SystemExit("--model {mtm,coformer} 가 필요합니다 (또는 --merge)")
        run_missrate_group_performance(
            model=args.model, targets=args.targets, conditions=args.conditions,
            seeds=args.seeds, gpu=args.gpu, out_dir=args.out_dir,
            infer_out_dir=args.infer_out_dir, canonical_fill=args.canonical_fill,
            skip_existing=args.skip_existing)
