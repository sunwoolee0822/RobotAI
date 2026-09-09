"""
post_build_lmm_input.py
===================
post_missrate_group_performance.py 가 만든 창 단위 canonical-pool 추론 CSV
(outputs/analysis/lmm_effect_size/{model}_infer_{strategy}_seed{seed}.csv) 를 읽어
ΔNLL LMM 입력용 long-format 표를 만든다.

  ΔNLL(subject, seed, strategy) = mean_w[ nll_strategy(w) − nll_ref(w) ],  w ∈ 그 subject의 창
  (ref 기본값 high_missing. 같은 seed끼리 짝짓고(seed-matched), 창은 window_id로 paired.)

행 단위 = (model, target, subject_id, seed, strategy). subject당 |strategies| × |seeds| 행
(기본 5 × 3 = 15) → R에서 (1 | subject_id) 랜덤절편.

주 분석은 high group만 쓰므로(--group high 기본) low/all 창은 평균에서 제외한다. group 는
subject 속성이라 subject 전체가 한 group에 속한다 → high subject만 남는다.

canonical pool 주의: missrate_group_performance --canonical_fill own 에서 strategy(augmented_*)와
ref(high_missing)는 둘 다 pool O(fill-O)로 평가되므로 뺄셈 안에서 전처리가 동일하다.
baseline 은 pool X 라 ΔNLL 에 넣지 않는다(결과표 행일 뿐). 어느 pool 이었는지는
canonical_pool_strategy / canonical_pool_ref 컬럼으로 남기고, 둘이 다르면 경고한다.

인구통계는 CoFormer 추론 CSV 에 Sex/Age 가 없어서(attention_viz 쪽 df 구성) 두 모델
공통으로 pre_label_compare.build_demo_lookup() 에서 join 한다: age(연속), age_group, sex_F.
patient 는 subject 대표 라벨(그 subject 창의 y_true 평균 ≥ 0.5; inject.build_subject_cell_label
과 동일 규칙).

사용법 (torch 불필요 — 아무 env 에서나; 단 build_demo_lookup 이 DATA_ROOT/cache/survey_all.pkl 을 읽음):
  ROBOTAI_DATA_ROOT=/home/hail/HDD/robot_ai/sw/data \
  python -m src.analysis.post_build_lmm_input --models mtm coformer --targets phq9 gad7
  # rate_only 합류 후:
  python -m src.analysis.post_build_lmm_input --strategies augmented_uniform augmented_age \
      augmented_age_sex augmented_full augmented_rate_only
출력: outputs/analysis/lmm/lmm_input_{target}.csv (model 컬럼 포함), 누락 목록 lmm_input_missing.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .. import paths
from .post_missrate_group_performance import CONDITIONS, SEEDS, TARGETS, infer_csv_path

DEFAULT_STRATEGIES = ["augmented_uniform", "augmented_age", "augmented_age_sex", "augmented_full", "augmented_rate_only"]
DEFAULT_REF = "high_missing"
NEEDED = ["subject_id", "window_id", "seed", "y_true", "nll", "missrate_group"]


def _load_infer(model, target, condition, seed, infer_dir):
    p = infer_csv_path(model, target, condition, seed, infer_dir)
    if not p.exists():
        return None, p
    df = pd.read_csv(p)
    missing = [c for c in NEEDED if c not in df.columns]
    if missing:
        raise KeyError(f"{p.name}: 필요한 컬럼 없음 {missing}")
    df["subject_id"] = df["subject_id"].astype(str)
    if "canonical_pool" not in df.columns:
        df["canonical_pool"] = np.nan
    return df, p


def paired_delta(df_s, df_r, strategy, ref):
    """창 단위 paired 뺄셈. window_id 로 inner-join, 창 집합 불일치는 경고."""
    ws, wr = set(df_s["window_id"]), set(df_r["window_id"])
    if ws != wr:
        print(f"    [!] window set mismatch {strategy} vs {ref}: only_s={len(ws - wr)} only_r={len(wr - ws)} "
              f"-> inner-join {len(ws & wr)} 창만 사용")
    m = df_s.merge(df_r[["window_id", "nll", "canonical_pool"]], on="window_id",
                   how="inner", suffixes=("", "_ref"))
    m["delta_nll"] = m["nll"] - m["nll_ref"]
    return m


def build_lmm_input(models, targets, strategies, ref=DEFAULT_REF, seeds=None, group="high",
                    infer_dir=None, out_dir=None):
    seeds = list(seeds) if seeds else SEEDS
    infer_dir = Path(infer_dir) if infer_dir else paths.OUTPUTS_ROOT / "analysis" / "lmm_effect_size"
    out_dir = Path(out_dir) if out_dir else paths.OUTPUTS_ROOT / "analysis" / "lmm"
    out_dir.mkdir(parents=True, exist_ok=True)

    from .pre_label_compare import build_demo_lookup
    demo = build_demo_lookup()                       # index=subject_id: Sex, Age, AgeGroup
    demo.index = demo.index.astype(str)
    demo = demo.rename(columns={"Age": "age", "AgeGroup": "age_group"})
    demo["sex_F"] = (demo["Sex"] == "Female").astype(float)
    demo.loc[demo["Sex"].isna(), "sex_F"] = np.nan

    missing_rows, per_target = [], {}
    for target in targets:
        rows = []
        for model in models:
            for seed in seeds:
                df_r, p_r = _load_infer(model, target, ref, seed, infer_dir)
                if df_r is None:
                    missing_rows.append(dict(model=model, target=target, seed=seed, condition=ref, expected=str(p_r)))
                    print(f"[!] ref 없음: {p_r}")
                    continue
                for strategy in strategies:
                    df_s, p_s = _load_infer(model, target, strategy, seed, infer_dir)
                    if df_s is None:
                        missing_rows.append(dict(model=model, target=target, seed=seed, condition=strategy, expected=str(p_s)))
                        print(f"[!] strategy 없음: {p_s}")
                        continue
                    m = paired_delta(df_s, df_r, strategy, ref)
                    if group != "all":
                        m = m[m["missrate_group"] == group]
                    if m.empty:
                        continue
                    pools = (m["canonical_pool"].dropna().unique().tolist(),
                             m["canonical_pool_ref"].dropna().unique().tolist())
                    if pools[0] != pools[1]:
                        print(f"    [!] pool 불일치 {model}/{strategy} s{seed}: strategy={pools[0]} ref={pools[1]} "
                              f"— 뺄셈 양변 전처리가 다름 (baseline 을 strategy 로 넣으면 이렇게 됨)")
                    g = m.groupby("subject_id")
                    agg = pd.DataFrame({
                        "n_windows": g.size(),
                        "nll_strategy": g["nll"].mean(),
                        "nll_ref": g["nll_ref"].mean(),
                        "delta_nll": g["delta_nll"].mean(),
                        "patient": (g["y_true"].mean() >= 0.5).astype(int),
                        "missrate_group": g["missrate_group"].first(),
                        "canonical_pool_strategy": g["canonical_pool"].first(),
                        "canonical_pool_ref": g["canonical_pool_ref"].first(),
                    }).reset_index()
                    agg.insert(0, "model", model)
                    agg.insert(1, "target", target)
                    agg.insert(3, "seed", seed)
                    agg.insert(4, "strategy", strategy)
                    rows.append(agg)
        if not rows:
            print(f"[!] target={target}: 만들 행이 없음")
            continue
        out = pd.concat(rows, ignore_index=True)
        out = out.join(demo[["age", "age_group", "sex_F"]], on="subject_id")
        n_nodemo = out["age"].isna().sum()
        if n_nodemo:
            print(f"    [!] 인구통계 없는 행 {n_nodemo} (subject demo 미매칭) — R 에서 NA 처리 필요")
        out_path = out_dir / f"lmm_input_{target}.csv"
        out.to_csv(out_path, index=False)
        per_target[target] = out
        print(f"[*] {target}: {len(out)} rows -> {out_path}")
        print(out.groupby(["model", "strategy"]).agg(n_rows=("subject_id", "size"), n_subjects=("subject_id", "nunique"),
                                                      n_seeds=("seed", "nunique"), delta_nll_mean=("delta_nll", "mean"))
                 .round(4).to_string())

    miss = pd.DataFrame(missing_rows)
    miss.to_csv(out_dir / "lmm_input_missing.csv", index=False)
    if len(miss):
        print(f"[!] 누락 (model,target,seed,condition) {len(miss)}건 -> {out_dir / 'lmm_input_missing.csv'}")
    return per_target, miss


def build_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="+", default=["mtm", "coformer"])
    ap.add_argument("--targets", nargs="+", default=TARGETS)
    ap.add_argument("--strategies", nargs="+", default=DEFAULT_STRATEGIES,
                    help=f"ΔNLL 을 계산할 조건들 (기본 {DEFAULT_STRATEGIES}); 모두 {CONDITIONS} 중 하나")
    ap.add_argument("--ref", default=DEFAULT_REF, help="빼기 기준 조건 (기본 high_missing)")
    ap.add_argument("--seeds", nargs="+", type=int, default=None)
    ap.add_argument("--group", choices=["high", "low", "all"], default="high",
                    help="어느 group subject 만 남길지 (주 분석 high)")
    ap.add_argument("--infer_dir", default=None)
    ap.add_argument("--out_dir", default=None)
    return ap.parse_args()


if __name__ == "__main__":
    a = build_args()
    bad = [s for s in a.strategies + [a.ref] if s not in CONDITIONS]
    if bad:
        raise SystemExit(f"unknown condition(s): {bad}; must be in {CONDITIONS}")
    build_lmm_input(a.models, a.targets, a.strategies, ref=a.ref, seeds=a.seeds, group=a.group,
                    infer_dir=a.infer_dir, out_dir=a.out_dir)
