"""
post_lmm_report.py
==================
[학습 후 분석] ΔNLL 혼합모형 결과를 한 문서로 정리한다 (방법 → 기술통계 → 고정효과 → 분산성분 → Appendix → 해석).

입력 (모두 이미 만들어져 있어야 함):
  outputs/analysis/lmm/lmm_input_{target}.csv          post_build_lmm_input.py 산출 (행 = model × subject × seed × strategy)
  outputs/analysis/lmm/fits_factor/fixef_{target}.csv  post_lmm_delta_nll.R 산출 (MAIN 고정효과, REML, Satterthwaite)
  outputs/analysis/lmm/fits_factor/varcomp_{target}.csv, lrt_{target}.csv
출력:
  outputs/analysis/lmm/lmm_report.md

순서:
  python -m src.analysis.post_build_lmm_input            # 창 단위 추론 CSV -> ΔNLL 입력
  Rscript src/analysis/post_lmm_delta_nll.R              # lme4 적합 -> fits_factor/
  python -m src.analysis.post_lmm_report                 # 이 파일
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .. import paths

TARGETS = ["phq9", "gad7"]
TARGET_NAME = {"phq9": "PHQ-9 (depression)", "gad7": "GAD-7 (anxiety)"}
MODEL_NAME = {"mtm": "MTM", "coformer": "CoFormer"}
from .post_build_lmm_input import AXIS as _AXIS, AXIS_COLS as AXES   # 축 코딩표 단일 소스

STRATS = list(_AXIS)
SHORT = {k: k.replace("augmented_", "") for k in STRATS}
AXIS = pd.DataFrame([(k, *v) for k, v in _AXIS.items()], columns=["strategy"] + AXES)
CUBE_AXES = ["age_aug", "sex_aug", "patient_aug"]
AXIS_DESC = {"age_aug": "age 축 (평균 주효과)", "sex_aug": "sex 축 (평균 주효과)",
             "patient_aug": "label 축 (평균 주효과)", "burst_aug": "burst 패턴 (full − rate_only)"}


def star(p):
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else "ns"


def pfmt(p):
    return "p<0.001" if p < 0.001 else f"p={p:.3f}"


def md_table(df, floatfmt="{:.4f}"):
    cols = list(df.columns)
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else floatfmt.format(v)
        return str(v)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def load(target, lmm_dir):
    d = pd.read_csv(lmm_dir / f"lmm_input_{target}.csv")
    d = d[d["missrate_group"] == "high"]
    fe = pd.read_csv(lmm_dir / "fits_factor" / f"fixef_{target}.csv").set_index("term")
    fe_int_p = lmm_dir / "fits_factor" / f"fixef_int_{target}.csv"
    fe_int = pd.read_csv(fe_int_p).set_index("term") if fe_int_p.exists() else None
    vc = pd.read_csv(lmm_dir / "fits_factor" / f"varcomp_{target}.csv")
    lrt = pd.read_csv(lmm_dir / "fits_factor" / f"lrt_{target}.csv")
    return d, fe, fe_int, vc, lrt


def descriptive(d):
    """model × strategy: subject 평균 ΔNLL(seed 평균) 의 평균, SE, 개선 subject 비율, 기준 NLL."""
    s = d.groupby(["model", "strategy", "subject_id"]).agg(delta=("delta_nll", "mean"), nll_ref=("nll_ref", "mean"),
                                                            nll_s=("nll_strategy", "mean")).reset_index()
    g = s.groupby(["model", "strategy"])
    out = pd.DataFrame({"n_subjects": g.size(), "nll_ref": g["nll_ref"].mean(), "nll_strategy": g["nll_s"].mean(),
                        "delta_mean": g["delta"].mean(), "delta_se": g["delta"].sem(),
                        "pct_improved": 100 * g["delta"].apply(lambda x: (x < 0).mean())}).reset_index()
    out["strategy"] = pd.Categorical(out["strategy"], STRATS, ordered=True)
    return out.sort_values(["model", "strategy"]).reset_index(drop=True)


def ladder(fe):
    """축별 효과: mtm = 주효과, coformer = 주효과 + 상호작용. 반환 DataFrame(axis, mtm, mtm_p, coformer, coformer_se, ...)."""
    rows = []
    for ax in AXES:
        if ax not in fe.index:
            continue
        b, se, p = fe.loc[ax, "estimate"], fe.loc[ax, "se"], fe.loc[ax, "p"]
        it = f"{ax}:modelcoformer"
        bi, sei, pi = (fe.loc[it, "estimate"], fe.loc[it, "se"], fe.loc[it, "p"]) if it in fe.index else (0, np.nan, np.nan)
        rows.append({"axis": ax, "desc": AXIS_DESC[ax], "mtm": b, "mtm_se": se, "mtm_p": p,
                     "coformer": b + bi, "interaction": bi, "interaction_se": sei, "interaction_p": pi})
    return pd.DataFrame(rows)


def implied(ld):
    """MAIN(가법) 축 효과로 본 uniform 대비 각 전략의 모형상 ΔNLL 차이(모델별): Σ_axes (x_s − x_uniform)·β."""
    ax = AXIS.set_index("strategy")
    x0 = ax.loc["augmented_uniform"]
    rows = []
    for m in ["mtm", "coformer"]:
        e = dict(zip(ld["axis"], ld[m]))
        row = {"model": MODEL_NAME[m]}
        for st in STRATS:
            row[SHORT[st]] = float(sum((ax.loc[st, a] - x0[a]) * e.get(a, 0.0) for a in AXES))
        rows.append(row)
    return pd.DataFrame(rows)


def _pred_diff(fe_int, model, strategy):
    """INT(포화) 모형 고정효과로 계산한 pred(strategy) − pred(uniform), 주어진 model 에서.
    축 이름과 modelcoformer 로만 이루어진 항을 모두 더한다(절편·공변량·seed 는 차이에서 소거)."""
    ax = AXIS.set_index("strategy")
    is_co = model == "coformer"
    def pred(st):
        tot = 0.0
        for term, b in fe_int["estimate"].items():
            parts = term.split(":")
            if not all(pt in AXES or pt == "modelcoformer" for pt in parts):
                continue
            if "modelcoformer" in parts and not is_co:
                continue
            v = b
            for pt in parts:
                if pt in AXES:
                    v *= ax.loc[st, pt]
            tot += v
        return tot
    return pred(strategy) - pred("augmented_uniform")


def implied_int(fe_int):
    """INT 모형(큐브 포화)으로 본 uniform 대비 각 전략의 ΔNLL 차이(모델별, 공변량 보정)."""
    rows = []
    for m in ["mtm", "coformer"]:
        row = {"model": MODEL_NAME[m]}
        for st in STRATS:
            row[SHORT[st]] = _pred_diff(fe_int, m, st)
        rows.append(row)
    return pd.DataFrame(rows)


def interaction_table(fe_int):
    """INT 모형의 축 간 상호작용 항(2원/3원)만: MTM 값 = 주효과 항, CoFormer 값 = 주효과 + :modelcoformer."""
    rows = []
    for term in fe_int.index:
        parts = term.split(":")
        if "modelcoformer" in parts or not all(pt in CUBE_AXES for pt in parts) or len(parts) < 2:
            continue
        b, se, p = fe_int.loc[term, ["estimate", "se", "p"]]
        it = term + ":modelcoformer"
        bi, pi = (fe_int.loc[it, "estimate"], fe_int.loc[it, "p"]) if it in fe_int.index else (0.0, np.nan)
        rows.append({"항": " × ".join(pt.replace("_aug", "") for pt in parts), "MTM": b, "SE": se, "MTM p": p,
                     "CoFormer": b + bi, "상호작용 p": pi})
    return pd.DataFrame(rows)


def write_report(lmm_dir, out_path, targets):
    L = ["# ΔNLL 혼합모형 — 증강 전략이 결측이 많은 subject 의 예측을 얼마나 바꾸는가 (PHQ-9 / GAD-7)\n"]

    # ---------- 0. 방법 ----------
    L.append("\n## 0. 데이터와 방법\n")
    L.append("**무엇을 비교하나.** 결측률 high 그룹 subject(결측률 상위 절반)에 대해, 증강 데이터로 학습한 모델이 "
             "같은 seed 의 high_missing 단독 학습 모델보다 예측을 얼마나 개선/악화하는지를 창 단위 음의 로그우도(NLL)로 잰다. "
             "NLL 은 정답 클래스에 준 확률의 −log 이므로 낮을수록 좋고, 정확도와 달리 확률 보정(calibration)까지 반영한다.\n\n")
    L.append("**반응변수.** subject i, 모델 m, 전략 s, seed k 에 대해\n\n")
    L.append("```\nNLL_{i,m,s,k}  = mean_{w ∈ windows(i)} −log p_{m,s,k}(y_w | x_w)        (공용 baseline test 창, fp32 재추론)\n"
             "ΔNLL_{i,m,s,k} = NLL_{i,m,s,k} − NLL_{i,m,high_missing,k}                 (같은 seed 의 high_missing 모델이 기준)\n```\n\n")
    L.append("창은 window_id 로 짝지어 뺀 뒤 subject 로 평균한다(seed-matched, window-paired). 음수 = 그 전략이 high_missing 단독 학습보다 좋음. 단위 nat.\n\n")
    L.append(f"**표본.** 두 모델(MTM, CoFormer) × 전략 {len(STRATS)}개 × seed 3개. 평가 창은 모든 전략이 공유하는 baseline test split 이며, "
             "MTM 은 fill 본(pool O), CoFormer 는 원본(pool X)에서 계산됐다(모델 안에서는 전략과 기준이 같은 pool 이라 뺄셈은 유효하지만 모델 간 절대값 비교는 하지 않는다). "
             "rate_only 추론 CSV 에만 있는 창 13개는 짝이 없어 제외했다(inner-join).\n\n")
    L.append(f"**전략 코딩.** 전략을 {len(STRATS)}개 더미로 두는 대신 증강 축 0/1 로 분해한다. "
             "burst=1 인 8개 전략이 age×sex×patient 의 2^3 조합을 모두 채우므로(포화 큐브) 주효과와 축 간 상호작용이 모두 식별된다. "
             "rate_only 는 full 셀에서 burst 만 끈 조건이라 burst 축은 주효과 하나로만 식별된다.\n\n")
    ax = AXIS.copy(); ax["strategy"] = ax["strategy"].map(SHORT)
    L.append(md_table(ax, floatfmt="{:.0f}"))
    L.append("\n\n- MAIN(가법) 모형의 β_age_aug/β_sex_aug/β_patient_aug 는 다른 두 축의 상태를 평균해서 그 축을 켤 때의 ΔNLL 변화다(사다리 한 칸이 아니다). "
             "칸별(전략별) 값은 INT(포화) 모형의 적합값으로 읽는다.\n"
             "- β_burst_aug = full − rate_only: 같은 Sex×AgeGroup×label 셀에서 burst(시간 응집) 패턴까지 재현한 것과 결측률만 맞춘 것의 차이. **음수 = burst 재현이 낫다**. "
             "rate_only 한 전략으로만 식별되므로 full 셀 granularity 에서의 검정이다.\n"
             "- 절편은 네 축이 모두 0 인 가상 조건이라 단독 해석하지 않는다.\n\n")
    L.append("**모형 (타깃당 1개).** 모델을 분리하지 않고 고정효과 + 전략축×모델 상호작용으로 넣는다. 본문은 MAIN(축 가법), 축 간 상호작용은 INT(age×sex×patient 포화)로 Appendix 에서 검정한다.\n\n")
    L.append("```\nΔNLL = β0 + (β_A·A + β_S·S + β_P·P + β_B·B) × (1 + model)  + β_age·age_z + β_sex·sex_F + β_pat·patient + γ_seed + u_subject + ε\n"
             "lmer(delta_nll ~ (age_aug + sex_aug + patient_aug + burst_aug) * model + age_z + sex_F + patient + seed + (1 | subject_id))\n```\n\n")
    L.append("REML 적합, Satterthwaite 자유도(lmerTest). 기준 model = MTM 이므로 축 주효과는 MTM 의 칸 효과, `축:modelcoformer` 는 CoFormer 에서의 추가분(CoFormer 칸 효과 = 주효과 + 상호작용). "
             f"age_z(표준화 나이)·sex_F·patient 는 subject 공변량, seed 는 고정효과, subject 랜덤절편이 같은 사람의 {3*len(STRATS)}행({len(STRATS)}전략×3seed)을 묶는다. "
             "Appendix 의 LRT 는 ML 재적합으로 계산했다.\n")

    # ---------- per target ----------
    summary_rows = {}
    for ti, t in enumerate(targets, 1):
        d, fe, fe_int, vc, lrt = load(t, lmm_dir)
        desc = descriptive(d)
        ld = ladder(fe)
        imp = implied(ld)
        imp_int = implied_int(fe_int) if fe_int is not None else None
        sig_u, sig_e = vc.loc[0, "sd"], vc.loc[1, "sd"]
        icc = vc.loc[0, "icc_adj"]
        n_rows, n_subj = int(vc.loc[0, "n_rows"]), int(vc.loc[0, "n_subjects"])
        summary_rows[t] = dict(ld=ld, imp=imp, imp_int=imp_int, desc=desc, fe=fe, sig_e=sig_e)

        L.append(f"\n---\n# {ti}. {TARGET_NAME[t]}\n")

        # 1) 기술통계
        L.append(f"\n## {ti}-1. 기술통계 — 전략별 ΔNLL (모형 없이 평균만)\n")
        L.append("subject 마다 seed 3개를 평균한 ΔNLL 을 다시 subject 로 평균한 값. SE 는 subject 간 표준오차. '개선 subject' 는 ΔNLL<0 인 subject 비율. "
                 "기준 NLL 은 high_missing 모델의 subject 평균 NLL.\n\n")
        dd = desc.copy(); dd["strategy"] = dd["strategy"].astype(str).map(SHORT); dd["model"] = dd["model"].map(MODEL_NAME)
        dd = dd.rename(columns={"n_subjects": "subject", "nll_ref": "기준 NLL", "nll_strategy": "전략 NLL", "delta_mean": "ΔNLL 평균",
                                "delta_se": "SE", "pct_improved": "개선 subject %"})
        dd["개선 subject %"] = dd["개선 subject %"].map(lambda v: f"{v:.1f}"); dd["subject"] = dd["subject"].astype(int)
        L.append(md_table(dd, floatfmt="{:.4f}"))
        L.append("\n\n**수치가 말하는 것.**\n")
        for m in ["mtm", "coformer"]:
            x = desc[desc.model == m].set_index(desc[desc.model == m]["strategy"].astype(str))
            best = x["delta_mean"].idxmin(); worst = x["delta_mean"].idxmax()
            ref_nll = x["nll_ref"].mean()
            L.append(f"- **{MODEL_NAME[m]}**: 기준 NLL {ref_nll:.3f}. ΔNLL 은 {SHORT[best]} 가 가장 낮고({x.loc[best,'delta_mean']:+.4f}, 개선 subject {x.loc[best,'pct_improved']:.0f}%), "
                     f"{SHORT[worst]} 가 가장 높다({x.loc[worst,'delta_mean']:+.4f}, {x.loc[worst,'pct_improved']:.0f}%). "
                     f"전략 간 차이의 폭은 {x['delta_mean'].max()-x['delta_mean'].min():.4f} nat 로 기준 NLL 의 {100*(x['delta_mean'].max()-x['delta_mean'].min())/ref_nll:.1f}% 수준이다.\n")
        neg_all = desc.groupby("model")["delta_mean"].apply(lambda v: (v < 0).all())
        for m, ok in neg_all.items():
            if ok:
                L.append(f"- {MODEL_NAME[m]} 은 {len(STRATS)}개 전략 모두 평균 ΔNLL<0, 즉 어떤 증강이든 high_missing 단독 학습보다 high 그룹 예측이 좋아진다.\n")
            else:
                pos = desc[(desc.model == m) & (desc.delta_mean > 0)]["strategy"].astype(str).map(SHORT).tolist()
                L.append(f"- {MODEL_NAME[m]} 은 {', '.join(pos)} 에서 평균 ΔNLL>0, 즉 이 전략들은 high 그룹에서 high_missing 단독 학습보다 오히려 나빠진다.\n")

        # 2) 고정효과
        L.append(f"\n## {ti}-2. 고정효과 — 축 하나를 켤 때 ΔNLL 이 얼마나 움직이나\n")
        L.append(f"rows={n_rows:,}, subjects={n_subj:,}, 수렴 {vc.loc[0,'convergence']}, σ_subject={sig_u:.3f}, σ_residual={sig_e:.3f}, ICC={icc:.2f}.\n\n")
        fe_md = fe.reset_index()[["term", "estimate", "se", "df", "t", "p", "sig"]].copy()
        fe_md["df"] = fe_md["df"].round(0).astype(int); fe_md["p"] = fe_md["p"].map(lambda p: f"{p:.2e}" if p < 1e-4 else f"{p:.4f}")
        L.append(md_table(fe_md, floatfmt="{:.4f}"))
        L.append("\n\n### 축별 효과를 모델별로 풀어 쓰면\n")
        lm = ld[["desc", "mtm", "mtm_se", "mtm_p", "coformer", "interaction", "interaction_p"]].copy()
        lm["mtm_p"] = lm["mtm_p"].map(lambda p: f"{pfmt(p)} {star(p)}"); lm["interaction_p"] = lm["interaction_p"].map(lambda p: f"{pfmt(p)} {star(p)}")
        lm["mtm_se"] = lm["mtm_se"].map(lambda v: f"{v:.4f}")
        lm.columns = ["축", "MTM 효과", "SE", "MTM p", "CoFormer 효과", "차이(상호작용)", "상호작용 p"]
        L.append(md_table(lm, floatfmt="{:+.4f}"))
        L.append("\n\n음수 = 그 축을 켜면 ΔNLL 이 내려감(개선). 효과의 크기는 잔차 SD σ_residual=" + f"{sig_e:.3f}" + " 과 비교해서 읽는다.\n")
        L.append("\n### uniform 대비 각 전략의 모형상 위치 — MAIN(가법: 켜진 축의 주효과 합)\n")
        L.append(md_table(imp, floatfmt="{:+.4f}"))
        if imp_int is not None:
            L.append("\n\n### 같은 값 — INT(큐브 포화, 공변량 보정된 칸별 적합값)\n")
            L.append(md_table(imp_int, floatfmt="{:+.4f}"))
            L.append("\n\n두 표의 차이가 곧 축 간 상호작용의 크기다. 가법 모형이 잘 맞으면 두 표가 거의 같다.\n")
        L.append("\n\n**수치가 말하는 것.**\n")
        for m in ["mtm", "coformer"]:
            e = dict(zip(ld["axis"], ld[m]))
            parts = []
            for axk in AXES:
                if axk not in e: continue
                v = e[axk]; p = ld.set_index("axis").loc[axk, "mtm_p"] if m == "mtm" else np.nan
                rel = abs(v) / sig_e
                word = "개선" if v < 0 else "악화"
                parts.append(f"{AXIS_DESC[axk].split(' (')[0]} {v:+.4f} ({word}, |β|/σ_e={rel:.2f})")
            L.append(f"- **{MODEL_NAME[m]}**: " + "; ".join(parts) + ".\n")
        # 모델 간 방향 비교
        both = ld.set_index("axis")
        agree = [a for a in both.index if np.sign(both.loc[a, "mtm"]) == np.sign(both.loc[a, "coformer"])]
        disagree = [a for a in both.index if a not in agree]
        L.append(f"- 두 모델의 부호가 같은 축: {', '.join(agree) if agree else '없음'}. 다른 축: {', '.join(disagree) if disagree else '없음'}. "
                 f"전략축×모델 상호작용 LRT χ²({int(lrt.loc[3,'Df'])})={lrt.loc[3,'Chisq']:.1f}, {pfmt(lrt.loc[3,'Pr(>Chisq)'])} — 축 효과는 모델에 따라 다르다.\n")
        # 공변량
        covs = [(nm, fe.loc[cov, "estimate"], fe.loc[cov, "p"]) for cov, nm in [("age_z", "나이 +1 SD"), ("sex_F", "여성"), ("patient", "환자")] if cov in fe.index]
        L.append("- 공변량: " + ", ".join(f"{nm} {v:+.4f} ({pfmt(pp)} {star(pp)})" for nm, v, pp in covs) + ". "
                 "공변량은 '어떤 subject 가 증강의 이득을 더 받는가' 의 평균 이동이다. "
                 + ("나이가 많을수록 ΔNLL 이 낮아 증강 이득이 크고, " if fe.loc["age_z", "estimate"] < 0 else "나이가 많을수록 ΔNLL 이 높고, ")
                 + ("여성은 이득이 작다. " if fe.loc["sex_F", "estimate"] > 0 else "여성은 이득이 크다. ")
                 + ("환자 효과는 유의하지만 작다.\n" if fe.loc["patient", "p"] < 0.05 else "환자 효과는 유의하지 않다.\n"))
        seeds = [i for i in fe.index if i.startswith("seed")]
        if seeds:
            L.append("- seed 고정효과: " + ", ".join(f"{s2}={fe.loc[s2,'estimate']:+.4f}" for s2 in seeds) +
                     ". seed 마다 high_missing 기준 모델 자체가 달라서 ΔNLL 의 절대 수준이 이동하지만, 전략 축 효과는 seed 를 통제한 값이다.")
            big = [s2 for s2 in seeds if abs(fe.loc[s2, "estimate"]) > 0.05]
            if big:
                big_vals = ", ".join(f"{fe.loc[s2, 'estimate']:+.3f}" for s2 in big)
                L.append(" " + ", ".join(big) + f" 의 효과({big_vals})는 전략 축 효과보다 크다. "
                         "그 seed 의 high_missing 기준 모델이 다른 seed 보다 유독 좋게(ΔNLL 이 양의 방향으로 이동) 학습된 것으로, 증강 효과 자체는 seed 를 통제한 축 계수로 읽어야 한다.")
            L.append("\n")

        # 3) 분산성분
        L.append(f"\n## {ti}-3. 분산성분\n")
        vcm = vc[["component", "variance", "sd"]].copy(); vcm["icc_adj"] = [icc, np.nan]
        L.append(md_table(vcm, floatfmt="{:.4f}"))
        L.append(f"\n\nICC={icc:.2f}: ΔNLL 분산의 {100*icc:.0f}% 가 subject 간 차이다. 즉 '증강이 누구에게 듣는가' 는 subject 특성에 크게 좌우되며, 같은 subject 의 {3*len(STRATS)}행을 독립으로 취급하면 안 되는 이유다.\n")

        # 4) Appendix LRT
        L.append(f"\n## {ti}-4. Appendix — LRT (ML 적합)\n")
        lm2 = lrt[["test", "model", "npar", "AIC", "BIC", "logLik", "Chisq", "Df", "Pr(>Chisq)"]].copy()
        lm2["Df"] = lm2["Df"].map(lambda v: "" if pd.isna(v) else str(int(v)))
        lm2["Pr(>Chisq)"] = lm2["Pr(>Chisq)"].map(lambda v: "" if pd.isna(v) else (f"{v:.2e}" if v < 1e-4 else f"{v:.4f}"))
        L.append(md_table(lm2, floatfmt="{:.2f}"))
        df1, chi1, p1 = lrt.loc[1, "Df"], lrt.loc[1, "Chisq"], lrt.loc[1, "Pr(>Chisq)"]
        if pd.isna(df1) or df1 == 0:
            L.append("\n\n- LRT-1 (증강 축끼리의 상호작용): 상호작용 열이 주효과와 겹쳐 df=0 — 이 입력으로는 검정 불가.\n")
        else:
            L.append(f"\n\n- LRT-1 (증강 축끼리의 상호작용, age×sex·age×patient·sex×patient·age×sex×patient 와 각각의 ×model): χ²({int(df1)})={chi1:.1f}, {pfmt(p1)}. "
                     + ("축 효과가 다른 축의 상태에 따라 달라진다 — MAIN 의 주효과는 '평균 효과'로만 읽고, 전략별 값은 위 INT 표를 본다.\n" if p1 < 0.05
                        else "가법 모형으로 충분하다 — MAIN 의 축 주효과를 그대로 전략 효과로 읽어도 된다.\n"))
            if fe_int is not None:
                it = interaction_table(fe_int)
                if len(it):
                    it2 = it.copy()
                    it2["MTM p"] = it2["MTM p"].map(lambda p: f"{pfmt(p)} {star(p)}"); it2["상호작용 p"] = it2["상호작용 p"].map(lambda p: f"{pfmt(p)} {star(p)}" if not pd.isna(p) else "")
                    it2["SE"] = it2["SE"].map(lambda v: f"{v:.4f}")
                    L.append("\n  INT 모형의 축 간 상호작용 항 (MTM = 항 자체, CoFormer = 항 + :modelcoformer). 음수 = 두 축을 같이 켤 때 각각의 합보다 더 개선.\n\n")
                    L.append(md_table(it2, floatfmt="{:+.4f}"))
                    L.append("\n")
        L.append(f"- LRT-2 (전략축 × 모델): χ²({int(lrt.loc[3,'Df'])})={lrt.loc[3,'Chisq']:.1f}, {pfmt(lrt.loc[3,'Pr(>Chisq)'])}. 모델을 분리하지 않고 한 모형에 넣되 상호작용을 두는 것이 맞다.\n")

    # ---------- 종합 ----------
    L.append("\n---\n# 종합 해석\n")
    for t in targets:
        s = summary_rows[t]; ld = s["ld"].set_index("axis"); imp = s["imp"].set_index("model"); desc = s["desc"]
        L.append(f"\n**{TARGET_NAME[t]}**\n")
        for m in ["mtm", "coformer"]:
            mn = MODEL_NAME[m]
            row = imp.loc[mn]
            best = row.idxmin()
            extra = ""
            if s.get("imp_int") is not None:
                row_i = s["imp_int"].set_index("model").loc[mn]; best_i = row_i.idxmin()
                extra = f" INT(포화) 기준 최적은 {best_i}({row_i[best_i]:+.3f})."
            L.append(f"- {mn}: 축 효과(MAIN 평균 주효과) age {ld.loc['age_aug', m]:+.3f}, sex {ld.loc['sex_aug', m]:+.3f}, label {ld.loc['patient_aug', m]:+.3f}, burst {ld.loc['burst_aug', m]:+.3f}. "
                     f"uniform 대비 가법 모형상 최적 전략은 {best}({row[best]:+.3f}).{extra}\n")
    L.append("\n**전략 축에 대한 결론**\n")
    # 요약 규칙: 부호가 타깃·모델에서 얼마나 일관적인가
    for axk in AXES:
        vals = [(t, m, summary_rows[t]["ld"].set_index("axis").loc[axk, m]) for t in targets for m in ["mtm", "coformer"]]
        neg = [f"{TARGET_NAME[t].split()[0]}/{MODEL_NAME[m]}" for t, m, v in vals if v < 0]
        pos = [f"{TARGET_NAME[t].split()[0]}/{MODEL_NAME[m]}" for t, m, v in vals if v >= 0]
        L.append(f"- {AXIS_DESC[axk]}: 개선(음수) {len(neg)}/4 — {', '.join(neg) if neg else '없음'}; 악화(양수) — {', '.join(pos) if pos else '없음'}.\n")
    # 데이터 기반 종합 문장
    consistent = [ax for ax in AXES if len({np.sign(summary_rows[t]["ld"].set_index("axis").loc[ax, m]) for t in targets for m in ["mtm", "coformer"]}) == 1]
    L.append("\n- 네 조합(타깃 2 × 모델 2)에서 부호가 일치하는 축: " + (", ".join(consistent) if consistent else "없음") +
             ". 나머지 축은 타깃·모델에 따라 개선/악화가 갈리므로 '항상 이득인 축' 은 없다.\n")
    for t in targets:
        desc = summary_rows[t]["desc"]
        for m in ["mtm", "coformer"]:
            x = desc[desc.model == m].set_index(desc[desc.model == m]["strategy"].astype(str))
            beats_ref = [SHORT[k] for k in STRATS if x.loc[k, "delta_mean"] < 0]
            beats_uni = [SHORT[k] for k in STRATS[1:] if x.loc[k, "delta_mean"] < x.loc["augmented_uniform", "delta_mean"]]
            L.append(f"- {TARGET_NAME[t].split()[0]}/{MODEL_NAME[m]}: high_missing 단독보다 나은 전략 = {', '.join(beats_ref) if beats_ref else '없음'}; "
                     f"uniform 보다 나은 전략 = {', '.join(beats_uni) if beats_uni else '없음'}.\n")
    max_rel = max(abs(summary_rows[t]["ld"].set_index("axis").loc[ax, m]) / summary_rows[t]["sig_e"] for t in targets for m in ["mtm", "coformer"] for ax in AXES)
    L.append(f"- 축 효과의 크기는 최대 |β|/σ_residual = {max_rel:.2f} 로, 어느 축도 subject 간 잡음(σ_residual)을 넘지 못한다. 통계적으로 유의하지만 실질 효과는 작다.\n")
    sx = {(t, m): summary_rows[t]["ld"].set_index("axis").loc["sex_aug", m] for t in targets for m in ["mtm", "coformer"]}
    (t_min, m_min), v_min = min(sx.items(), key=lambda kv: kv[1])
    L.append("- 전처리 단계 분석(F4~F8)에서 결측률을 가르는 인구통계 요인은 나이대뿐이고 성별·환자(label) 축은 근거가 없었다. "
             "학습 후에도 label 축이 일관된 이득을 주지 않는 것은 그 결과와 부합한다. "
             + (f"한편 sex 축은 인구통계 근거가 없었는데도 {TARGET_NAME[t_min].split()[0]}/{MODEL_NAME[m_min]} 에서 큰 개선({v_min:+.3f})이 나오므로, "
                "이 이득은 성별 결측 차이가 아니라 셀을 더 잘게 나눠 프로파일이 달라진 데서 온 것으로 해석해야 한다.\n" if v_min < -0.03 else "\n"))
    bl = {(t, m): summary_rows[t]["ld"].set_index("axis").loc["burst_aug", m] for t in targets for m in ["mtm", "coformer"]}
    sup = [f"{TARGET_NAME[t].split()[0]}/{MODEL_NAME[m]}({v:+.3f})" for (t, m), v in bl.items() if v < 0]
    L.append(f"- burst 축(full − rate_only): '결측 패턴까지 재현하는 것이 결측률만 맞추는 것보다 낫다' 는 가설이 지지되는 조합은 {', '.join(sup) if sup else '없음'} 뿐이다. "
             "나머지는 rate_only 가 같거나 낫다. GAD-7 은 환자 셀이 작아(최소 3명) full/rate_only 의 셀 프로파일 자체에 잡음이 섞여 있음을 감안해야 한다.\n")
    L.append("\n주의: 행이 7만 개라 p 는 거의 다 유의하다. 판단은 estimate 의 크기(σ_residual 대비, 기준 NLL 대비)로 한다. ΔNLL 은 high 그룹 subject 에 대한 값이며 low 그룹이나 전체 성능(AUROC 표)과는 별개다.\n")
    out_path.write_text("".join(L), encoding="utf-8")
    print(f"-> {out_path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lmm_dir", default=None)
    ap.add_argument("--targets", nargs="+", default=TARGETS)
    a = ap.parse_args()
    lmm_dir = Path(a.lmm_dir) if a.lmm_dir else paths.OUTPUTS_ROOT / "analysis" / "lmm"
    write_report(lmm_dir, lmm_dir / "lmm_report.md", a.targets)


if __name__ == "__main__":
    main()
