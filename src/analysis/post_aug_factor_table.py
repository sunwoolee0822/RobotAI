"""
post_aug_factor_table.py
========================
증강 셀 축(age / sex / patient) 2^3 큐브 기준 성능 정리표. 공통 canonical test pool 위
fp32 재추론 값(post_missrate_group_performance) 만 쓴다.

본문 표 (aug_factor_table.md / .tex) — 결측률 그룹별:
    행 = 참조 3개: high_missing(기준), low_missing, full data (high+low)
         | 증강 arm 7개: augmented_{age, sex, patient, age_sex, age_patient, sex_patient,
           age_sex_patient(=csv 의 augmented_full)}
    열 = 타깃 x 지표(Accuracy / F1 / AUROC / AUPRC) x 구간(low → high)
    표 = 모델별 1개
Appendix 표 (aug_factor_table_appendix.md / .tex) — 전체 test pool(구간 미분할):
    행 동일, 열 = 타깃 x 지표

칸 = seed 평균 ± 표본표준편차(ddof=1, n=3), 백분율. 볼드 = 증강 arm 7개 안에서 열별 최고값.

참조 행:
    high_missing         — high 그룹만으로 학습. 논문의 비교 기준(교수님 지시).
    low_missing          — low 그룹만으로 학습. 증강 arm 들의 학습 모집단.
    full data (high+low) — 전체 데이터 학습, 증강 없음 (csv 의 baseline).

기존 post_missrate_group_table.py 는 중첩 사다리(uniform → age → age_sex → full → rate_only)
관점이고, 이 파일은 off-ladder arm 4개(sex, patient, age_patient, sex_patient)를 합쳐
세 축의 모든 조합을 한 표에 놓는다. uniform / rate_only 는 축 조합이 아니라 뺀다.

입력:  outputs/analysis/missrate_group_performance/missrate_group_performance_seed_level_all.csv
출력:  같은 폴더에
        aug_factor_table.md / .tex            본문 표 (low/high)
        aug_factor_table_appendix.md / .tex   Appendix 표 (전체 pool)
        aug_factor_table_long.csv             long: model,target,condition,group(all/low/high),metric,mean,std,...

사용:
    python -m src.analysis.post_aug_factor_table
    python -m src.analysis.post_aug_factor_table --models coformer
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .post_missrate_group_table import (DEFAULT_DIR, METRICS, MODEL_NAME, TARGET_NAME, TARGETS,
                                        load_seed_level)

GROUPS = ["low", "high"]                 # 본문 표 구간 순서
ALL_GROUP = "all"                        # Appendix 표
REF_ROWS = ["high_missing", "low_missing", "baseline"]
# (csv 조건, age, sex, patient) — 주효과 → 2원 → 3원 순.
AUG_ROWS = [
    ("augmented_age", 1, 0, 0),
    ("augmented_sex", 0, 1, 0),
    ("augmented_patient", 0, 0, 1),
    ("augmented_age_sex", 1, 1, 0),
    ("augmented_age_patient", 1, 0, 1),
    ("augmented_sex_patient", 0, 1, 1),
    ("augmented_full", 1, 1, 1),
]
AUG_NAMES = [c for c, *_ in AUG_ROWS]
AXES = {c: (a, s, p) for c, a, s, p in AUG_ROWS}
PAPER_NAME = {
    "high_missing": "high_missing",
    "low_missing": "low_missing",
    "baseline": "full data (high+low)",
    "augmented_age": "augmented_age",
    "augmented_sex": "augmented_sex",
    "augmented_patient": "augmented_patient",
    "augmented_age_sex": "augmented_age_sex",
    "augmented_age_patient": "augmented_age_patient",
    "augmented_sex_patient": "augmented_sex_patient",
    "augmented_full": "augmented_age_sex_patient",
}


# =====================================================================
# 집계
# =====================================================================

def long_table(df: pd.DataFrame, conditions, groups) -> pd.DataFrame:
    d = df[df["missrate_group"].isin(groups) & df["condition"].isin(conditions)]
    rows = []
    for (m, t, c, g), sub in d.groupby(["model", "target", "condition", "missrate_group"]):
        a, s, p = AXES.get(c, (np.nan, np.nan, np.nan))
        for col, label in METRICS:
            rows.append(dict(model=m, target=t, condition=c, age=a, sex=s, patient=p, group=g,
                             metric=label,
                             mean=100 * sub[col].mean(),
                             std=100 * sub[col].std(ddof=1) if len(sub) > 1 else np.nan,
                             n_seeds=len(sub),
                             n_windows=int(sub["n_windows"].iloc[0]),
                             n_subjects=int(sub["n_subjects"].iloc[0])))
    return pd.DataFrame(rows)


def _matrix(long: pd.DataFrame, model: str, rows, cols):
    """cols = [(target, metric_label, group), ...] -> (mean, std) 행렬."""
    s = long[long.model == model].set_index(["condition", "target", "metric", "group"])
    mean = pd.DataFrame(index=rows, columns=range(len(cols)), dtype=float)
    std = mean.copy()
    for c in rows:
        for j, key in enumerate(cols):
            if (c, *key) in s.index:
                mean.loc[c, j] = s.loc[(c, *key), "mean"]
                std.loc[c, j] = s.loc[(c, *key), "std"]
    return mean, std


def _best(mean: pd.DataFrame, bold_rows) -> dict:
    sub = mean.loc[[r for r in bold_rows if r in mean.index]]
    return {j: sub[j].astype(float).idxmax() for j in mean.columns if sub[j].notna().any()}



def _n_note(long: pd.DataFrame, model: str, groups) -> str:
    g = long[long.model == model]
    parts = []
    for grp in groups:
        r = g[g.group == grp]
        if len(r):
            r = r.iloc[0]
            parts.append(f"{grp}: {r.n_windows:,} windows / {r.n_subjects:,} subjects")
    return "; ".join(parts)


def _flag(v, md=True):
    if v == "":
        return ""
    if md:
        return "●" if v == 1 else "·"
    return "$\\bullet$" if v == 1 else "$\\cdot$"


# =====================================================================
# 출력
# =====================================================================

def _cols(targets, groups):
    return [(t, lab, g) for t in targets for _, lab in METRICS for g in groups]


def to_markdown(long, models, rows, targets, groups, title, note) -> str:
    cols = _cols(targets, groups)
    split = len(groups) > 1
    L = [f"# {title}", "", note, ""]
    for model in models:
        mean, std = _matrix(long, model, rows, cols)
        best = _best(mean, AUG_NAMES)
        L += [f"## {MODEL_NAME.get(model, model)} ({_n_note(long, model, groups)})", ""]
        head = ["condition", "age", "sex", "patient"] + [
            f"{TARGET_NAME[t]} {lab}" + (f" ({g})" if split else "") for t, lab, g in cols]
        L.append("| " + " | ".join(head) + " |")
        L.append("|" + "|".join(["---", ":-:", ":-:", ":-:"] + ["---:"] * len(cols)) + "|")
        for c in rows:
            if c == AUG_NAMES[0]:
                L.append("| *augmentation* |" + " |" * (len(cols) + 3))
            a, s, p = AXES.get(c, ("", "", ""))
            cells = [PAPER_NAME[c], _flag(a), _flag(s), _flag(p)]
            for j in mean.columns:
                m, sd = mean.loc[c, j], std.loc[c, j]
                if pd.isna(m):
                    cells.append("–")
                    continue
                txt = f"{m:.2f}" + ("" if pd.isna(sd) else f"±{sd:.2f}")
                cells.append(f"**{txt}**" if best.get(j) == c else txt)
            L.append("| " + " | ".join(cells) + " |")
        L.append("")
    return "\n".join(L)


def to_latex(long, models, rows, targets, groups, label_suffix, caption_body) -> str:
    cols = _cols(targets, groups)
    n_metric, n_group = len(METRICS), len(groups)
    per_target = n_metric * n_group
    ncol = len(targets) * per_target
    lead = 4                                     # condition + age/sex/patient 열
    out = ["% 자동 생성: python -m src.analysis.post_aug_factor_table",
           "% 필요 패키지: booktabs, graphicx (\\resizebox)"]
    for model in models:
        mean, std = _matrix(long, model, rows, cols)
        best = _best(mean, AUG_NAMES)
        out += ["", "\\begin{table*}[t]", "\\centering",
                f"\\caption{{{MODEL_NAME.get(model, model)} {caption_body} "
                f"Values are percentages, mean over 3 seeds with the sample standard deviation below. "
                f"Columns age / sex / patient mark the axes used to define augmentation cells. "
                f"Bold marks the best value among the seven augmentation arms within each column. "
                f"{_n_note(long, model, groups)}. All conditions are scored on the same canonical test pool.}}",
                f"\\label{{tab:aug_factor_{model}{label_suffix}}}",
                "\\resizebox{\\textwidth}{!}{%",
                f"\\begin{{tabular}}{{lccc*{{{ncol}}}{{c}}}}", "\\toprule"]
        # 1행: 타깃
        line = "\\textbf{Condition} & age & sex & patient"
        for t in targets:
            line += f" & \\multicolumn{{{per_target}}}{{c}}{{\\textbf{{{TARGET_NAME[t]}}}}}"
        out.append(line + " \\\\")
        out.append(" ".join(f"\\cmidrule(lr){{{lead + 1 + i * per_target}-{lead + (i + 1) * per_target}}}"
                            for i in range(len(targets))))
        # 2행: 지표
        line = " & & &"
        for _t in targets:
            for _, lab in METRICS:
                line += (f" & \\multicolumn{{{n_group}}}{{c}}{{{lab}}}" if n_group > 1 else f" & {lab}")
        out.append(line + " \\\\")
        if n_group > 1:
            out.append(" ".join(f"\\cmidrule(lr){{{lead + 1 + i * n_group}-{lead + (i + 1) * n_group}}}"
                                for i in range(len(targets) * n_metric)))
            # 3행: 구간
            out.append(" & & &" + "".join(f" & {g}" for _ in range(len(targets) * n_metric) for g in groups)
                       + " \\\\")
        out.append("\\midrule")
        for c in rows:
            if c == AUG_NAMES[0]:
                out.append("\\midrule")
            a, s, p = AXES.get(c, ("", "", ""))
            cells = [PAPER_NAME[c].replace("_", "\\_"), _flag(a, False), _flag(s, False), _flag(p, False)]
            for j in mean.columns:
                m, sd = mean.loc[c, j], std.loc[c, j]
                if pd.isna(m):
                    cells.append("--")
                    continue
                head = f"\\textbf{{{m:.2f}}}" if best.get(j) == c else f"{m:.2f}"
                cells.append(head if pd.isna(sd)
                             else f"\\shortstack{{{head} \\\\ {{\\scriptsize $\\pm${sd:.2f}}}}}")
            out.append(" & ".join(cells) + " \\\\")
        out += ["\\bottomrule", "\\end{tabular}", "}", "\\end{table*}"]
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["mtm", "coformer"])
    ap.add_argument("--targets", nargs="+", default=TARGETS)
    ap.add_argument("--in_dir", default=None)
    ap.add_argument("--out_prefix", default="aug_factor_table")
    a = ap.parse_args()

    in_dir = Path(a.in_dir) if a.in_dir else DEFAULT_DIR
    df = load_seed_level(a.models, in_dir)
    df = df[df["target"].isin(a.targets)]

    rows = REF_ROWS + AUG_NAMES
    long = long_table(df, rows, GROUPS + [ALL_GROUP])
    have = set(long.condition.unique())
    missing = [c for c in rows if c not in have]
    if missing:
        print(f"[!] seed-level csv 에 없는 조건 (표에서 – 로 표시): {missing}")
    short = long[long["n_seeds"] < 3]
    if len(short):
        print(f"[!] seed 3개 미만 셀 {short[['model','target','condition','group']].drop_duplicates().shape[0]}개")

    long.to_csv(in_dir / f"{a.out_prefix}_long.csv", index=False)

    common = ("값은 백분율, seed 평균 ± 표본표준편차(ddof=1, n=3). 볼드 = 증강 arm 7개 안에서 열별 최고값. "
              "age/sex/patient 열 = 증강 셀 정의에 쓴 축(● 사용, · 미사용). "
              "참조 행: `high_missing` = high 그룹만 학습(비교 기준), `low_missing` = low 그룹만 학습(증강 arm 의 학습 모집단), "
              "`full data (high+low)` = 전체 데이터 학습(증강 없음). 모든 조건이 동일한 canonical test pool 로 채점됨. "
              "MTM 은 canonical pool 이 period-fill 본(O), CoFormer 는 원본(X)이라 두 모델의 n 이 다르다.")
    # 본문: low/high
    md = to_markdown(long, a.models, rows, a.targets, GROUPS,
                     "증강 축(age / sex / patient) 2^3 큐브 — 결측률 구간별 성능 (canonical pool, fp32 재추론)",
                     common + " 구간 순서는 low → high.")
    tex = to_latex(long, a.models, rows, a.targets, GROUPS, "",
                   "performance by missing-rate group and augmentation cell axes (age / sex / patient).")
    (in_dir / f"{a.out_prefix}.md").write_text(md, encoding="utf-8")
    (in_dir / f"{a.out_prefix}.tex").write_text(tex, encoding="utf-8")
    # Appendix: 전체 pool
    md = to_markdown(long, a.models, rows, a.targets, [ALL_GROUP],
                     "증강 축(age / sex / patient) 2^3 큐브 — 전체 test pool 성능 (canonical pool, fp32 재추론)",
                     common + " 구간을 나누지 않은 전체 test pool 값 (Appendix).")
    tex = to_latex(long, a.models, rows, a.targets, [ALL_GROUP], "_all",
                   "performance on the whole canonical test pool by augmentation cell axes (age / sex / patient).")
    (in_dir / f"{a.out_prefix}_appendix.md").write_text(md, encoding="utf-8")
    (in_dir / f"{a.out_prefix}_appendix.tex").write_text(tex, encoding="utf-8")
    print(f"[*] saved -> {in_dir / a.out_prefix}{{.md,.tex,_appendix.md,_appendix.tex,_long.csv}}")


if __name__ == "__main__":
    main()
