"""
post_missrate_group_table.py
=============
missrate_group_performance 가 남긴 seed-level csv 를 논문용 결과표로 정리한다 (0904 미팅 사양).

    모델별 표 1개 (PHQ-9 · GAD-7 을 열로 합침) -> 총 2개
    행 = 조건: low_missing, high_missing | augmented_{uniform, age, age_sex, age_sex_patient, rate_only}
    열 = 타깃 x 지표 x 구간, 구간 순서는 항상 low -> high
    칸 = seed 평균(큰 글씨) / ±표본표준편차(작은 글씨, ddof=1)
    볼드 = 증강 조건 5개 안에서 열별 최고값

조건 이름: CSV 의 augmented_full 은 셀 정의가 Sex x AgeGroup x 환자여부라
(build.py ABLATIONS) 논문 표에서 augmented_age_sex_patient 로 표기한다.
CSV 의 baseline 은 high+low 전체를 쓴 조건이라 "full data (high+low)" 로 개명하고
본문 표에서는 빼서 Appendix 표에만 넣는다.

입력:  outputs/analysis/missrate_group_performance/missrate_group_performance_seed_level_{model}.csv
        (columns: model,target,seed,canonical_pool,condition,missrate_group,n_windows,n_subjects,accuracy,f1,auroc,auprc)
출력:  missrate_group_table.md / .tex          본문 표 (모델별 1개)
       missrate_group_table_appendix.md / .tex  Appendix 표 (full data 행 포함)
       missrate_group_table_long.csv            long: model,target,condition,group,metric,mean,std,n_seeds

주의: 여기 수치는 canonical pool(baseline test) 위 fp32 재추론 값이라, 학습 때 trainer.test()가 남긴
      metrics_summary_*.csv(저정밀 eval)와 섞어 쓰면 안 된다.

사용:
    python -m src.analysis.post_missrate_group_table
    python -m src.analysis.post_missrate_group_table --models mtm
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .. import paths

# (csv 컬럼, 표 헤더). Accuracy 는 풀네임, AUROC/AUPRC 는 약어 유지 (Acc 금지).
METRICS = [("accuracy", "Accuracy"), ("f1", "F1"), ("auroc", "AUROC"), ("auprc", "AUPRC")]
GROUPS = ["low", "high"]                      # 항상 low -> high
TARGETS = ["phq9", "gad7"]
TARGET_NAME = {"phq9": "PHQ-9", "gad7": "GAD-7"}
MODEL_NAME = {"mtm": "MTM", "coformer": "CoFormer"}

# CSV 조건 -> 논문 표기. 순서가 곧 표의 행 순서다.
BASE_ROWS = ["low_missing", "high_missing"]
AUG_ROWS = ["augmented_uniform", "augmented_age", "augmented_age_sex",
            "augmented_full", "augmented_rate_only"]
APPENDIX_ONLY = ["baseline"]
PAPER_NAME = {
    "baseline": "full data (high+low)",
    "low_missing": "low\\_missing",
    "high_missing": "high\\_missing",
    "augmented_uniform": "augmented\\_uniform",
    "augmented_age": "augmented\\_age",
    "augmented_age_sex": "augmented\\_age\\_sex",
    "augmented_full": "augmented\\_age\\_sex\\_patient",
    "augmented_rate_only": "augmented\\_rate\\_only",
}
DEFAULT_DIR = paths.OUTPUTS_ROOT / "analysis" / "missrate_group_performance"


def _plain(name: str) -> str:
    return PAPER_NAME[name].replace("\\_", "_")


# =====================================================================
# 로드 / 집계
# =====================================================================

def load_seed_level(models, in_dir: Path) -> pd.DataFrame:
    parts = []
    all_path = in_dir / "missrate_group_performance_seed_level_all.csv"
    all_df = pd.read_csv(all_path) if all_path.exists() and all_path.stat().st_size > 0 else None
    for m in models:
        p = in_dir / f"missrate_group_performance_seed_level_{m}.csv"
        if p.exists() and p.stat().st_size > 0:
            parts.append(pd.read_csv(p))
        elif all_df is not None and (all_df["model"] == m).any():
            parts.append(all_df[all_df["model"] == m])
        else:
            print(f"[!] 없음/빈 파일: {p} (합본 {all_path.name} 에도 {m} 없음)")
    if not parts:
        raise SystemExit("[!] 읽을 seed-level csv 가 없음")
    df = pd.concat(parts, ignore_index=True)
    return df.drop_duplicates(
        subset=["model", "target", "condition", "seed", "missrate_group"], keep="last")


def long_table(df: pd.DataFrame, conditions) -> pd.DataFrame:
    """seed 축을 mean/std 로 접는다. 값은 백분율(연구실 표 관례)."""
    d = df[df["missrate_group"].isin(GROUPS) & df["condition"].isin(conditions)]
    rows = []
    for (m, t, c, b), g in d.groupby(["model", "target", "condition", "missrate_group"]):
        for col, label in METRICS:
            rows.append(dict(model=m, target=t, condition=c, group=b, metric=label,
                             mean=100 * g[col].mean(),
                             std=100 * g[col].std(ddof=1) if len(g) > 1 else np.nan,
                             n_seeds=len(g),
                             n_windows=int(g["n_windows"].iloc[0]),
                             n_subjects=int(g["n_subjects"].iloc[0])))
    return pd.DataFrame(rows)


def _matrix(long: pd.DataFrame, model: str, rows: list[str], targets: list[str]):
    """(condition x column) 의 mean/std 행렬. column = (target, metric, group)."""
    cols = [(t, lab, b) for t in targets for _, lab in METRICS for b in GROUPS]
    s = long[long.model == model].set_index(["condition", "target", "metric", "group"])
    mean = pd.DataFrame(index=rows, columns=pd.MultiIndex.from_tuples(cols), dtype=float)
    std = mean.copy()
    for c in rows:
        for key in cols:
            t, lab, b = key
            if (c, t, lab, b) in s.index:
                mean.loc[c, key] = s.loc[(c, t, lab, b), "mean"]
                std.loc[c, key] = s.loc[(c, t, lab, b), "std"]
    return mean, std, cols


def _best_mask(mean: pd.DataFrame, bold_rows: list[str]) -> pd.DataFrame:
    """증강 조건 그룹 안에서만 열별 최고값을 표시한다."""
    mask = pd.DataFrame(False, index=mean.index, columns=mean.columns)
    sub = mean.loc[[r for r in bold_rows if r in mean.index]]
    if not len(sub):
        return mask
    for col in mean.columns:
        v = sub[col].astype(float)
        if v.notna().any():
            mask.loc[v.idxmax(), col] = True
    return mask


# =====================================================================
# 출력
# =====================================================================

def to_markdown(long, models, rows, aug_rows, targets, note) -> str:
    L = ["# 결측률 구간별 성능 (canonical pool = baseline test, fp32 재추론)", "", note, ""]
    for model in models:
        mean, std, cols = _matrix(long, model, rows, targets)
        bold = _best_mask(mean, aug_rows)
        L.append(f"## {MODEL_NAME.get(model, model)}")
        L.append("")
        head = ["condition"] + [f"{TARGET_NAME[t]} {lab} ({b})" for t, lab, b in cols]
        L.append("| " + " | ".join(head) + " |")
        L.append("|" + "|".join(["---"] + ["---:"] * len(cols)) + "|")
        for c in rows:
            if c == aug_rows[0]:
                L.append("| *augmentation* |" + " |" * len(cols))
            cells = [_plain(c)]
            for col in cols:
                m, sd = mean.loc[c, col], std.loc[c, col]
                if pd.isna(m):
                    cells.append("–")
                    continue
                txt = f"{m:.2f}" + ("" if pd.isna(sd) else f"±{sd:.2f}")
                cells.append(f"**{txt}**" if bold.loc[c, col] else txt)
            L.append("| " + " | ".join(cells) + " |")
        L.append("")
    return "\n".join(L)


def to_latex(long, models, rows, aug_rows, targets, caption_extra) -> str:
    """연구실 기존 표(post_analysis_table.tex) 관례를 따른다: booktabs + resizebox,
    값은 백분율, 최고값 \\textbf. 평균/표준편차는 \\shortstack 으로 두 줄."""
    n_metric, n_group = len(METRICS), len(GROUPS)
    per_target = n_metric * n_group
    ncol = len(targets) * per_target
    out = ["% 자동 생성: python -m src.analysis.post_missrate_group_table",
           "% 필요 패키지: booktabs, graphicx (\\resizebox)"]
    for model in models:
        mean, std, cols = _matrix(long, model, rows, targets)
        bold = _best_mask(mean, aug_rows)
        out += ["", "\\begin{table*}[t]", "\\centering",
                f"\\caption{{{MODEL_NAME.get(model, model)} performance by missing-rate group. "
                f"Values are percentages, shown as mean over 3 seeds with the sample standard "
                f"deviation below. Bold marks the best value among the augmentation conditions "
                f"within each column. {caption_extra}}}",
                f"\\label{{tab:missrate_group_{model}}}",
                "\\resizebox{\\textwidth}{!}{%",
                f"\\begin{{tabular}}{{l*{{{ncol}}}{{c}}}}", "\\toprule"]
        # 1행: 타깃
        line = "\\textbf{Condition}"
        for t in targets:
            line += f" & \\multicolumn{{{per_target}}}{{c}}{{\\textbf{{{TARGET_NAME[t]}}}}}"
        out.append(line + " \\\\")
        out.append(" ".join(
            f"\\cmidrule(lr){{{2 + i * per_target}-{1 + (i + 1) * per_target}}}"
            for i in range(len(targets))))
        # 2행: 지표
        line = ""
        for _t in targets:
            for _, lab in METRICS:
                line += f" & \\multicolumn{{{n_group}}}{{c}}{{{lab}}}"
        out.append(line + " \\\\")
        out.append(" ".join(
            f"\\cmidrule(lr){{{2 + i * n_group}-{1 + (i + 1) * n_group}}}"
            for i in range(len(targets) * n_metric)))
        # 3행: 구간
        out.append("".join(f" & {b}" for _ in range(len(targets) * n_metric) for b in GROUPS)
                   + " \\\\")
        out.append("\\midrule")
        for c in rows:
            if c == aug_rows[0]:
                out.append("\\midrule")
            cells = [PAPER_NAME[c]]
            for col in cols:
                m, sd = mean.loc[c, col], std.loc[c, col]
                if pd.isna(m):
                    cells.append("--")
                    continue
                head = f"\\textbf{{{m:.2f}}}" if bold.loc[c, col] else f"{m:.2f}"
                cells.append(head if pd.isna(sd)
                             else f"\\shortstack{{{head} \\\\ {{\\scriptsize $\\pm${sd:.2f}}}}}")
            out.append(" & ".join(cells) + " \\\\")
        out += ["\\bottomrule", "\\end{tabular}", "}", "\\end{table*}"]
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["mtm", "coformer"])
    ap.add_argument("--targets", nargs="+", default=TARGETS)
    ap.add_argument("--in_dir", default=None)
    ap.add_argument("--out_prefix", default="missrate_group_table")
    a = ap.parse_args()

    in_dir = Path(a.in_dir) if a.in_dir else DEFAULT_DIR
    df = load_seed_level(a.models, in_dir)
    df = df[df["target"].isin(a.targets)]

    main_rows = BASE_ROWS + AUG_ROWS
    app_rows = APPENDIX_ONLY + main_rows
    long = long_table(df, app_rows)
    long.to_csv(in_dir / f"{a.out_prefix}_long.csv", index=False)

    short = long[long["n_seeds"] < 3]
    if len(short):
        print(f"[!] seed 3개 미만 셀 "
              f"{short[['model','target','condition','group']].drop_duplicates().shape[0]}개")

    n = long.drop_duplicates(["group"]).set_index("group")
    note = ("값은 백분율. seed 평균 ± 표본표준편차(ddof=1, n=3). 구간 순서는 low → high. "
            "볼드 = 증강 조건 5개 안에서 열별 최고값. "
            f"n(windows/subjects) — low {n.loc['low','n_windows']:,}/{n.loc['low','n_subjects']:,}, "
            f"high {n.loc['high','n_windows']:,}/{n.loc['high','n_subjects']:,}. "
            "모든 조건이 동일한 canonical test pool 로 채점됨.")
    cap = (f"low: {n.loc['low','n_windows']:,} windows / {n.loc['low','n_subjects']:,} subjects; "
           f"high: {n.loc['high','n_windows']:,} / {n.loc['high','n_subjects']:,}. "
           "All conditions are scored on the same canonical test pool.")

    for tag, rows in (("", main_rows), ("_appendix", app_rows)):
        md = to_markdown(long, a.models, rows, AUG_ROWS, a.targets, note)
        tex = to_latex(long, a.models, rows, AUG_ROWS, a.targets, cap)
        (in_dir / f"{a.out_prefix}{tag}.md").write_text(md, encoding="utf-8")
        (in_dir / f"{a.out_prefix}{tag}.tex").write_text(tex, encoding="utf-8")
        print(f"[*] saved -> {in_dir / (a.out_prefix + tag)}.md / .tex")
        if tag == "":
            print("\n" + md)


if __name__ == "__main__":
    main()
