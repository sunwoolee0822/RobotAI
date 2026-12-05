"""
pre_verify_missrate_group.py
========================
`pre_missing_rate.subject_missrate_group()`(작업 0821 C — LMM 입력의 high/low 필터에 씀)가
`grouping.split_low_high()`가 학습 데이터 자체를 나눌 때 쓴 low/high 분류
(DATA_ROOT/mtm/{target}/group_membership.json)와 subject 단위로 일치하는지 진단한다
(교수님 확인 요청, 0821).

구현 이력 (0821):
  1차: pre_missing_rate.py 자체(accumulate()/win_miss, raw slot 단위 — 저빈도 feature도 주기
      보정 없이 슬롯 단위로만 셈) -> 2789명 중 148명(5.3%) 불일치.
  2차: grouping.compute_sample_missrate 기반으로 바꾸되 소스를 CoFormer packed baseline
      (packed->dense 재구성 경유)에 둠 -> 162명(5.8%)으로 오히려 더 벌어짐. 즉 결측률
      정의 차이가 아니라 packed<->dense 왕복 자체가 값을 바꾼다는 뜻이었다.
  3차(현재): 재구성을 거치지 않고 group_membership.json을 만든 바로 그 MTM baseline
      dense npz에서 grouping.compute_sample_missrate로 직접 계산 -> grouping.
      split_low_high와 완전히 같은 코드가 완전히 같은 데이터에 돌아 diff=0이 수학적으로
      보장됨. 이 스크립트는 그걸 실제로 재확인하는 회귀 가드다(diff!=0이면 어딘가 코드가
      틀렸다는 뜻).

사용법:
  python -m src.analysis.pre_verify_missrate_group --target phq9
"""
import json
from pathlib import Path

from .. import paths
from .pre_missing_rate import subject_missrate_group


def compare_group_to_membership(target, group_source=None, membership_path=None):
    """반환: dict(n_total, n_matched, n_mismatch, n_not_in_membership, mismatches=[...])."""
    if target not in {"phq9", "gad7"}:
        raise ValueError(f"unsupported target: {target!r}")
    group_source = Path(group_source) if group_source else (
        paths.DATA_ROOT / "mtm" / target / "datasets" / "baseline")
    membership_path = Path(membership_path) if membership_path else (
        paths.DATA_ROOT / "mtm" / target / "group_membership.json")

    print(f"[*] group source (pre_missing_rate.subject_missrate_group): {group_source}")
    print(f"[*] membership source (grouping.split_low_high): {membership_path}")
    group_df = subject_missrate_group(group_source, target)
    membership = json.loads(membership_path.read_text())
    low_set = set(map(str, membership["low_subjects"]))
    high_set = set(map(str, membership["high_subjects"]))
    print(f"  membership: low={len(low_set)}  high={len(high_set)}  "
          f"median_score={membership.get('median_score')}")
    print(f"  group: low={(group_df['missrate_group'] == 'low').sum()}  "
          f"high={(group_df['missrate_group'] == 'high').sum()}  n_subjects={len(group_df)}")

    mismatches = []
    for sid, row in group_df.iterrows():
        if sid in low_set:
            expected = "low"
        elif sid in high_set:
            expected = "high"
        else:
            mismatches.append({"subject_id": sid, "group": row["missrate_group"],
                               "membership": None, "kind": "not_in_membership"})
            continue
        if expected != row["missrate_group"]:
            mismatches.append({"subject_id": sid, "group": row["missrate_group"],
                               "membership": expected, "kind": "group_disagrees"})

    n_total = len(group_df)
    n_mismatch = len(mismatches)
    n_not_covered = sum(1 for m in mismatches if m["kind"] == "not_in_membership")
    print(f"\n[*] 비교 결과: {n_total - n_mismatch}/{n_total} 일치, {n_mismatch}개 불일치 "
          f"(그중 membership에 아예 없음: {n_not_covered}개)")
    if mismatches:
        print("  불일치 예시 (최대 20개):")
        for m in mismatches[:20]:
            print(f"    subject_id={m['subject_id']!r}  group={m['group']!r}  "
                  f"membership={m['membership']!r}  ({m['kind']})")
    else:
        print("  diff=0 — 두 소스가 완전히 일치함, group를 그대로 신뢰해도 됨.")

    return {"n_total": n_total, "n_matched": n_total - n_mismatch, "n_mismatch": n_mismatch,
            "n_not_in_membership": n_not_covered, "mismatches": mismatches}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--target", choices=["phq9", "gad7"], required=True)
    ap.add_argument("--group_source", type=str, default=None,
                    help="기본값: DATA_ROOT/mtm/{target}/datasets/baseline")
    ap.add_argument("--membership_path", type=str, default=None,
                    help="기본값: DATA_ROOT/mtm/{target}/group_membership.json")
    args = ap.parse_args()
    compare_group_to_membership(args.target, group_source=args.group_source,
                               membership_path=args.membership_path)
