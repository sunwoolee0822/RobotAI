"""
step0_gps_wide.py
=================
GPS 원본(data/wearable/전체대상자_GPS데이터(25~26)/*.csv, 한 행 = 한 사람의 15분 샘플)을
wearable export와 같은 wide 표(시각 × loginId)로 바꿔 step1이 센서 하나로 읽게 한다.

Run as: `python -m src.preprocess.step0_gps_wide` from repo root

처리 규칙 (outputs/analysis/gps_inventory/notes.md 근거)
  1. (memberSeqNo, regDt) 중복 제거 — 파일 내부 완전 중복 + 월별/탈퇴 파일 양쪽에 있는 1명 + 월말 자정 행
  2. 2026-08-29 이후는 업로드 지연으로 미완성 → 제외(결측 취급)
  3. loginId × 시(hour) 로 distance(m) 합산 → 시간당 이동거리. 샘플이 없는 시간은 빈칸(결측)
     잡음 문턱은 두지 않는다: 새벽 샘플 중앙값 1m, 95% 22m 로 시간 합에 6% 영향뿐 (2026-10-28 확인)
  한반도 밖 좌표는 **빼지 않는다** (사용자 지시 2026-10-28: 실제 해외 체류일 수 있음). 통계만 로그에 남긴다.
  좌표 점프(오측정)는 시간당 150 km 를 넘는 값을 step1 HARD_CUT 이 결측으로 바꾸는 것으로 처리한다.

출력
  data/wearable/data_gps/전체대상자_GPS시간거리.csv   첫 컬럼 "-" = "YYYY-MM-DD HH:00", 나머지 loginId
  data/wearable/data_gps/gps_wide_log.json
step1 SENSOR_MAP 의 "GPS시간거리" -> ("gps_distance", "minute") 로 읽히고, step2 가 시간별 mean(=그 값) 채널로 만든다.
"""
import glob
import json
import os
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

from ..paths import DATA_ROOT

WEAR_DIR = DATA_ROOT / "wearable"
OUT_DIR = WEAR_DIR / "data_gps"
OUT_CSV = OUT_DIR / "전체대상자_GPS시간거리.csv"
BBOX = {"lat": (33.0, 38.7), "lon": (124.5, 131.9)}  # 한반도(제주·울릉 포함)
CUTOFF = pd.Timestamp("2026-08-29")  # 이 시각 이후 제외
USECOLS = ["memberSeqNo", "loginId", "regDt", "latitude", "longitude", "distance"]


def _load_one(path):
    df = pd.read_csv(path, usecols=USECOLS)
    n0 = len(df)
    df["regDt"] = pd.to_datetime(df["regDt"], errors="coerce")
    df = df.dropna(subset=["regDt"])
    df = df.drop_duplicates(["memberSeqNo", "regDt"])
    n_dup = n0 - len(df)
    n_cut = int((df["regDt"] >= CUTOFF).sum())
    df = df[df["regDt"] < CUTOFF]
    df["loginId"] = df["loginId"].astype(str).str.strip()
    # 한반도 밖 플래그 (제외하지 않음, 통계용)
    df["abroad"] = ~(df["latitude"].between(*BBOX["lat"]) & df["longitude"].between(*BBOX["lon"]))
    n_bbox = int(df["abroad"].sum())
    out = df[["memberSeqNo", "loginId", "regDt", "distance", "abroad"]].reset_index(drop=True)
    return os.path.basename(path), n0, n_dup, n_bbox, n_cut, out


def main():
    gps_dir = glob.glob(str(WEAR_DIR / "*GPS*"))[0]  # 디렉토리명이 NFD 라 glob 으로 잡는다
    files = sorted(glob.glob(os.path.join(gps_dir, "*.csv")))
    print(f"GPS csv {len(files)}개 읽는 중...", flush=True)
    with Pool(min(len(files), max(1, os.cpu_count() // 2))) as pool:
        res = pool.map(_load_one, files)
    log = {"run": f"{datetime.now():%Y-%m-%d %H:%M}", "files": []}
    parts = []
    for name, n0, n_dup, n_bbox, n_cut, out in res:
        log["files"].append({"file": name, "rows": n0, "dup_removed": n_dup, "abroad_flagged_kept": n_bbox, "cutoff_removed": n_cut, "kept": len(out)})
        parts.append(out)
    df = pd.concat(parts, ignore_index=True)
    del parts, res
    n_before = len(df)
    df = df.drop_duplicates(["memberSeqNo", "regDt"])  # 파일 간 중복(33791, 월말 자정)
    log["cross_file_dup_removed"] = n_before - len(df)
    log["samples_kept"] = len(df)
    log["members"] = int(df["loginId"].nunique())
    print(f"샘플 {len(df):,}행 / {log['members']}명 (파일 간 중복 {log['cross_file_dup_removed']:,} 제거)", flush=True)

    # 한반도 밖 좌표 통계 (제외하지 않음): 하루 샘플의 과반이 밖이면 실제 해외 체류일, 아니면 산발 오측정
    ab = df.groupby(["loginId", df["regDt"].dt.normalize()])["abroad"].agg(["sum", "size"])
    ab_days = ab[ab["sum"] > 0]
    stay = ab_days[ab_days["sum"] / ab_days["size"] > 0.5]
    log["abroad"] = {
        "samples": int(df["abroad"].sum()), "members_any": int(df.loc[df["abroad"], "loginId"].nunique()),
        "person_days_any": int(len(ab_days)), "person_days_majority_abroad": int(len(stay)),
        "members_with_majority_day": int(stay.reset_index()["loginId"].nunique()),
        "samples_in_majority_days": int(stay["sum"].sum()),
    }
    print(f"한반도 밖 샘플 {log['abroad']['samples']:,} ({log['abroad']['members_any']}명) — 과반 해외인 사람-일 "
          f"{log['abroad']['person_days_majority_abroad']:,}일/{log['abroad']['members_with_majority_day']}명 (실제 체류로 보임), "
          f"그 안의 샘플 {log['abroad']['samples_in_majority_days']:,}", flush=True)

    df["hour"] = df["regDt"].dt.floor("h")
    hourly = df.groupby(["hour", "loginId"])["distance"].sum()
    wide = hourly.unstack("loginId")
    wide.index = wide.index.strftime("%Y-%m-%d %H:00")
    wide.index.name = "-"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wide.to_csv(OUT_CSV, float_format="%.1f")
    log["wide_shape"] = list(wide.shape)
    log["hour_range"] = [wide.index[0], wide.index[-1]]
    nn = wide.notna()
    log["hours_with_value_per_member_median"] = float(nn.sum(axis=0).median())
    log["hourly_distance_m_quantiles"] = {str(q): float(v) for q, v in hourly.quantile([.5, .9, .99, .999]).items()}
    log["hourly_distance_max_m"] = float(hourly.max())
    json.dump(log, open(OUT_DIR / "gps_wide_log.json", "w"), ensure_ascii=False, indent=2)
    print(f"저장 {OUT_CSV}  {wide.shape[0]}시간 x {wide.shape[1]}명, {log['hour_range']}", flush=True)
    print(f"시간당 거리 분위(m): {log['hourly_distance_m_quantiles']}, 최대 {log['hourly_distance_max_m']:.0f}", flush=True)


if __name__ == "__main__":
    main()
