"""
pre_label_window_coverage.py
============================
설문 라벨(ID, Timestamp) 하나마다 step2와 같은 14일 윈도우(before: t-14..t-1, after: t+1..t+14)를
잡고, 그 안에 wearable 센서·EMA·GPS 관측이 하루라도 있는지 센다.
센서·GPS 둘 다 없는 윈도우는 빈 샘플이라 라벨로 못 쓴다 → keep 플래그로 걸러낼 목록을 만든다.

입력
  data/survey/전체대상자_천안설문_N회차_인코딩.csv      (ID, Timestamp, PHQ9_Score, GAD7_Score)
  data/wearable/data_*/전체대상자_*.csv                 (헤더=loginId, 첫 컬럼=날짜/분)
  outputs/analysis/gps_inventory/member_day_counts.csv.gz (memberSeqNo×날짜), member_summary.csv (loginId 매핑)
출력 outputs/analysis/label_window_coverage/
  survey_window_coverage.csv  설문 행별 before/after 윈도우 일수(sensor/ema/gps) + keep 플래그
  wearable_presence_days.csv.gz  loginId×날짜 (sensor/ema 관측 여부)
  summary.md, summary.json
"""
import glob
import json
import os
import re
import sys
import unicodedata
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SURVEY_DIR = ROOT / "data" / "survey"
WEAR_DIR = ROOT / "data" / "wearable"
GPS_INV = ROOT / "outputs" / "analysis" / "gps_inventory"
OUT = ROOT / "outputs" / "analysis" / "label_window_coverage"
WIN_DAYS = 14  # step2_arrays TOTAL_DAYS
PHQ9_THRESHOLD, GAD7_THRESHOLD = 10, 10
nfc = lambda s: unicodedata.normalize("NFC", str(s))


# ---------------------------------------------------------------- survey
def load_survey():
    rows = []
    for p in sorted(SURVEY_DIR.glob("*.csv")):
        m = re.search(r"(\d)회차", nfc(p.name))
        if not m:
            continue
        df = pd.read_csv(p, dtype=str, encoding="utf-8-sig", low_memory=False)
        df["ID"] = df["ID"].astype(str).str.strip()
        sub = pd.DataFrame({
            "ID": df["ID"],
            "round": int(m.group(1)),
            "timestamp": pd.to_datetime(df["Timestamp"], errors="coerce"),
            "PHQ9_Score": pd.to_numeric(df["PHQ9_Score"], errors="coerce"),
            "GAD7_Score": pd.to_numeric(df["GAD7_Score"], errors="coerce"),
            "withdrawn": df.get("탈퇴여부", pd.Series("", index=df.index)).fillna("").astype(str),
        })
        sub = sub[(sub["ID"] != "") & (sub["ID"] != "nan")]
        sub = sub.dropna(subset=["timestamp"])
        sub = sub.dropna(subset=["PHQ9_Score", "GAD7_Score"], how="all")
        rows.append(sub)
    s = pd.concat(rows, ignore_index=True)
    s["date"] = s["timestamp"].dt.normalize()
    s = s.drop_duplicates(subset=["ID", "date"], keep="last").sort_values(["ID", "timestamp"]).reset_index(drop=True)
    s["phq9_label"] = (s["PHQ9_Score"] >= PHQ9_THRESHOLD).where(s["PHQ9_Score"].notna()).astype("Int64")
    s["gad7_label"] = (s["GAD7_Score"] >= GAD7_THRESHOLD).where(s["GAD7_Score"].notna()).astype("Int64")
    return s


# ---------------------------------------------------------------- wearable presence
def _presence_one(path):
    """파일 하나 → (kind, DataFrame[date, loginId]) : 해당 날짜에 값이 하나라도 있는 (date, id) 쌍"""
    name = nfc(os.path.basename(path))
    kind = "ema" if "ema" in name.lower() else "sensor"
    try:
        df = pd.read_csv(path, low_memory=False)
    except Exception as e:
        return kind, name, None, f"{e}"
    if df.shape[1] < 2:
        return kind, name, None, "no id columns"
    date = df.iloc[:, 0].astype(str).str.strip().str[:10]
    date = pd.to_datetime(date, errors="coerce")
    vals = df.iloc[:, 1:]
    vals.columns = [str(c).strip() for c in vals.columns]
    pres = vals.notna().groupby(date.values).any()  # date × id bool
    pres = pres.loc[:, pres.any(axis=0)]
    st = pres.stack()
    st = st[st]
    out = pd.DataFrame({"date": st.index.get_level_values(0), "loginId": st.index.get_level_values(1)})
    out = out.drop_duplicates()
    return kind, name, out, None


def wearable_presence(n_workers):
    files = sorted(glob.glob(str(WEAR_DIR / "data_*" / "*.csv")))
    print(f"wearable csv {len(files)}개, workers {n_workers}", flush=True)
    with Pool(n_workers) as pool:
        res = pool.map(_presence_one, files, chunksize=1)
    parts, log = [], []
    for (kind, name, out, err), f in zip(res, files):
        folder = os.path.basename(os.path.dirname(f))
        if out is None:
            log.append({"folder": folder, "file": name, "kind": kind, "pairs": 0, "ids": 0, "error": err})
            continue
        out["kind"] = kind
        parts.append(out)
        log.append({"folder": folder, "file": name, "kind": kind, "pairs": len(out), "ids": out["loginId"].nunique(),
                    "date_min": str(out["date"].min().date()), "date_max": str(out["date"].max().date()), "error": ""})
    pres = pd.concat(parts, ignore_index=True)
    pres = pres.groupby(["loginId", "date"])["kind"].agg(lambda k: set(k)).reset_index()
    pres["sensor"] = pres["kind"].map(lambda k: "sensor" in k)
    pres["ema"] = pres["kind"].map(lambda k: "ema" in k)
    return pres.drop(columns="kind"), pd.DataFrame(log)


# ---------------------------------------------------------------- gps presence
def gps_presence():
    dc = pd.read_csv(GPS_INV / "member_day_counts.csv.gz", usecols=["memberSeqNo", "date"])
    ms = pd.read_csv(GPS_INV / "member_summary.csv", usecols=["memberSeqNo", "loginId"], dtype={"loginId": str})
    ms["loginId"] = ms["loginId"].str.strip()
    g = dc.merge(ms, on="memberSeqNo", how="left").dropna(subset=["loginId"])
    g["date"] = pd.to_datetime(g["date"])
    return g[["loginId", "date"]].drop_duplicates()


# ---------------------------------------------------------------- window counting
def count_in_windows(survey, days_df, value_cols):
    """days_df: loginId, date, [bool cols]. 설문 행별 before/after 윈도우 안 True 일수."""
    days_df = days_df.sort_values(["loginId", "date"])
    grp = {k: v for k, v in days_df.groupby("loginId")}
    res = {f"{c}_{d}": np.zeros(len(survey), dtype=int) for c in value_cols for d in ("before", "after")}
    for i, (sid, t) in enumerate(zip(survey["ID"], survey["date"])):
        d = grp.get(sid)
        if d is None:
            continue
        b0, b1 = t - pd.Timedelta(days=WIN_DAYS), t - pd.Timedelta(days=1)
        a0, a1 = t + pd.Timedelta(days=1), t + pd.Timedelta(days=WIN_DAYS)
        mb = (d["date"] >= b0) & (d["date"] <= b1)
        ma = (d["date"] >= a0) & (d["date"] <= a1)
        for c in value_cols:
            res[f"{c}_before"][i] = int(d.loc[mb, c].sum())
            res[f"{c}_after"][i] = int(d.loc[ma, c].sum())
    for k, v in res.items():
        survey[k] = v
    return survey


def md_table(df, floatfmt="{:.1f}"):
    cols = list(df.columns)
    fmt = lambda v: floatfmt.format(v) if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    n_workers = int(sys.argv[1]) if len(sys.argv) > 1 else max(1, min(24, os.cpu_count() // 2))

    survey = load_survey()
    print(f"설문 {len(survey)}행 / {survey['ID'].nunique()}명 / 회차 {survey['round'].value_counts().sort_index().to_dict()}", flush=True)

    pres, log = wearable_presence(n_workers)
    log.to_csv(OUT / "wearable_file_log.csv", index=False, encoding="utf-8-sig")
    pres.to_csv(OUT / "wearable_presence_days.csv.gz", index=False)
    print(f"wearable presence {len(pres)} (id,day) / {pres['loginId'].nunique()}명 / "
          f"{pres['date'].min().date()}~{pres['date'].max().date()}", flush=True)

    gps = gps_presence()
    gps["gps"] = True
    print(f"gps presence {len(gps)} (id,day) / {gps['loginId'].nunique()}명", flush=True)

    survey = count_in_windows(survey, pres, ["sensor", "ema"])
    survey = count_in_windows(survey, gps, ["gps"])
    for d in ("before", "after"):
        survey[f"any_{d}"] = (survey[f"sensor_{d}"] + survey[f"gps_{d}"]) > 0          # 센서 or GPS
        survey[f"any_incl_ema_{d}"] = survey[f"any_{d}"] | (survey[f"ema_{d}"] > 0)
    survey["keep_before"] = survey["any_before"]
    survey["keep_after"] = survey["any_after"]
    survey["keep_either"] = survey["any_before"] | survey["any_after"]
    survey["in_wearable"] = survey["ID"].isin(set(pres["loginId"]))
    survey["in_gps"] = survey["ID"].isin(set(gps["loginId"]))
    survey.to_csv(OUT / "survey_window_coverage.csv", index=False, encoding="utf-8-sig")

    # ---- summary
    def block(df):
        n = len(df)
        return {
            "rows": n, "ids": df["ID"].nunique(),
            "before_keep": int(df["any_before"].sum()), "after_keep": int(df["any_after"].sum()),
            "either_keep": int(df["keep_either"].sum()), "both_empty": int((~df["keep_either"]).sum()),
            "before_sensor_only": int(((df["sensor_before"] > 0) & (df["gps_before"] == 0)).sum()),
            "before_gps_only": int(((df["sensor_before"] == 0) & (df["gps_before"] > 0)).sum()),
            "before_both": int(((df["sensor_before"] > 0) & (df["gps_before"] > 0)).sum()),
            "before_ema_only_rescue": int((~df["any_before"] & (df["ema_before"] > 0)).sum()),
            "before_sensor_days_median": float(df.loc[df["any_before"], "sensor_before"].median()) if df["any_before"].any() else 0.0,
            "before_gps_days_median": float(df.loc[df["any_before"], "gps_before"].median()) if df["any_before"].any() else 0.0,
        }
    by_round = {int(r): block(g) for r, g in survey.groupby("round")}
    total = block(survey)
    ids_keep = survey.loc[survey["keep_either"], "ID"].nunique()
    ids_keep_before = survey.loc[survey["any_before"], "ID"].nunique()
    empty = survey[~survey["keep_either"]]
    empty_reason = {
        "id_not_in_wearable_nor_gps": int((~empty["in_wearable"] & ~empty["in_gps"]).sum()),
        "id_has_data_but_not_in_window": int((empty["in_wearable"] | empty["in_gps"]).sum()),
        "survey_after_data_end": int((empty["date"] > pd.Timestamp("2026-08-31")).sum()),
    }
    summ = {"window_days": WIN_DAYS, "rule": "keep if (sensor_days + gps_days) > 0 in window; EMA counted separately",
            "survey_rows": len(survey), "survey_ids": int(survey["ID"].nunique()),
            "ids_keep_either": int(ids_keep), "ids_keep_before": int(ids_keep_before),
            "total": total, "by_round": by_round, "empty_reason": empty_reason,
            "wearable_presence_ids": int(pres["loginId"].nunique()), "gps_presence_ids": int(gps["loginId"].nunique())}
    json.dump(summ, open(OUT / "summary.json", "w"), ensure_ascii=False, indent=2)

    tbl = pd.DataFrame([{**{"round": r}, **v} for r, v in by_round.items()] + [{"round": "합계", **total}])
    tbl1 = tbl[["round", "rows", "ids", "before_keep", "after_keep", "either_keep", "both_empty"]]
    tbl2 = tbl[["round", "before_sensor_only", "before_gps_only", "before_both", "before_ema_only_rescue",
                "before_sensor_days_median", "before_gps_days_median"]]
    md = [
        "# 설문 라벨 윈도우 커버리지 (센서 or GPS 하나라도 있는 윈도우만 keep)",
        f"- 윈도우: step2와 동일, before = 설문일-{WIN_DAYS}..-1, after = +1..+{WIN_DAYS}",
        "- 규칙: 윈도우 안에 wearable 센서(EMA 제외) 일수 + GPS 일수 > 0 이면 keep. EMA만 있는 경우는 따로 셈.",
        f"- 설문 {len(survey)}행 / {survey['ID'].nunique()}명 → before keep {total['before_keep']}행 ({ids_keep_before}명), "
        f"before/after 어느 쪽이든 keep {total['either_keep']}행 ({ids_keep}명), 둘 다 빈 샘플 {total['both_empty']}행",
        f"- 둘 다 빈 {total['both_empty']}행의 원인: ID가 wearable·GPS 어디에도 없음 {empty_reason['id_not_in_wearable_nor_gps']}, "
        f"데이터는 있는데 윈도우 밖 {empty_reason['id_has_data_but_not_in_window']} (그중 설문일이 데이터 종료(2026-08-31) 이후 {empty_reason['survey_after_data_end']})",
        "", "## 회차별 keep", md_table(tbl1), "", "## before 윈도우 구성 (keep 행 기준)", md_table(tbl2),
        "", f"- wearable 관측 인원 {summ['wearable_presence_ids']}, GPS 관측 인원 {summ['gps_presence_ids']}",
        "- 파일: survey_window_coverage.csv (행별 일수·keep 플래그), wearable_presence_days.csv.gz, wearable_file_log.csv",
    ]
    (OUT / "summary.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
