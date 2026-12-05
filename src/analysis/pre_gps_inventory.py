"""
pre_gps_inventory.py
====================
전체대상자 GPS 원본(csv 23개, 월별 + 탈퇴회원 묶음)이 "어떻게 들어왔는지" 인벤토리.
라벨 무관, 데이터 자체의 입수 구조만 본다.

산출 (out_dir = outputs/analysis/gps_inventory/)
  file_summary.csv        파일별: 행수, 인원, 기간, 파일명 기간 밖 행, 파일 내 중복
  member_summary.csv      사람별: 출처(월별/탈퇴), 첫/마지막 시각, 관측일수, 커버리지, 행수, 샘플링 간격, 좌표/거리 품질
  daily_summary.csv       일별: 행수, 인원(전체/월별/탈퇴), 사람-일 단위 중앙 행수
  member_day_counts.csv.gz 사람×일 long (행수, 0거리 비율)
  member_day_matrix.csv   사람×일 wide (행수; 0 = 그날 없음)
  interval_hist.csv       연속 샘플 간격(분) 히스토그램
  summary.json            전체 요약 숫자
  report.md               사람이 읽는 정리
  fig_daily_members.png   일별 활성 인원(월별/탈퇴 분리) + 일별 행수
  fig_member_day_heat.png 사람×일 존재 히트맵 (첫 관측일 순)
  fig_member_dist.png     사람별 관측일수 / 커버리지 / 일 행수 분포

실행
  python src/analysis/pre_gps_inventory.py [--gps_dir ...] [--out_dir ...] [--workers 23]
"""

import argparse
import glob
import json
import re
import unicodedata
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.paths import DATA_ROOT, OUTPUTS_ROOT  # noqa: E402

# dataviz 기본 팔레트 (light): slot1 blue, slot2 orange; sequential blue 100->700
C_BLUE, C_ORANGE = "#2a78d6", "#eb6834"
SEQ_BLUE = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
            "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
plt.rcParams.update({"font.family": "Noto Sans CJK JP", "axes.unicode_minus": False,
                     "axes.titlesize": 13, "axes.labelsize": 12, "xtick.labelsize": 10,
                     "ytick.labelsize": 10, "legend.fontsize": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})


def md_table(df: pd.DataFrame, index=False, floatfmt=".2f") -> str:
    """tabulate 의존 없는 markdown 표."""
    d = df.reset_index() if index else df
    cols = [str(c) for c in d.columns]
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else format(v, floatfmt)
        return str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in d.iterrows():
        lines.append("| " + " | ".join(fmt(v) for v in r.values) + " |")
    return "\n".join(lines)


# =====================================================================
# 파일명 → 명목 기간
# =====================================================================
def nominal_period(name: str):
    """'2025년02월' -> (2025-02-01, 2025-02-28), '탈퇴회원_2025년8~12월' -> (2025-08-01, 2025-12-31)"""
    name = unicodedata.normalize("NFC", name)
    withdrawn = name.startswith("탈퇴")
    m = re.search(r"(\d{4})년(\d{1,2})(?:~(\d{1,2}))?월", name)
    y, m1 = int(m.group(1)), int(m.group(2))
    m2 = int(m.group(3)) if m.group(3) else m1
    start = pd.Timestamp(y, m1, 1)
    end = pd.Timestamp(y, m2, 1) + pd.offsets.MonthEnd(0) + pd.Timedelta(hours=23, minutes=59, seconds=59)
    return withdrawn, start, end


def load_one(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"memberSeqNo": "int32", "loginId": "string",
                                  "latitude": "float64", "longitude": "float64", "distance": "float64"})
    df["regDt"] = pd.to_datetime(df["regDt"], format="%Y-%m-%d %H:%M:%S", errors="coerce")
    name = Path(path).stem
    withdrawn, start, end = nominal_period(name)
    df["src"] = unicodedata.normalize("NFC", name)
    df["withdrawn"] = withdrawn
    df["out_of_period"] = ~df["regDt"].between(start, end)
    return df


# =====================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gps_dir", default=None)
    ap.add_argument("--out_dir", default=str(OUTPUTS_ROOT / "analysis" / "gps_inventory"))
    ap.add_argument("--wearable_daily", default=None,
                    help="loginId 가 컬럼인 wearable 일별 csv (예: 전체대상자_이동거리.csv) — GPS 인원과의 교집합 확인용")
    ap.add_argument("--survey_dir", default=str(DATA_ROOT / "survey"))
    ap.add_argument("--workers", type=int, default=23)
    args = ap.parse_args()

    gps_dir = args.gps_dir or glob.glob(str(DATA_ROOT / "wearable" / "*GPS*"))[0]
    files = sorted(glob.glob(str(Path(gps_dir) / "*.csv")))
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    print(f"gps_dir={gps_dir}\nfiles={len(files)}\nout={out}")

    # ---------------- 로드 ----------------
    with Pool(min(args.workers, len(files))) as pool:
        parts = pool.map(load_one, files)

    # 파일별 요약
    rows = []
    for p in parts:
        rows.append({
            "file": p["src"].iat[0], "withdrawn": bool(p["withdrawn"].iat[0]),
            "rows": len(p), "members": p["memberSeqNo"].nunique(),
            "first": p["regDt"].min(), "last": p["regDt"].max(),
            "days": p["regDt"].dt.normalize().nunique(),
            "bad_ts": int(p["regDt"].isna().sum()),
            "out_of_period_rows": int(p["out_of_period"].sum()),
            "dup_rows_in_file": int(p.duplicated(["memberSeqNo", "regDt"]).sum()),
            "null_latlon": int(p["latitude"].isna().sum() + p["longitude"].isna().sum()),
            "null_distance": int(p["distance"].isna().sum()),
        })
    file_summary = pd.DataFrame(rows).sort_values(["withdrawn", "first"]).reset_index(drop=True)
    file_summary.to_csv(out / "file_summary.csv", index=False)
    print(file_summary.to_string())

    df = pd.concat(parts, ignore_index=True); del parts
    df["loginId"] = df["loginId"].astype("category")
    df["src"] = df["src"].astype("category")
    df["date"] = df["regDt"].dt.normalize()
    n_total = len(df)

    # ---------------- ID 구조 ----------------
    id_map = df.groupby("memberSeqNo", observed=True)["loginId"].nunique()
    login_map = df.groupby("loginId", observed=True)["memberSeqNo"].nunique()
    seq_multi_login = id_map[id_map > 1]
    login_multi_seq = login_map[login_map > 1]

    # 월별/탈퇴 파일 양쪽에 등장하는 사람 & 교차 중복
    src_kind = df.groupby("memberSeqNo", observed=True)["withdrawn"].agg(["min", "max"])
    both = src_kind[(src_kind["min"] == False) & (src_kind["max"] == True)].index  # noqa: E712
    dup_cross = df.duplicated(["memberSeqNo", "regDt"]).sum()
    dup_exact = df.duplicated(["memberSeqNo", "regDt", "latitude", "longitude"]).sum()
    dup_within = int(file_summary["dup_rows_in_file"].sum())
    dmask = df.duplicated(["memberSeqNo", "regDt"], keep=False)
    dup_by_src = df.loc[dmask].groupby("src", observed=True).size().sort_values(ascending=False)
    dup_members = int(df.loc[dmask, "memberSeqNo"].nunique())
    # 교차 파일 중복: 같은 (member, regDt) 가 어느 파일 쌍에 걸쳐 있나
    dsrc = df.loc[dmask, ["memberSeqNo", "regDt", "src"]].astype({"src": str})
    pair = dsrc.groupby(["memberSeqNo", "regDt"])["src"].agg(lambda x: " + ".join(sorted(set(x))))
    dup_pairs = pair.value_counts()
    # 명목 기간 밖 행: 어느 파일, 어느 시각
    oop = df.loc[df["out_of_period"]].groupby(["src", df["regDt"].dt.strftime("%Y-%m-%d %H:%M")], observed=True).size()
    # 한반도 bbox 밖 좌표
    kor = df["latitude"].between(33, 39) & df["longitude"].between(124, 132)
    abroad_rows = int((~kor).sum()); abroad_members = int(df.loc[~kor, "memberSeqNo"].nunique())
    abroad_days = int(df.loc[~kor].groupby(["memberSeqNo", "regDt"]).ngroups) if abroad_rows else 0

    # ---------------- 샘플링 간격 ----------------
    df.sort_values(["memberSeqNo", "regDt"], inplace=True, kind="stable")
    df.reset_index(drop=True, inplace=True)
    same = df["memberSeqNo"].values[1:] == df["memberSeqNo"].values[:-1]
    gap_min = np.full(len(df), np.nan)
    gap_min[1:] = np.where(same, np.diff(df["regDt"].values).astype("timedelta64[s]").astype(float) / 60.0, np.nan)
    df["gap_min"] = gap_min
    bins = [-0.001, 0.5, 5, 10, 14, 16, 20, 30, 60, 120, 360, 720, 1440, 2880, 7 * 1440, 30 * 1440, np.inf]
    labels = ["0", "0.5-5", "5-10", "10-14", "14-16", "16-20", "20-30", "30-60", "1-2h", "2-6h", "6-12h",
              "12-24h", "1-2d", "2-7d", "7-30d", ">30d"]
    ih = pd.cut(df["gap_min"].dropna(), bins=bins, labels=labels).value_counts().reindex(labels)
    interval_hist = pd.DataFrame({"bin_min": labels, "count": ih.values, "pct": ih.values / ih.sum() * 100})
    interval_hist.to_csv(out / "interval_hist.csv", index=False)

    # ---------------- 사람×일 ----------------
    df["dist0"] = df["distance"].fillna(0) == 0
    md = df.groupby(["memberSeqNo", "date"], observed=True).agg(
        rows=("regDt", "size"), first=("regDt", "min"), last=("regDt", "max"),
        dist0_rows=("dist0", "sum"), dist_sum=("distance", "sum"),
        withdrawn_rows=("withdrawn", "sum")).reset_index()
    md["hours_span"] = (md["last"] - md["first"]).dt.total_seconds() / 3600
    md.to_csv(out / "member_day_counts.csv.gz", index=False, compression="gzip")
    mat = md.pivot(index="memberSeqNo", columns="date", values="rows").fillna(0).astype(int)
    mat.columns = [c.strftime("%Y-%m-%d") for c in mat.columns]
    mat.to_csv(out / "member_day_matrix.csv")

    # ---------------- 사람별 ----------------
    g = df.groupby("memberSeqNo", observed=True)
    ms = g.agg(loginId=("loginId", "first"), rows=("regDt", "size"), first=("regDt", "min"),
               last=("regDt", "max"), n_days=("date", "nunique"),
               withdrawn_rows=("withdrawn", "sum"), n_files=("src", "nunique"),
               gap_median_min=("gap_min", "median"),
               dist0_rate=("dist0", "mean"), dist_total_km=("distance", lambda s: s.sum() / 1000),
               null_latlon=("latitude", lambda s: s.isna().sum()))
    ms["span_days"] = (ms["last"].dt.normalize() - ms["first"].dt.normalize()).dt.days + 1
    ms["coverage"] = ms["n_days"] / ms["span_days"]
    ms["source"] = np.select([ms["withdrawn_rows"] == 0, ms["withdrawn_rows"] == ms["rows"]],
                             ["monthly_only", "withdrawn_only"], "both")
    ms["rows_per_day_median"] = md.groupby("memberSeqNo")["rows"].median()
    ms["days_ge_48rows"] = md[md["rows"] >= 48].groupby("memberSeqNo").size().reindex(ms.index).fillna(0).astype(int)
    ms["pct_gap_14_16"] = g["gap_min"].apply(lambda s: ((s >= 14) & (s <= 16)).mean())
    ms["max_gap_days"] = g["gap_min"].max() / 1440
    ms = ms.sort_values("first").reset_index()
    ms.to_csv(out / "member_summary.csv", index=False)

    # ---------------- 일별 ----------------
    ds = df.groupby("date", observed=True).agg(rows=("regDt", "size"), members=("memberSeqNo", "nunique"))
    ds["members_monthly"] = df[~df["withdrawn"]].groupby("date", observed=True)["memberSeqNo"].nunique()
    ds["members_withdrawn"] = df[df["withdrawn"]].groupby("date", observed=True)["memberSeqNo"].nunique()
    ds = ds.fillna(0).astype(int)
    ds["rows_per_member_median"] = md.groupby("date")["rows"].median()
    ds["new_members"] = ms.groupby(ms["first"].dt.normalize()).size().reindex(ds.index).fillna(0).astype(int)
    ds["last_seen_members"] = ms.groupby(ms["last"].dt.normalize()).size().reindex(ds.index).fillna(0).astype(int)
    full_idx = pd.date_range(ds.index.min(), ds.index.max(), freq="D")
    ds = ds.reindex(full_idx).fillna(0)
    ds.index.name = "date"
    ds.to_csv(out / "daily_summary.csv")

    # ---------------- 외부 ID 교집합 ----------------
    link = {}
    gps_logins = set(ms["loginId"].astype(str))
    if args.wearable_daily and Path(args.wearable_daily).exists():
        wcols = pd.read_csv(args.wearable_daily, nrows=0).columns[1:]
        wset = set(map(str, wcols))
        link["wearable_daily_file"] = args.wearable_daily
        link["wearable_ids"] = len(wset)
        link["gps_and_wearable"] = len(gps_logins & wset)
        link["gps_only"] = len(gps_logins - wset)
        link["wearable_only"] = len(wset - gps_logins)
    sfiles = sorted(glob.glob(str(Path(args.survey_dir) / "*_인코딩.csv")))
    if sfiles:
        sids = set()
        for f in sfiles:
            s = pd.read_csv(f, usecols=["ID"], encoding="utf-8-sig")["ID"].dropna().astype(str).str.strip()
            sids |= set(s)
        link["survey_ids"] = len(sids)
        link["gps_and_survey"] = len(gps_logins & sids)
        link["survey_sample_ids"] = sorted(sids)[:5]
    ms["in_wearable"] = ms["loginId"].astype(str).isin(wset) if "wearable_ids" in link else np.nan
    ms["in_survey"] = ms["loginId"].astype(str).isin(sids) if "survey_ids" in link else np.nan
    ms.to_csv(out / "member_summary.csv", index=False)

    # ---------------- 요약 ----------------
    gm = df["gap_min"].dropna()
    summary = {
        "files": len(files), "rows": int(n_total), "members": int(ms.shape[0]),
        "members_monthly_only": int((ms["source"] == "monthly_only").sum()),
        "members_withdrawn_only": int((ms["source"] == "withdrawn_only").sum()),
        "members_both": int((ms["source"] == "both").sum()),
        "first_ts": str(df["regDt"].min()), "last_ts": str(df["regDt"].max()),
        "calendar_days": int(len(full_idx)), "days_with_any_data": int((ds["rows"] > 0).sum()),
        "member_days": int(len(md)),
        "bad_ts_rows": int(df["regDt"].isna().sum()),
        "out_of_period_rows": int(df["out_of_period"].sum()),
        "dup_member_ts_rows": int(dup_cross), "dup_exact_rows": int(dup_exact),
        "dup_rows_within_file": dup_within, "dup_members": dup_members,
        "dup_rows_by_src": {str(k): int(v) for k, v in dup_by_src.head(10).items()},
        "dup_keys_by_src_pair": {str(k): int(v) for k, v in dup_pairs.head(12).items()},
        "out_of_period_detail": {f"{k[0]} @ {k[1]}": int(v) for k, v in oop.head(20).items()},
        "outside_korea_bbox": {"rows": abroad_rows, "members": abroad_members,
                               "rows_pct": abroad_rows / n_total},
        "seq_with_multiple_loginId": int(len(seq_multi_login)),
        "loginId_with_multiple_seq": int(len(login_multi_seq)),
        "null_latlon_rows": int(df["latitude"].isna().sum() + df["longitude"].isna().sum()),
        "null_distance_rows": int(df["distance"].isna().sum()),
        "distance_zero_rate": float(df["dist0"].mean()),
        "lat_range": [float(df["latitude"].min()), float(df["latitude"].max())],
        "lon_range": [float(df["longitude"].min()), float(df["longitude"].max())],
        "gap_median_min": float(gm.median()), "gap_pct_14_16min": float(((gm >= 14) & (gm <= 16)).mean()),
        "gap_pct_gt_60min": float((gm > 60).mean()), "gap_pct_gt_1day": float((gm > 1440).mean()),
        "rows_per_member_day_median": float(md["rows"].median()),
        "rows_per_member_day_p10_p90": [float(md["rows"].quantile(.1)), float(md["rows"].quantile(.9))],
        "member_day_ge_48rows_rate": float((md["rows"] >= 48).mean()),
        "n_days_per_member": {k: float(v) for k, v in ms["n_days"].describe().items()},
        "span_days_per_member": {k: float(v) for k, v in ms["span_days"].describe().items()},
        "coverage_per_member": {k: float(v) for k, v in ms["coverage"].describe().items()},
        "members_active_per_day": {k: float(v) for k, v in ds.loc[ds["rows"] > 0, "members"].describe().items()},
        "link": link,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str))

    # ---------------- 그림 ----------------
    ds_plot = ds[ds["rows"] > 100]  # 월말 자정 stub(수 행) 제외
    fig, ax = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    ax[0].plot(ds_plot.index, ds_plot["members_monthly"], color=C_BLUE, lw=2, label="월별 파일(현 회원)")
    ax[0].plot(ds_plot.index, ds_plot["members_withdrawn"], color=C_ORANGE, lw=2, label="탈퇴회원 파일")
    ax[0].plot(ds_plot.index, ds_plot["members"], color="#444", lw=1, ls="--", label="합계")
    ax[0].set_ylabel("일별 활성 인원"); ax[0].legend(loc="upper left")
    ax[1].plot(ds_plot.index, ds_plot["rows"] / 1000, color=C_BLUE, lw=2)
    ax[1].set_ylabel("일별 행수 (천)"); ax[1].set_xlabel("날짜")
    fig.suptitle("GPS 입수 현황: 일별 인원·행수"); fig.tight_layout()
    fig.savefig(out / "fig_daily_members.png", dpi=150); plt.close(fig)

    order = ms.sort_values(["first", "last"])["memberSeqNo"].values
    M = mat.loc[order].values
    full_cols = [d.strftime("%Y-%m-%d") for d in full_idx]
    Mfull = mat.loc[order].reindex(columns=full_cols, fill_value=0).values
    Mb = np.digitize(Mfull, [1, 24, 48, 72, 96]).astype(float)  # 0 없음,1 1-23,2 24-47,3 48-71,4 72-95,5 96+
    cmap = ListedColormap(["#ffffff", SEQ_BLUE[0], SEQ_BLUE[3], SEQ_BLUE[6], SEQ_BLUE[9], SEQ_BLUE[12]])
    fig, ax = plt.subplots(figsize=(16, max(6, len(order) * 0.012)))
    im = ax.imshow(Mb, aspect="auto", cmap=cmap, vmin=-0.5, vmax=5.5, interpolation="nearest")
    xt = np.arange(0, len(full_cols), 30)
    ax.set_xticks(xt); ax.set_xticklabels([full_cols[i] for i in xt], rotation=90)
    ax.set_ylabel(f"사람 (첫 관측일 순, n={len(order)})"); ax.set_xlabel("날짜"); ax.grid(False)
    cb = fig.colorbar(im, ax=ax, ticks=range(6), fraction=0.02, pad=0.01)
    cb.ax.set_yticklabels(["0", "1-23", "24-47", "48-71", "72-95", "96+"]); cb.set_label("일 행수")
    ax.set_title("사람×일 GPS 행수 (15분 간격이면 하루 96행)"); fig.tight_layout()
    fig.savefig(out / "fig_member_day_heat.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].hist(ms["n_days"], bins=40, color=C_BLUE); ax[0].set_xlabel("관측일수 / 사람"); ax[0].set_ylabel("사람 수")
    ax[1].hist(ms["coverage"], bins=40, color=C_BLUE); ax[1].set_xlabel("커버리지 (관측일수 / 첫~마지막 기간)")
    ax[2].hist(md["rows"].clip(upper=150), bins=50, color=C_BLUE); ax[2].set_xlabel("행수 / 사람-일 (150 이상은 150)")
    ax[2].axvline(96, color=C_ORANGE, ls="--", lw=1.5); ax[2].set_ylabel("사람-일 수")
    fig.tight_layout(); fig.savefig(out / "fig_member_dist.png", dpi=150); plt.close(fig)

    # ---------------- report.md ----------------
    fs = file_summary.copy()
    for c in ["first", "last"]:
        fs[c] = fs[c].dt.strftime("%Y-%m-%d %H:%M")
    src_tab = ms.groupby("source").agg(n=("memberSeqNo", "size"), rows=("rows", "sum"),
                                       n_days_med=("n_days", "median"), span_med=("span_days", "median"),
                                       cov_med=("coverage", "median")).reset_index()
    monthly = ds.resample("MS").agg(rows=("rows", "sum"), members_max=("members", "max"),
                                    members_monthly_max=("members_monthly", "max"),
                                    members_withdrawn_max=("members_withdrawn", "max"))
    monthly["members_in_month"] = md.groupby(md["date"].dt.to_period("M"))["memberSeqNo"].nunique().values
    monthly.index = monthly.index.strftime("%Y-%m")
    lines = [
        "# GPS 원본 입수 인벤토리", "",
        f"- 소스: `{gps_dir}` (csv {len(files)}개, 컬럼 memberSeqNo, loginId, regDt, latitude, longitude, distance)",
        f"- 전체 {n_total:,}행, {summary['members']}명, {summary['first_ts'][:10]} ~ {summary['last_ts'][:10]} "
        f"({summary['calendar_days']}일 중 데이터 있는 날 {summary['days_with_any_data']}일), 사람-일 {summary['member_days']:,}",
        f"- 파일 내부 정렬: regDt 내림차순(최근→과거), 같은 시각 내 memberSeqNo 내림차순. 파일명 명목 기간 밖 행 {summary['out_of_period_rows']:,}",
        f"- ID: memberSeqNo 1개에 loginId 2개 이상 {summary['seq_with_multiple_loginId']}건, loginId 1개에 memberSeqNo 2개 이상 {summary['loginId_with_multiple_seq']}건",
        f"- 중복: (memberSeqNo, regDt) 중복 {summary['dup_member_ts_rows']:,}행 (파일 내부 {dup_within:,}, 좌표까지 같은 완전 중복 {summary['dup_exact_rows']:,}), 관련 인원 {dup_members}명; 파일별 {summary['dup_rows_by_src']}",
        f"- 중복 키(사람,시각)의 파일 조합: {summary['dup_keys_by_src_pair']}",
        f"- 명목 기간 밖 행 상세: {summary['out_of_period_detail']}",
        f"- 한반도 bbox(lat 33~39, lon 124~132) 밖 좌표: {abroad_rows:,}행 ({abroad_rows / n_total:.4%}), {abroad_members}명",
        f"- 결측: regDt 파싱 실패 {summary['bad_ts_rows']}, 좌표 null {summary['null_latlon_rows']}, distance null {summary['null_distance_rows']}, distance==0 비율 {summary['distance_zero_rate']:.3f}",
        f"- 좌표 범위: lat {summary['lat_range']}, lon {summary['lon_range']}",
        "", "## 샘플링 간격 (같은 사람의 연속 행 간 분)", "",
        f"- 중앙값 {summary['gap_median_min']:.1f}분, 14~16분 비율 {summary['gap_pct_14_16min']:.3f}, 60분 초과 {summary['gap_pct_gt_60min']:.3f}, 1일 초과 {summary['gap_pct_gt_1day']:.4f}",
        "", md_table(interval_hist),
        "", "## 파일별", "", md_table(fs),
        "", "## 사람별 (출처 구분)", "",
        "- monthly_only: 월별 파일에만, withdrawn_only: 탈퇴회원 파일에만, both: 양쪽에 등장",
        "", md_table(src_tab),
        "", f"- 관측일수/사람: {ms['n_days'].describe().round(1).to_dict()}",
        f"- 기간(첫~마지막 일)/사람: {ms['span_days'].describe().round(1).to_dict()}",
        f"- 커버리지/사람: {ms['coverage'].describe().round(3).to_dict()}",
        f"- 사람-일 행수: 중앙값 {summary['rows_per_member_day_median']:.0f}, p10~p90 {summary['rows_per_member_day_p10_p90']}, 48행 이상인 사람-일 비율 {summary['member_day_ge_48rows_rate']:.3f}",
        "", "## 월별 (일별 집계 기준)", "", md_table(monthly, index=True, floatfmt=".0f"),
        "", "## 외부 ID 교집합 (loginId 기준)", "", "```", json.dumps(link, indent=2, ensure_ascii=False), "```",
        "", "## 파일", "",
        "- member_summary.csv / daily_summary.csv / member_day_counts.csv.gz / member_day_matrix.csv / interval_hist.csv / summary.json",
        "- fig_daily_members.png / fig_member_day_heat.png / fig_member_dist.png",
    ]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:12]))
    print(f"\n완료 -> {out}")


if __name__ == "__main__":
    main()
