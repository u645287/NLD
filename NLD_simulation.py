# -*- coding: utf-8 -*-
"""
NLD_simulation.py
從 Excel / CSV 讀取參數，用「上線模型 model/」與「挑戰者模型 model_challenger/」估計淨尖離峰落差。
用途：過往重現、情境模擬。全程只讀檔案，不會讀寫資料庫（除非用 --dump-db 匯出範本）。

輸入檔欄位（與資料庫 ordc_edreg_input 相同，欄名不分大小寫）
    year, month, nl_diff_avg, cap_pv, cap_wind,
    temp_avg_north, temp_avg_central, temp_avg_south, load_avg, is_real
    - 也可以用一欄 ym（例 2026-07 或 2026/07）取代 year + month
    - is_real 可省略；省略時必須用 --asof 或 --pred-ym 指定要預測的月份
    - 目標月只需要 cap_pv、cap_wind、三區溫度、load_avg（nl_diff_avg 可空白；有填就當成實際值拿來算誤差）

模型輸入的建法與 NLD_main.pred() / NLD_data.get_input 相同：
    horizon h 的模型（h_k.h5）預測目標月 T
      - 過去資訊：T-h-12 ~ T-h-1 共 12 個月
      - 未來資訊：T 月的年、月、光電/風電容量、北中南溫度、負載
    「基準月」(asof) = 最後一個實際月 = T-h-1
      → horizon 1 預測 asof+2，horizon 2 預測 asof+3（同 pred() 預設的兩個月）

三種指定方式（擇一）
  1) 都不指定：同 pred()，以檔案裡最後一個 is_real 的月份為基準月
  2) --asof 2025-12            ：假裝資料只到 2025-12（之後的 nl_diff_avg 不會被當成輸入）
     --asof 2025-12:2026-06    ：基準月從 2025-12 到 2026-06 逐月各跑一次（過往重現）
     → 目標月若檔案裡有 nl_diff_avg，會一併算誤差 / APE
  3) --pred-ym 2026-08 2026-09 ：同 pred(pred_ym=[...])，第 1 個月用 horizon 1、第 2 個月用 horizon 2

使用方式
  uv run NLD_simulation.py data/sim.xlsx
  uv run NLD_simulation.py data/sim.csv --asof 2025-12:2026-06
  uv run NLD_simulation.py data/sim.xlsx --sheet 情境A --pred-ym 2026-12 2027-01
  uv run NLD_simulation.py data/sim.xlsx --models model                    # 只跑上線模型
  uv run NLD_simulation.py data/sim.xlsx --models model legacy/model.bk.to_202511 model_challenger
  uv run NLD_simulation.py --dump-db data/sim.xlsx                         # 從資料庫匯出一份可編輯的範本（只讀）

輸出 logs/simulation_時間.xlsx（或 --out 指定）
  執行結果   每個基準月 × 目標月 × 模型組：30 顆平均、標準差、實際值、誤差、APE
  新舊對照   一列一個目標月，各模型組並排
  摘要       有實際值時，各模型組的 MAPE / MAE / RMSE
  執行明細   每顆模型的預測值
  輸入參數   每次預測實際用到的 13 個月原始數值（方便核對）
"""

import argparse
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

import nld_common as C

REFER_LENGTH = 12
NUM_COLS = [
    "nl_diff_avg",
    "cap_pv",
    "cap_wind",
    "temp_avg_north",
    "temp_avg_central",
    "temp_avg_south",
    "load_avg",
]
DEFAULT_LABELS = {"model": "上線模型", "model_challenger": "挑戰者"}


# =============================================================================
# 參數
# =============================================================================
def parse_args():
    ap = argparse.ArgumentParser(description="NLD 參數模擬：從 Excel / CSV 讀參數估計")
    ap.add_argument("input", nargs="?", help="參數檔 (.xlsx / .xls / .csv)")
    ap.add_argument("--sheet", default=0, help="Excel 工作表名稱或序號，預設第一張")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--asof", help="基準月 YYYY-MM，或範圍 YYYY-MM:YYYY-MM")
    g.add_argument("--pred-ym", nargs="+", help="指定目標月（同 pred(pred_ym)），最多兩個")
    ap.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=None,
        help="--asof 模式要跑的 horizon，預設 = 模型資料夾裡有的全部（1 2）",
    )
    ap.add_argument(
        "--models",
        nargs="+",
        default=["model", "model_challenger"],
        help="要比較的模型資料夾（相對於程式所在資料夾或絕對路徑）",
    )
    ap.add_argument("--out", default=None, help="輸出 xlsx 路徑")
    ap.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    ap.add_argument("--dump-db", metavar="PATH", help="從資料庫匯出 ordc_edreg_input 到檔案後結束")
    args = ap.parse_args()
    if not args.dump_db and not args.input:
        ap.error("請給參數檔路徑，例如：uv run NLD_simulation.py data/sim.xlsx")
    if isinstance(args.sheet, str) and args.sheet.isdigit():
        args.sheet = int(args.sheet)
    return args


def resolve(path):
    return path if os.path.isabs(path) else os.path.join(C.ROOT, path)


# =============================================================================
# 讀檔
# =============================================================================
def to_bool(v):
    if pd.isna(v):
        return False
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, float, np.integer, np.floating)):
        return v != 0
    return str(v).strip().lower() in ("true", "t", "1", "y", "yes", "是", "v")


def read_params(path, sheet=0):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        for enc in ("utf-8-sig", "cp950", "big5"):
            try:
                df = pd.read_csv(path, encoding=enc)
                break
            except UnicodeDecodeError:
                continue
        else:
            sys.exit(f"無法判斷 {path} 的編碼，請另存為 UTF-8 CSV")
    elif ext in (".xlsx", ".xlsm", ".xls"):
        df = pd.read_excel(path, sheet_name=sheet)
    else:
        sys.exit(f"不支援的副檔名 {ext}，請用 .xlsx / .xls / .csv")

    df.columns = [str(c).strip().lower() for c in df.columns]
    df = df.dropna(how="all").reset_index(drop=True)

    # 年月：year + month，或一欄 ym
    if not {"year", "month"} <= set(df.columns):
        ym_col = next((c for c in ("ym", "yyyymm", "date", "年月") if c in df.columns), None)
        if ym_col is None:
            sys.exit("找不到年月欄位：需要 year + month，或一欄 ym（例 2026-07）")
        d = pd.to_datetime(df[ym_col].astype(str).str.replace("/", "-"), errors="coerce")
        if d.isna().any():
            bad = df.loc[d.isna(), ym_col].tolist()
            sys.exit(f"{ym_col} 欄有無法解析的年月：{bad[:5]}")
        df["year"], df["month"] = d.dt.year, d.dt.month
    df = df[df["year"].notna() & df["month"].notna()].copy()
    df["year"] = df["year"].astype(int)
    df["month"] = df["month"].astype(int)

    missing = [c for c in NUM_COLS if c not in df.columns]
    if missing:
        sys.exit(f"參數檔缺少欄位：{missing}")
    for c in NUM_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df["has_is_real"] = "is_real" in df.columns
    df["is_real"] = df["is_real"].map(to_bool) if "is_real" in df.columns else False

    df["midx"] = df["year"] * 12 + df["month"] - 1
    dup = df.loc[df["midx"].duplicated(), "midx"]
    if len(dup):
        sys.exit(f"參數檔中有重複的年月：{[C.midx_to_ym(m) for m in dup]}")
    return df.sort_values("midx").set_index("midx", drop=False)


# =============================================================================
# 決定要預測的 (基準月, horizon, 目標月)
# =============================================================================
def parse_asof(text):
    if ":" in text:
        a, b = text.split(":")
        a, b = C.ym_to_midx(a), C.ym_to_midx(b)
        if b < a:
            sys.exit("--asof 範圍的結束月早於開始月")
        return list(range(a, b + 1))
    return [C.ym_to_midx(text)]


def plan_cases(df, args, horizons):
    """回傳 list of dict(asof, horizon, target)；asof 之後的 nl_diff_avg 不會進入模型"""
    cases = []
    if args.pred_ym:
        if len(args.pred_ym) > 2:
            sys.exit("--pred-ym 最多兩個月（同 pred()）")
        for p, ym in enumerate(args.pred_ym):
            h = p + 1
            t = C.ym_to_midx(ym)
            cases.append({"asof": t - h - 1, "horizon": h, "target": t})
    else:
        if args.asof:
            asofs = parse_asof(args.asof)
        else:
            if not df["has_is_real"].iloc[0]:
                sys.exit("參數檔沒有 is_real 欄，請用 --asof 或 --pred-ym 指定月份")
            ok = df["is_real"] & df["nl_diff_avg"].notna()
            if not ok.any():
                sys.exit("參數檔裡沒有任何 is_real = True 且有 nl_diff_avg 的月份")
            asofs = [int(df.loc[ok, "midx"].max())]
        hs = args.horizons or horizons
        for a in asofs:
            for h in hs:
                cases.append({"asof": a, "horizon": h, "target": a + h + 1})
    return cases


# =============================================================================
# 建立模型輸入（正規化同 NLD_data.get_input）
# =============================================================================
def build_input(df, case):
    """回傳 (x, info, problems)。problems 非空時 x 為 None。"""
    h, t = case["horizon"], case["target"]
    ref_midx = list(range(t - h - REFER_LENGTH, t - h))
    problems, warns = [], []

    miss = [C.midx_to_ym(m) for m in ref_midx + [t] if m not in df.index]
    if miss:
        return None, None, [f"參數檔缺少月份 {miss}"], warns
    ref = df.loc[ref_midx]
    f = df.loc[t]

    na_ref = [(C.midx_to_ym(m), c) for m in ref_midx for c in NUM_COLS if pd.isna(ref.at[m, c])]
    if na_ref:
        problems.append(f"過去 12 個月有空值：{na_ref[:6]}{' ...' if len(na_ref) > 6 else ''}")
    na_f = [c for c in NUM_COLS[1:] if pd.isna(f[c])]
    if na_f:
        problems.append(f"目標月 {C.midx_to_ym(t)} 缺少 {na_f}")
    if problems:
        return None, None, problems, warns

    if ref["has_is_real"].iloc[0]:
        not_real = [C.midx_to_ym(m) for m in ref_midx if not ref.at[m, "is_real"]]
        if not_real:
            warns.append(f"過去資訊含 is_real = False 的月份 {not_real}（模擬用假設值？）")

    r = lambda a: np.asarray(a, dtype="float32").reshape(1, REFER_LENGTH)
    s = lambda v: np.asarray([[v]], dtype="float32")
    x = [
        r(ref["nl_diff_avg"].values / 10000),
        r(ref["cap_pv"].values / 20000),
        r(ref["cap_wind"].values / 7000),
        r((ref["temp_avg_north"].values - 15) / 25),
        r((ref["temp_avg_central"].values - 15) / 25),
        r((ref["temp_avg_south"].values - 15) / 25),
        r((ref["load_avg"].values - 20000) / 20000),
        s(f["year"] / 2030),
        s(f["month"] - 1),
        s(f["cap_pv"] / 20000),
        s(f["cap_wind"] / 7000),
        s((f["temp_avg_north"] - 15) / 25),
        s((f["temp_avg_central"] - 15) / 25),
        s((f["temp_avg_south"] - 15) / 25),
        s((f["load_avg"] - 20000) / 20000),
    ]

    # 目標月的實際值：有填 nl_diff_avg 就拿來算誤差（它不會進入模型輸入）
    actual = f["nl_diff_avg"] if pd.notna(f["nl_diff_avg"]) else np.nan
    if df["has_is_real"].iloc[0] and not f["is_real"]:
        actual = np.nan  # is_real = False 的值視為假設值，不當實際值

    rows = []
    for m in ref_midx + [t]:
        row = {"基準月": C.midx_to_ym(case["asof"]), "horizon": h, "目標月": C.midx_to_ym(t),
               "用途": "目標月" if m == t else "過去資訊", "年月": C.midx_to_ym(m)}
        for c in NUM_COLS:
            row[c] = (np.nan if (m == t and c == "nl_diff_avg") else df.at[m, c])
        rows.append(row)
    return x, {"actual": actual, "input_rows": rows}, problems, warns


# =============================================================================
# 主程式
# =============================================================================
def dump_db(path):
    from Database import Database

    df = Database().get_input()
    path = resolve(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if path.lower().endswith(".csv"):
        df.to_csv(path, index=False, encoding="utf-8-sig")
    else:
        df.to_excel(path, index=False)
    print(f"已匯出 {len(df)} 列 → {path}（資料庫只讀，未做任何修改）")


def main():
    args = parse_args()
    if args.dump_db:
        dump_db(args.dump_db)
        return

    # ---- 模型資料夾 ----
    model_sets = {}
    for d in args.models:
        path = resolve(d)
        files = C.list_model_files(path)
        if not files:
            sys.exit(f"{path} 裡沒有 h_k.h5 模型檔")
        key = os.path.basename(os.path.normpath(d))
        label = DEFAULT_LABELS.get(os.path.normpath(d), key)
        model_sets[label] = files
    horizons = sorted({h for files in model_sets.values() for h in files})

    # ---- 讀參數、決定案例 ----
    df = read_params(resolve(args.input) if not os.path.exists(args.input) else args.input, args.sheet)
    print(f"[參數檔] {args.input}：{C.midx_to_ym(df.midx.min())} ~ {C.midx_to_ym(df.midx.max())}，共 {len(df)} 個月")
    cases = plan_cases(df, args, horizons)

    valid = []
    for c in cases:
        x, info, problems, warns = build_input(df, c)
        tag = f"基準月 {C.midx_to_ym(c['asof'])} / h{c['horizon']} → {C.midx_to_ym(c['target'])}"
        for w in warns:
            print(f"[注意] {tag}：{w}")
        if problems:
            print(f"[略過] {tag}：" + "；".join(problems))
            continue
        c.update(x=x, **info)
        valid.append(c)
    if not valid:
        sys.exit("沒有任何可以預測的月份，請檢查參數檔")
    print(f"[案例] 共 {len(valid)} 筆：" + ", ".join(
        f"h{c['horizon']}→{C.midx_to_ym(c['target'])}" for c in valid[:8]) + (" ..." if len(valid) > 8 else ""))

    # ---- 預測：每個模型資料夾、每個 horizon，30 顆模型各讀一次 ----
    C.setup_tf(args.device)
    preds = {}  # (label, case_idx) -> array of (k, value)
    total = sum(len(files.get(h, [])) for files in model_sets.values() for h in {c["horizon"] for c in valid})
    done = 0
    for label, files in model_sets.items():
        for h in sorted({c["horizon"] for c in valid}):
            idx = [i for i, c in enumerate(valid) if c["horizon"] == h]
            if h not in files:
                print(f"[注意] {label} 沒有 horizon {h} 的模型，略過")
                continue
            X = [np.concatenate([valid[i]["x"][j] for i in idx], axis=0) for j in range(15)]
            for k, path in files[h]:
                p = C.predict(C.load_model(path), X) * 10000
                for i, v in zip(idx, p):
                    preds.setdefault((label, i), []).append((k, os.path.basename(path), float(v)))
                C.clear_session()
                done += 1
                print(f"\r[預測] {round(100 * done / total)}%", end="", flush=True)
    print()

    # ---- 整理結果 ----
    result, detail, inputs = [], [], []
    for i, c in enumerate(valid):
        inputs.extend(c["input_rows"])
        for label in model_sets:
            if (label, i) not in preds:
                continue
            vals = np.array([v for _, _, v in preds[(label, i)]])
            avg, a = vals.mean(), c["actual"]
            result.append({
                "基準月": C.midx_to_ym(c["asof"]),
                "horizon": c["horizon"],
                "目標月": C.midx_to_ym(c["target"]),
                "模型組": label,
                "實際值": a,
                "平均預測": avg,
                "標準差": vals.std(ddof=1) if len(vals) > 1 else np.nan,
                "最小": vals.min(),
                "最大": vals.max(),
                "顆數": len(vals),
                "誤差": avg - a,
                "APE(%)": abs(avg - a) / abs(a) * 100 if pd.notna(a) else np.nan,
            })
            for k, name, v in preds[(label, i)]:
                detail.append({
                    "基準月": C.midx_to_ym(c["asof"]), "horizon": c["horizon"],
                    "目標月": C.midx_to_ym(c["target"]), "模型組": label,
                    "model_name": name.replace(".h5", ""), "nl_diff_avg": v,
                })
    result = pd.DataFrame(result)
    detail = pd.DataFrame(detail)
    inputs = pd.DataFrame(inputs)

    # 新舊對照：一列一個 (基準月, horizon, 目標月)
    keys = ["基準月", "horizon", "目標月"]
    compare = result[keys + ["實際值"]].drop_duplicates(keys).set_index(keys)
    for label in model_sets:
        s = result[result["模型組"] == label].set_index(keys)
        compare[f"{label}_平均"] = s["平均預測"]
        compare[f"{label}_標準差"] = s["標準差"]
        compare[f"{label}_APE(%)"] = s["APE(%)"]
    labels = list(model_sets)
    if len(labels) >= 2:
        compare[f"{labels[1]}-{labels[0]}"] = compare[f"{labels[1]}_平均"] - compare[f"{labels[0]}_平均"]
    compare = compare.reset_index()

    # 摘要（只有有實際值的月份）
    summary = []
    scored = result[result["實際值"].notna()]
    for scope, sub in [("全部", scored)] + [(f"horizon {h}", scored[scored.horizon == h]) for h in horizons]:
        for label in model_sets:
            s = sub[sub["模型組"] == label]
            if len(s):
                summary.append({"範圍": scope, "模型組": label, **C.metrics(s["實際值"], s["平均預測"])})
    summary = pd.DataFrame(summary)

    # ---- 印出 ----
    pd.set_option("display.width", 200)
    pd.set_option("display.unicode.east_asian_width", True)
    print("\n=== 新舊對照（單位 MW；平均、標準差為各組全部模型）===")
    print(compare.round(1).to_string(index=False))
    if not summary.empty:
        print("\n=== 摘要（有實際值的月份）===")
        print(summary.round(3).to_string(index=False))

    out = args.out or os.path.join(C.ROOT, "logs", f"simulation_{datetime.now():%Y%m%d_%H%M%S}.xlsx")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with pd.ExcelWriter(out) as w:
        result.to_excel(w, sheet_name="執行結果", index=False)
        compare.to_excel(w, sheet_name="新舊對照", index=False)
        if not summary.empty:
            summary.to_excel(w, sheet_name="摘要", index=False)
        detail.to_excel(w, sheet_name="執行明細", index=False)
        inputs.to_excel(w, sheet_name="輸入參數", index=False)
    print(f"\n結果 → {out}")


if __name__ == "__main__":
    main()
