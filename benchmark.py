# -*- coding: utf-8 -*-
"""
benchmark.py
比較「上線中的模型 model/」與「挑戰者模型 model_challenger/」在測試月份的預測誤差。

比較方式
  - 對每個測試月，兩組模型各自預測；每個 horizon 取 30 顆模型的平均（= pred() 的正式預測值）
  - 跟實際值比，算 MAPE、MAE、RMSE
  - 還沒有實際值的月份只列出預測，不計分；實際值出來後重跑即可

測試月份的規則
  - 測試月必須是挑戰者模型「沒訓練過」的月份，否則比較不公平
  - 預設從 model_challenger/manifest.json 的 train_end 下一個月開始，到資料最後一個月
  - 手動指定的測試期如果跟訓練期重疊，會直接中止

判斷規則（要在看結果之前就定好，不要看完結果再改）
  - 只看 horizon 1（業務只使用下月預測）；horizon 2 與「全部」的數字僅供參考
  - 挑戰者的 horizon 1 MAPE <= 上線模型的 horizon 1 MAPE + --margin → 「不劣於」，可以採用
  - 否則 → 「較差」，不採用

使用方式
  uv run benchmark.py
  uv run benchmark.py --test-start 2026-08 --test-end 2026-10
  uv run benchmark.py --margin 0.2

輸出 logs/benchmark_時間.xlsx，四個工作表：
  摘要      兩組模型的 MAPE / MAE / RMSE（全部、各 horizon）
  逐月比較  一列一個月：時間、實績值、舊模型 30 顆預估平均 / 標準差、滾動後模型 30 顆預估平均 / 標準差
  逐月      每個測試月的實際值、兩組的平均預測、30 顆的標準差、誤差、APE（長格式）
  單顆    每顆模型各自的 MAPE（參考用，判斷以 30 顆平均為準）
"""

import argparse
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd

import nld_common as C


def parse_args():
    ap = argparse.ArgumentParser(description="NLD 上線模型 vs 挑戰者模型")
    ap.add_argument("--base-dir", default=os.path.join(C.ROOT, "model"))
    ap.add_argument(
        "--challenger-dir", default=os.path.join(C.ROOT, "model_challenger")
    )
    ap.add_argument(
        "--test-start", default=None, help="預設 = 挑戰者訓練資料最後一個月的下一個月"
    )
    ap.add_argument("--test-end", default=None, help="預設 = 資料最後一個月")
    ap.add_argument(
        "--margin",
        type=float,
        default=0.2,
        help="挑戰者 MAPE 最多可比上線模型高幾個百分點，仍算不劣於",
    )
    ap.add_argument("--source", choices=["xlsx", "db"], default="xlsx")
    ap.add_argument("--xlsx", default=C.DEFAULT_XLSX)
    ap.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    return ap.parse_args()


def side_by_side(detail):
    """
    把逐月明細轉成一列一個月的對照表：
    horizon、時間、實績值、舊模型平均 / 標準差、滾動後模型平均 / 標準差（各 30 顆）
    """
    labels = {"上線模型": "舊模型", "挑戰者": "滾動後模型"}
    rows = []
    for (h, m), g in detail.groupby(["horizon", "目標月"], sort=True):
        g = g.set_index("模型組")
        row = {"horizon": h, "時間": m, "實績值": g["實際值"].iloc[0]}
        for name, label in labels.items():
            has = name in g.index
            row[f"{label}預估平均"] = g.at[name, "平均預測"] if has else np.nan
            row[f"{label}預估標準差"] = g.at[name, "30顆標準差"] if has else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    for d in (args.base_dir, args.challenger_dir):
        if not C.list_model_files(d):
            sys.exit(f"{d} 裡沒有 h_k.h5 模型檔")

    # ---- 決定測試期，並檢查沒有跟訓練期重疊 ----
    manifest = C.read_manifest(args.challenger_dir)
    train_end = C.ym_to_midx(manifest["train_end"]) if manifest else None
    if train_end is None:
        print(
            "[注意] model_challenger/ 沒有 manifest.json，無法檢查測試期是否與訓練期重疊"
        )
        if args.test_start is None:
            sys.exit("沒有 manifest.json 時請用 --test-start 指定測試期")

    df = C.load_df(args.source, args.xlsx)
    t0 = C.ym_to_midx(args.test_start) if args.test_start else train_end + 1
    t1 = C.ym_to_midx(args.test_end) if args.test_end else int(df.midx.max())
    if train_end is not None and t0 <= train_end:
        sys.exit(
            f"測試期 {C.midx_to_ym(t0)} 起，但挑戰者模型訓練到 {manifest['train_end']}，"
            f"兩者重疊。測試期請從 {C.midx_to_ym(train_end + 1)} 以後開始"
        )
    if t1 < t0:
        sys.exit("測試期結束月早於開始月")

    if manifest:
        print(
            f"[挑戰者] 訓練資料 {manifest['new'][0]} ~ {manifest['train_end']}，"
            f"訓練步數 {manifest['steps']}（{manifest['steps_chosen_by']}），建立於 {manifest['created']}"
        )
    print(f"[測試期] {C.midx_to_ym(t0)} ~ {C.midx_to_ym(t1)}")

    # ---- 預測 ----
    C.setup_tf(args.device)
    sets = {"上線模型": args.base_dir, "挑戰者": args.challenger_dir}
    horizons = sorted(
        set(C.list_model_files(args.base_dir))
        | set(C.list_model_files(args.challenger_dir))
    )

    detail, single = [], []
    for h in horizons:
        X, y, months = C.build_dataset(df, t0, t1, h, require_truth=False)
        if X is None:
            continue
        actual = y * 10000  # 沒實際值的月份是 nan
        for name, d in sets.items():
            files = C.list_model_files(d).get(h, [])
            P = []
            for k, path in files:
                p = C.predict(C.load_model(path), X) * 10000
                P.append(p)
                mask = ~np.isnan(actual)
                if mask.any():
                    single.append(
                        {
                            "模型組": name,
                            "model": os.path.basename(path),
                            "horizon": h,
                            "MAPE(%)": C.metrics(actual[mask], p[mask])["MAPE(%)"],
                        }
                    )
                C.clear_session()
            P = np.array(P)  # (顆數, 月數)
            for j, m in enumerate(months):
                a = actual[j]
                detail.append(
                    {
                        "horizon": h,
                        "目標月": C.midx_to_ym(m),
                        "模型組": name,
                        "實際值": a,
                        "平均預測": P[:, j].mean(),
                        "30顆標準差": P[:, j].std(ddof=1),
                        "誤差": P[:, j].mean() - a,
                        "APE(%)": (
                            abs(P[:, j].mean() - a) / abs(a) * 100
                            if not np.isnan(a)
                            else np.nan
                        ),
                    }
                )
    detail = pd.DataFrame(detail)
    single = pd.DataFrame(single)
    compare = side_by_side(detail)

    # ---- 彙總 ----
    scored = detail[detail["實際值"].notna()]
    summary = []
    scopes = [("全部", scored)] + [
        (f"horizon {h}", scored[scored.horizon == h]) for h in horizons
    ]
    for scope, sub in scopes:
        for name in sets:
            s = sub[sub["模型組"] == name]
            if len(s):
                summary.append(
                    {
                        "範圍": scope,
                        "模型組": name,
                        **C.metrics(s["實際值"], s["平均預測"]),
                    }
                )
    summary = pd.DataFrame(summary)

    # ---- 印出 ----
    pd.set_option("display.width", 200)
    pd.set_option("display.unicode.east_asian_width", True)
    no_truth = sorted(set(detail.loc[detail["實際值"].isna(), "目標月"]))
    if no_truth:
        print(f"\n{', '.join(no_truth)} 還沒有實際值，只列預測、不計分")
    print("\n=== 逐月比較（單位 MW；平均、標準差皆為 30 顆模型）===")
    print(compare.round(1).to_string(index=False))

    if summary.empty:
        print("\n測試期還沒有任何實際值，無法比較")
    else:
        print("\n=== 摘要 ===")
        print(summary.round(3).to_string(index=False))
        print(
            f"\n=== 判斷（只看 horizon 1；規則：挑戰者 MAPE <= 上線模型 MAPE + {args.margin} 個百分點 → 不劣於）==="
        )
        for scope in summary["範圍"].unique():
            s = summary[summary["範圍"] == scope].set_index("模型組")
            b, c = s.loc["上線模型", "MAPE(%)"], s.loc["挑戰者", "MAPE(%)"]
            if scope == "horizon 1":
                verdict = "不劣於，可採用" if c <= b + args.margin else "較差，不採用"
                print(
                    f"  [判斷依據 {scope}] 上線模型 {b:.3f}% → 挑戰者 {c:.3f}%（差 {c - b:+.3f}）：{verdict}"
                )
            else:
                print(
                    f"  [僅供參考 {scope}] 上線模型 {b:.3f}% → 挑戰者 {c:.3f}%（差 {c - b:+.3f}）"
                )
        n_months = scored.loc[scored.horizon == 1, "目標月"].nunique()
        print(
            f"\n注意：horizon 1 目前只有 {n_months} 個月有實際值，月份越少，結果越容易受單月天氣影響。"
        )

    os.makedirs(os.path.join(C.ROOT, "logs"), exist_ok=True)
    out = os.path.join(C.ROOT, "logs", f"benchmark_{datetime.now():%Y%m%d_%H%M}.xlsx")
    with pd.ExcelWriter(out) as w:
        summary.to_excel(w, sheet_name="摘要", index=False)
        compare.to_excel(w, sheet_name="逐月比較", index=False)
        detail.to_excel(w, sheet_name="逐月", index=False)
        single.to_excel(w, sheet_name="單顆", index=False)
    print(f"\n結果 → {out}")


if __name__ == "__main__":
    main()
