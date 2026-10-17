# -*- coding: utf-8 -*-
"""
rolling_update_wf.py
例行滾動更新：以 model/ 的舊權重為起點，加入新資料微調，產出挑戰者模型 model_challenger/。
model/（上線中的模型）只會被讀取，不會被修改。

------------------------------------------------------------------------------
評估基準：horizon 1
------------------------------------------------------------------------------
業務上只使用「下月預測」= horizon 1 的模型（1_k.h5），因此選 N、判斷要不要更新，
一律只看 horizon 1。horizon 2 的模型（2_k.h5）仍會用同一個 N 一起更新，
因為 NLD_main.pred() 會讀取它；它不參與任何決策。

------------------------------------------------------------------------------
做法
------------------------------------------------------------------------------
訓練資料（以下都指「目標月」，也就是模型要預測的那個月）：
  舊資料 (replay)：--replay-start ~ --update-start 前一個月，sample weight = 1
                   作用：避免模型只看少量新資料而忘記原本學到的季節性
  新資料         ：--update-start ~ --update-end，sample weight = --recent-weight

唯一要決定的參數是「訓練步數 N」（學習率固定，不做 early stopping）。
N 用 walk-forward 決定，模擬「每個月滾動一次、預測下一個沒看過的月份」：

  例：新資料 2025-12 ~ 2026-07（horizon 1）
    假設最後實際月是 2025-12 → 用 舊資料 + 2025-12      訓練 → 預測 2026-02
    假設最後實際月是 2026-01 → 用 舊資料 + 2025-12~01   訓練 → 預測 2026-03
    ...
    假設最後實際月是 2026-05 → 用 舊資料 + 2025-12~05   訓練 → 預測 2026-07
  （horizon 1 在最後實際月 L 時預測 L+2，與正式預測 pred() 相同）

  每個起點都從舊權重開始訓練，並在第 0、10、20 … 步各記錄一次預測。
  第 0 步 = 完全不更新（舊模型），一定是候選之一。
  每個 N 的分數 = 30 顆模型平均後的預測，對所有 walk-forward 月份的 MAPE。
  選分數最低的 N；若有幾個 N 的分數差距在 --tie-tol 以內，選步數最少的（改動越少越保守）。

  如果選出來的 N = 0（不更新最好），腳本會停下來，不產出挑戰者模型。

正式訓練：每顆模型從舊權重開始，用 舊資料 + 全部新資料 訓練 N 步，存到 model_challenger/。
同時寫入 model_challenger/manifest.json，記錄資料期間與參數；benchmark.py 會讀它檢查
測試期有沒有跟訓練期重疊。

------------------------------------------------------------------------------
速度
------------------------------------------------------------------------------
所有 h_k.h5 的架構相同，所以只建立「一個」模型物件與「一個」編譯好的訓練函式，
每次訓練前把權重換成該顆模型的權重、把 Adam 的狀態歸零即可。
（舊版每次都重新載入模型、重新編譯，計算圖不斷累積，所以越跑越慢。）
啟動時會逐顆確認「換權重後的預測」與「原始檔案的預測」一致，避免權重對錯層。

------------------------------------------------------------------------------
使用方式（在專案根目錄）
------------------------------------------------------------------------------
  # 驗證流程：訓練到 2026-07，之後用 benchmark.py 拿 2026-08 以後的實際值比較
  uv run rolling_update_wf.py

  # 只看 walk-forward 的結果，不做正式訓練
  uv run rolling_update_wf.py --wf-only

  # 直接指定 N（例如沿用上次 walk-forward 選出的值），跳過 walk-forward
  uv run rolling_update_wf.py --steps 10 --overwrite

  # 正式滾動到最新
  uv run rolling_update_wf.py --update-end 2026-09 --steps 10 --overwrite

輸出
  model_challenger/h_k.h5、model_challenger/manifest.json
  logs/wf_scores_時間.csv     每個候選 N 的分數（拿來說明 N 怎麼選的）
  logs/wf_detail_時間.csv     每個 walk-forward 月份、每個 N 的預測明細
  logs/rolling_log_時間.csv   正式訓練每顆模型的紀錄
"""

import argparse
import json
import os
import shutil
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd

import nld_common as C

DEFAULT_CANDIDATES = "0,10,20,40,80,150,300"
EVAL_HORIZON = 1  # 業務只用下月預測


def parse_args():
    ap = argparse.ArgumentParser(description="NLD 滾動更新（walk-forward 決定訓練步數，以 horizon 1 為準）")
    ap.add_argument("--replay-start", default="2023-11", help="舊資料起始目標月；設為空字串表示不用舊資料")
    ap.add_argument("--update-start", default="2025-12", help="新資料起始目標月（= 舊模型沒看過的第一個月）")
    ap.add_argument("--update-end", default="2026-07", help="新資料結束目標月；之後的月份留給 benchmark 當測試")
    ap.add_argument("--recent-weight", type=float, default=2.0, help="新資料的 sample weight（舊資料 = 1）")
    ap.add_argument("--lr", type=float, default=1e-4, help="學習率（Adam），固定不調")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--candidates", default=DEFAULT_CANDIDATES, help="候選訓練步數，逗號分隔；0 會自動加入")
    ap.add_argument("--tie-tol", type=float, default=0.05, help="MAPE 差距在此範圍內(百分點)視為相同，選步數少的")
    ap.add_argument("--min-new", type=int, default=1, help="walk-forward 起點至少要有幾個月新資料")
    ap.add_argument("--steps", type=int, default=None, help="直接指定 N，跳過 walk-forward")
    ap.add_argument("--wf-only", action="store_true", help="只跑 walk-forward，不做正式訓練")
    ap.add_argument("--source", choices=["xlsx", "db"], default="xlsx")
    ap.add_argument("--xlsx", default=C.DEFAULT_XLSX)
    ap.add_argument("--base-dir", default=os.path.join(C.ROOT, "model"), help="起始權重（上線中的模型，只讀）")
    ap.add_argument("--out-dir", default=os.path.join(C.ROOT, "model_challenger"))
    ap.add_argument("--overwrite", action="store_true", help="out-dir 已存在時覆蓋")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", choices=["cpu", "gpu"], default="cpu")
    return ap.parse_args()


# =============================================================================
# 訓練器：一個模型物件 + 一個編譯好的訓練步驟，重複使用
# =============================================================================
class Trainer:
    def __init__(self, template_path, lr, batch_size):
        import keras
        import tensorflow as tf

        self.tf = tf
        self.batch_size = batch_size
        self.model = C.load_model(template_path)
        self.vars = self.model.trainable_variables
        self.opt = keras.optimizers.Adam(learning_rate=lr)
        self.opt.build(self.vars)
        # 記住 Adam 剛建立時的狀態（步數 0、動量 0、學習率），每次訓練前還原
        self.opt_init = [v.numpy().copy() for v in self.opt.variables]
        self.weights = {}  # 路徑 -> 權重

        model, opt, tvars = self.model, self.opt, self.vars

        @tf.function(reduce_retracing=True)
        def train_step(xs, y, w):
            with tf.GradientTape() as tape:
                p = tf.reshape(model(list(xs), training=True), [-1])
                loss = tf.reduce_mean(w * tf.square(y - p))  # 加權 MSE（同 Keras 的 sample_weight）
            grads = tape.gradient(loss, tvars)
            opt.apply_gradients(zip(grads, tvars))
            return loss

        self.train_step = train_step

    def register(self, path, X_probe):
        """讀入一顆模型的權重，並確認換到共用模型後預測完全一致"""
        import gc

        m = C.load_model(path)
        w = m.get_weights()
        ref = C.predict(m, X_probe)
        del m
        gc.collect()
        self.model.set_weights(w)
        got = C.predict(self.model, X_probe)
        if not np.allclose(ref, got, rtol=0, atol=1e-6):
            sys.exit(f"{os.path.basename(path)} 的架構與其他模型不同，無法共用訓練器（最大差 {np.abs(ref-got).max():.2e}）")
        self.weights[path] = w

    def reset(self, path):
        self.model.set_weights(self.weights[path])
        for v, init in zip(self.opt.variables, self.opt_init):
            v.assign(init)

    def run(self, path, X, y, w, steps_list, seed, X_eval=None):
        """
        從 path 的原始權重開始訓練，在 steps_list 的每個步數記錄 X_eval 的預測。
        回傳 {步數: 預測}；訓練完成後 self.model 就是最後一個步數的模型。
        """
        self.reset(path)
        steps_list = sorted(set(steps_list))
        bs = self.batch_size
        rng = np.random.default_rng(seed)
        total = steps_list[-1] * bs
        if total > 0:
            reps = int(np.ceil(total / len(y)))
            idx = np.concatenate([rng.permutation(len(y)) for _ in range(reps)])[:total]
        preds, done = {}, 0
        for s in steps_list:
            while done < s:
                b = idx[done * bs : (done + 1) * bs]
                self.train_step(tuple(a[b] for a in X), y[b], w[b])
                done += 1
            if X_eval is not None:
                preds[s] = C.predict(self.model, X_eval)
        return preds

    def save(self, path):
        tmp = os.path.join(os.path.dirname(path), ".tmp_" + os.path.basename(path))
        self.model.save(tmp)
        os.replace(tmp, path)


# =============================================================================
# 主流程
# =============================================================================
def main():
    args = parse_args()
    t_start = time.time()
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    elapsed = lambda: f"{(time.time() - t_start) / 60:.1f} 分"

    # ---- 期間檢查 ----
    u_start, u_end = C.ym_to_midx(args.update_start), C.ym_to_midx(args.update_end)
    r_start = C.ym_to_midx(args.replay_start) if args.replay_start else None
    if u_end < u_start:
        sys.exit("--update-end 必須晚於或等於 --update-start")
    if r_start is not None and r_start >= u_start:
        sys.exit("--replay-start 必須早於 --update-start")
    if os.path.abspath(args.base_dir) == os.path.abspath(args.out_dir):
        sys.exit("--out-dir 不可以和 --base-dir 相同（不能覆寫上線中的模型）")

    df = C.load_df(args.source, args.xlsx)
    last_real = C.last_real_midx(df)
    print(f"[資料] {args.source}：{C.midx_to_ym(df.midx.min())} ~ {C.midx_to_ym(df.midx.max())}，"
          f"最後實際月 {C.midx_to_ym(last_real)}")
    if u_end > last_real:
        sys.exit(f"--update-end {args.update_end} 還沒有實際值（最後實際月 {C.midx_to_ym(last_real)}）")

    models = C.list_model_files(args.base_dir)
    if EVAL_HORIZON not in models:
        sys.exit(f"{args.base_dir} 裡沒有 horizon {EVAL_HORIZON} 的模型（{EVAL_HORIZON}_k.h5）")
    n_models = sum(len(v) for v in models.values())

    if not args.wf_only and os.path.exists(args.out_dir) and not args.overwrite:
        sys.exit(f"{args.out_dir} 已存在。確定要重做請加 --overwrite")

    # ---- 每個 horizon 的訓練資料 ----
    data = {}
    for h in models:
        X_rep, y_rep, m_rep = (None, np.array([], "float32"), [])
        if r_start is not None:
            X_rep, y_rep, m_rep = C.build_dataset(df, r_start, u_start - 1, h)
        X_new, y_new, m_new = C.build_dataset(df, u_start, u_end, h)
        if X_new is None:
            sys.exit(f"horizon {h}：新資料期間沒有可用樣本")
        data[h] = dict(X_rep=X_rep, y_rep=y_rep, m_rep=m_rep, X_new=X_new, y_new=y_new, m_new=m_new)
        rng_txt = lambda ms: f"{C.midx_to_ym(ms[0])}~{C.midx_to_ym(ms[-1])}" if ms else "-"
        print(f"[horizon {h}] 舊資料 {len(m_rep)} 筆 ({rng_txt(m_rep)})，新資料 {len(m_new)} 筆 ({rng_txt(m_new)})")

    def train_set(h, last_new_midx):
        """舊資料 + 新資料中目標月 <= last_new_midx 的部分"""
        d = data[h]
        keep = np.array([m <= last_new_midx for m in d["m_new"]])
        X = C.concat_X(d["X_rep"], C.subset_X(d["X_new"], np.where(keep)[0]))
        y = np.concatenate([d["y_rep"], d["y_new"][keep]]).astype("float32")
        w = np.concatenate([np.ones(len(d["y_rep"])), np.full(keep.sum(), args.recent_weight)]).astype("float32")
        return X, y, w

    # ---- 建立共用訓練器，讀入所有模型權重並逐顆驗證 ----
    C.setup_tf(args.device)
    os.makedirs(os.path.join(C.ROOT, "logs"), exist_ok=True)
    first_path = models[EVAL_HORIZON][0][1]
    trainer = Trainer(first_path, args.lr, args.batch_size)
    for h, files in models.items():
        probe = data[h]["X_new"]
        for _, path in files:
            trainer.register(path, probe)
    print(f"[模型] 已讀入並驗證 {n_models} 顆模型的權重（{elapsed()}）")

    # =========================================================================
    # Step 1：walk-forward 決定 N（只看 horizon 1）
    # =========================================================================
    h = EVAL_HORIZON
    wf_scores = None
    if args.steps is None:
        cands = sorted({0} | {int(s) for s in args.candidates.split(",") if s.strip()})
        # 起點：最後實際月 L；評估目標月 t = L + h + 1，t 不能超過 update_end
        plan = [(L, L + h + 1) for L in range(u_start + args.min_new - 1, u_end - h)
                if (L + h + 1) in data[h]["m_new"]]
        if not plan:
            sys.exit("新資料太短，排不出任何 walk-forward 起點")
        files = models[h]
        print(f"\n[Step 1] walk-forward（horizon {h}）：{len(plan)} 個起點 × {len(files)} 顆 = "
              f"{len(plan) * len(files)} 次訓練，候選步數 {cands}")
        print(f"  評估月份：{', '.join(C.midx_to_ym(t) for _, t in plan)}")

        rows = []
        for i, (L, t) in enumerate(plan, 1):
            t0 = time.time()
            X, y, w = train_set(h, L)
            j = data[h]["m_new"].index(t)
            X_eval = C.subset_X(data[h]["X_new"], [j])
            actual = float(data[h]["y_new"][j]) * 10000
            per_step = {s: [] for s in cands}
            for k, path in files:
                preds = trainer.run(path, X, y, w, cands, args.seed + h * 1000 + k, X_eval)
                for s in cands:
                    per_step[s].append(float(preds[s][0]) * 10000)
            for s in cands:
                p = np.array(per_step[s])
                rows.append({
                    "horizon": h,
                    "last_real": C.midx_to_ym(L),
                    "target_ym": C.midx_to_ym(t),
                    "steps": s,
                    "n_train": len(y),
                    "actual": actual,
                    "pred_avg": p.mean(),
                    "pred_sd": p.std(ddof=1),
                    "APE(%)": abs(p.mean() - actual) / abs(actual) * 100,
                })
            print(f"  [{i}/{len(plan)}] 預測 {C.midx_to_ym(t)}（訓練 {len(y)} 筆）完成，"
                  f"本起點 {time.time() - t0:.0f} 秒，累計 {elapsed()}")

        wf_detail = pd.DataFrame(rows)
        wf_detail.to_csv(os.path.join(C.ROOT, "logs", f"wf_detail_{stamp}.csv"), index=False, encoding="utf-8-sig")

        score_rows = []
        for s in cands:
            sub = wf_detail[wf_detail.steps == s]
            score_rows.append({"steps": s, **C.metrics(sub.actual, sub.pred_avg)})
        wf_scores = pd.DataFrame(score_rows)
        base = wf_scores.loc[wf_scores.steps == 0, "MAPE(%)"].iloc[0]
        wf_scores["與不更新差(百分點)"] = wf_scores["MAPE(%)"] - base
        wf_scores.to_csv(os.path.join(C.ROOT, "logs", f"wf_scores_{stamp}.csv"), index=False, encoding="utf-8-sig")

        best = wf_scores["MAPE(%)"].min()
        chosen = int(wf_scores.loc[wf_scores["MAPE(%)"] <= best + args.tie_tol, "steps"].min())
        print(f"\n=== walk-forward 結果（horizon {h}，30 顆平均；steps = 0 就是舊模型不更新）===")
        print(wf_scores.round(3).to_string(index=False))
        print(f"\n最低 MAPE {best:.3f}%；差距 {args.tie_tol} 個百分點以內取步數最少 → N = {chosen}")
        steps = chosen
        if steps == 0:
            print("\n結論：walk-forward 顯示「不更新」最好，不產出挑戰者模型。")
            print("如果仍要更新，可用 --steps 指定步數（但這個選擇沒有資料支持）。")
            return
    else:
        steps = args.steps
        print(f"\n[Step 1] 略過 walk-forward，使用指定的 N = {steps}")

    if args.wf_only:
        print(f"\n--wf-only：到此結束。正式訓練可執行：uv run rolling_update_wf.py --steps {steps} --overwrite")
        return

    # =========================================================================
    # Step 2：正式訓練（舊權重 + 全部新資料，訓練 N 步）→ model_challenger/
    #         horizon 2 也用同一個 N 更新（pred() 會讀它），但不參與決策
    # =========================================================================
    partial = args.out_dir.rstrip("/\\") + ".partial"
    if os.path.exists(partial):
        shutil.rmtree(partial)
    os.makedirs(partial)

    print(f"\n[Step 2] 正式訓練：{n_models} 顆模型 × {steps} 步 → {args.out_dir}")
    logs = []
    for hh, files in models.items():
        X, y, w = train_set(hh, u_end)
        for k, path in files:
            seed = args.seed + hh * 1000 + k
            trainer.run(path, X, y, w, [steps], seed)
            name = os.path.basename(path)
            trainer.save(os.path.join(partial, name))
            logs.append({"model": name, "horizon": hh, "k": k, "steps": steps, "n_train": len(y), "seed": seed})
        print(f"  horizon {hh}：{len(files)} 顆完成（訓練資料 {len(y)} 筆，累計 {elapsed()}）")

    manifest = {
        "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "script": os.path.basename(__file__),
        "base_dir": os.path.relpath(args.base_dir, C.ROOT),
        "data_source": args.source,
        "data_file": os.path.relpath(args.xlsx, C.ROOT) if args.source == "xlsx" else "db",
        "data_md5": C.file_md5(args.xlsx) if args.source == "xlsx" else None,
        "replay": [args.replay_start, C.midx_to_ym(u_start - 1)] if r_start is not None else None,
        "new": [args.update_start, args.update_end],
        "train_end": args.update_end,
        "eval_horizon": EVAL_HORIZON,
        "steps": steps,
        "steps_chosen_by": "walk-forward (horizon 1)" if args.steps is None else "指定 (--steps)",
        "lr": args.lr,
        "batch_size": args.batch_size,
        "recent_weight": args.recent_weight,
        "tie_tol": args.tie_tol,
        "seed": args.seed,
        "wf_scores": wf_scores.round(4).to_dict(orient="records") if wf_scores is not None else None,
    }
    with open(os.path.join(partial, C.MANIFEST_NAME), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    # 全部成功才換上；中途失敗只會留下 .partial 資料夾
    if os.path.exists(args.out_dir):
        shutil.rmtree(args.out_dir)
    os.replace(partial, args.out_dir)

    log_path = os.path.join(C.ROOT, "logs", f"rolling_log_{stamp}.csv")
    pd.DataFrame(logs).to_csv(log_path, index=False, encoding="utf-8-sig")
    print(f"\n完成（{elapsed()}）：{len(logs)} 顆模型 → {args.out_dir}")
    print(f"訓練資料到 {args.update_end}；下一步：uv run benchmark.py")


if __name__ == "__main__":
    main()
