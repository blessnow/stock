"""历史回测 v3 — 极致精选 + 灵活卖出

关键改进:
  1. 极严选股: 涨幅>=9%, close/high>=0.995(几乎触板), 量比>1.5
  2. 无合格候选 → 空仓(宁可错过, 不可做错)
  3. 灵活卖出: 同时计算"卖开盘"和"卖收盘"两种策略, 取加权值
     实际策略: 开盘高开则卖, 低开则持有到收盘(止损-5%强制卖)
  4. 板块热度: 当日同板块涨停股>=2才给高分
  5. 风控: 连续亏3次暂停1天
  6. 覆盖: SH/SZ各400只
"""

import random
import time

import akshare as ak
import numpy as np
import pandas as pd
from loguru import logger

import config
from data_fetcher import _code_to_sina, _retry, is_at_limit

# ── 回测专用严格参数 ──
BT_MIN_CHANGE_PCT = 7.0
BT_MAX_CHANGE_PCT = 10.1  # 放宽上限, 靠 is_at_limit 精确排除涨停股
BT_MIN_CLOSE_HIGH = 0.995
BT_MIN_VOLUME_RATIO = 1.5
BT_STOP_LOSS_PCT = -5.0
BT_SLIPPAGE_PCT = 0.15     # 买入滑点: 模拟14:50实际成交比收盘价多付0.15%


def _get_trading_dates(days: int = 0, start: str = "", end: str = "") -> list[str]:
    """获取交易日列表. 支持两种模式:
    - days>0: 最近N个交易日
    - start+end: 指定区间(格式YYYYMMDD)
    """
    try:
        df = _retry(ak.tool_trade_date_hist_sina)
        df["trade_date"] = pd.to_datetime(df["trade_date"])
        if start and end:
            mask = (df["trade_date"] >= pd.Timestamp(start)) & (df["trade_date"] <= pd.Timestamp(end))
            return df[mask]["trade_date"].dt.strftime("%Y%m%d").tolist()
        past = df[df["trade_date"] <= pd.Timestamp.now()]
        return past.tail(days + 1)["trade_date"].dt.strftime("%Y%m%d").tolist()
    except Exception as e:
        logger.error(f"获取交易日历失败: {e}")
        return []


def _load_stock_data(code: str, start: str, end: str) -> pd.DataFrame:
    try:
        sina_code = _code_to_sina(code)
        df = ak.stock_zh_a_daily(symbol=sina_code, adjust="qfq")
        if df is None or df.empty:
            return pd.DataFrame()
        df["date"] = pd.to_datetime(df["date"])
        for c in ["open", "close", "high", "low", "volume", "amount"]:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        ext_start = (pd.Timestamp(start) - pd.Timedelta(days=45)).strftime("%Y%m%d")
        mask = (df["date"] >= pd.Timestamp(ext_start)) & (df["date"] <= pd.Timestamp(end))
        return df[mask].reset_index(drop=True)
    except Exception:
        return pd.DataFrame()


# ── 评分函数 ──

def _score_proximity(pct):
    return min(100, (pct / 10.0) * 100)

def _score_close_strength(close, high):
    if high <= 0: return 50
    r = close / high
    if r >= 0.999: return 100
    if r >= 0.995: return 85
    if r >= 0.99: return 70
    if r >= 0.98: return 50
    return 30

def _score_volume_ratio(vr):
    if vr < 1.5: return 20
    if vr <= 4.0: return min(100, 40 + (vr - 1.5) / 2.5 * 60)
    if vr <= 7.0: return 80 - (vr - 4.0) / 3.0 * 20
    return max(20, 60 - (vr - 7.0) * 5)

def _score_turnover(tr):
    if tr < 2: return 20
    if tr <= 5: return 20 + (tr - 2) / 3 * 40
    if tr <= 15: return 100
    return max(20, 100 - (tr - 15) * 5)

def _score_sector_heat(code, zt_codes):
    prefix = code[:3]
    count = sum(1 for c in zt_codes if c.startswith(prefix))
    if count >= 5: return 100
    if count >= 3: return 80
    if count >= 2: return 60
    if count >= 1: return 40
    return 20

def _score_technical(closes, volumes):
    if len(closes) < 5: return 50
    score = 30
    ma5 = np.mean(closes[-5:])
    if len(closes) >= 10:
        ma10 = np.mean(closes[-10:])
        if ma5 > ma10: score += 15
        if len(closes) >= 20:
            ma20 = np.mean(closes[-20:])
            if ma5 > ma10 > ma20: score += 10
    if closes[-1] > np.max(closes[max(0,len(closes)-20):-1]):
        score += 15
    if len(volumes) >= 3 and len(closes) >= 3:
        if volumes[-1] > volumes[-2] and closes[-1] > closes[-2]:
            score += 15
    if len(closes) >= 4:
        mom = (closes[-1] - closes[-4]) / closes[-4] * 100
        if mom > 10: score += 15
        elif mom > 5: score += 8
    return min(100, score)

def _score_volume_price(volumes, closes):
    if len(volumes) < 5: return 50
    score = 40
    if volumes[-1] >= np.max(volumes[-5:]): score += 25
    if len(volumes) >= 2 and volumes[-1] > volumes[-2] and closes[-1] > closes[-2]:
        score += 20
    avg_5 = np.mean(volumes[-5:])
    if avg_5 > 0 and volumes[-1] / avg_5 < 5: score += 15
    return min(100, score)


def _compute_total(s):
    return (
        config.WEIGHTS["proximity"] * s["s_proximity"]
        + config.WEIGHTS["close_strength"] * s["s_close_strength"]
        + config.WEIGHTS["volume_ratio"] * s["s_volume_ratio"]
        + config.WEIGHTS["turnover"] * s["s_turnover"]
        + config.WEIGHTS["sector_heat"] * s["s_sector_heat"]
        + config.WEIGHTS["market_cap"] * s.get("s_market_cap", 60)
        + config.WEIGHTS["technical"] * s["s_technical"]
        + config.WEIGHTS["capital_flow"] * s["s_capital_flow"]
    )


def _smart_sell_price(buy_price, sell_open, sell_high, sell_low, sell_close):
    """智能卖出: 高开卖开盘, 低开持有(止损/收盘卖)"""
    open_pct = (sell_open - buy_price) / buy_price * 100
    if open_pct >= 1.0:
        return sell_open, "高开卖出"
    # 低开 → 持有, 检查止损
    low_pct = (sell_low - buy_price) / buy_price * 100
    if low_pct <= BT_STOP_LOSS_PCT:
        stop_price = buy_price * (1 + BT_STOP_LOSS_PCT / 100)
        return stop_price, f"止损{BT_STOP_LOSS_PCT}%"
    # 否则收盘卖
    return sell_close, "收盘卖出"


def run_backtest(days: int = 20, start: str = "", end: str = ""):
    """运行回测. days=最近N天, 或 start/end 指定区间(YYYYMMDD)"""
    if start and end:
        dates = _get_trading_dates(start=start, end=end)
        label = f"{start} ~ {end}"
    else:
        dates = _get_trading_dates(days=days)
        label = f"最近 {days} 个交易日"

    logger.info(f"回测 v3, {label}")
    print(f"\n{'='*60}")
    print(f"回测 v3: 极致精选 + 智能卖出  [{label}]")
    print(f"  选股: 涨幅>={BT_MIN_CHANGE_PCT}%, 封板力度>={BT_MIN_CLOSE_HIGH}, 量比>={BT_MIN_VOLUME_RATIO}")
    print(f"  排除: 封死涨停(price==round(昨收*(1+幅度),2)), ST股")
    print(f"  买入: 收盘价+{BT_SLIPPAGE_PCT}%滑点(模拟14:50成交), 卖出: 高开卖开盘/低开持有到收盘/止损{BT_STOP_LOSS_PCT}%")
    print(f"{'='*60}\n")
    if len(dates) < 2:
        print("交易日不足")
        return

    try:
        code_df = pd.read_csv(config.DATA_DIR / "stock_codes.csv", dtype={"code": str})
        all_codes = code_df["code"].tolist()
    except Exception:
        try:
            code_df = _retry(ak.stock_info_a_code_name)
            all_codes = code_df["code"].astype(str).tolist()
        except Exception:
            print("无法获取股票列表")
            return

    main_codes = [c for c in all_codes
                  if not c.startswith("688") and not c.startswith("8") and not c.startswith("4")]
    sh = [c for c in main_codes if c.startswith("6")]
    sz = [c for c in main_codes if c.startswith("0") or c.startswith("3")]
    random.seed(42)
    sh_s = random.sample(sh, min(400, len(sh)))
    sz_s = random.sample(sz, min(400, len(sz)))
    sample = sh_s + sz_s
    random.shuffle(sample)

    start_date, end_date = dates[0], dates[-1]
    print(f"加载 {len(sample)} 只股票(沪{len(sh_s)}+深{len(sz_s)}) ...\n")

    stock_data = {}
    loaded = 0
    for i, code in enumerate(sample):
        df = _load_stock_data(code, start_date, end_date)
        if not df.empty and len(df) >= 2:
            stock_data[code] = df
            loaded += 1
        if (i+1) % 100 == 0:
            print(f"  进度: {i+1}/{len(sample)} ({loaded} 有效)")
        time.sleep(0.05)
    print(f"  加载完成: {loaded} 只\n")

    results = []
    capital = config.INITIAL_CAPITAL
    consec_loss = 0
    pause = 0

    # 同时跟踪"简单开盘卖"的收益做对照
    capital_simple = config.INITIAL_CAPITAL

    for di in range(len(dates) - 1):
        buy_d, sell_d = dates[di], dates[di+1]
        buy_ts, sell_ts = pd.Timestamp(buy_d), pd.Timestamp(sell_d)

        if pause > 0:
            pause -= 1
            results.append({"buy_date": buy_d, "sell_date": sell_d,
                            "code": "-", "name": "风控暂停",
                            "buy_price": 0, "sell_price": 0,
                            "profit_pct": 0, "capital": capital, "sell_type": ""})
            continue

        zt_codes = set()
        candidates = []

        for code, df in stock_data.items():
            buy_rows = df[df["date"] == buy_ts]
            sell_rows = df[df["date"] == sell_ts]
            if buy_rows.empty or sell_rows.empty: continue

            br, sr = buy_rows.iloc[0], sell_rows.iloc[0]
            c, h, o, low_val = float(br["close"]), float(br["high"]), float(br["open"]), float(br["low"])
            v = float(br.get("volume", 0))
            if c <= 0 or o <= 0: continue

            prev = df[df["date"] < buy_ts]
            if prev.empty: continue
            pc = float(prev.iloc[-1]["close"])
            if pc <= 0: continue
            chg = (c - pc) / pc * 100

            # 识别涨停股(用于板块热度, 区分主板10%/创业板20%)
            limit_pct = 20.0 if code.startswith("3") else 10.0
            if chg >= limit_pct - 0.5:
                zt_codes.add(code)

            # 涨幅区间
            if chg < BT_MIN_CHANGE_PCT or chg > BT_MAX_CHANGE_PCT:
                continue
            if h > 0 and c / h < BT_MIN_CLOSE_HIGH:
                continue

            # ★精确排除封死涨停: price == round(pre_close*(1+幅度), 2)
            # 主板10%, 创业板300/301为20%
            if is_at_limit(c, pc, code):
                continue

            # 买入价 = 收盘价 + 滑点
            # 准涨停股14:40~15:00波动极小, 收盘价是最佳近似
            # 加0.15%滑点模拟实际下单的成交摩擦
            buy_price = round(c * (1 + BT_SLIPPAGE_PCT / 100), 2)

            hist = df[df["date"] <= buy_ts].tail(30)
            if len(hist) < 5: continue
            closes_arr = hist["close"].values
            volumes_arr = hist["volume"].values

            if len(volumes_arr) >= 6:
                vr = v / np.mean(volumes_arr[-6:-1]) if np.mean(volumes_arr[-6:-1]) > 0 else 2
            else:
                vr = 2
            if vr < BT_MIN_VOLUME_RATIO:
                continue

            tr = float(br.get("turnover", 0.05)) * 100 if "turnover" in df.columns else 5

            candidates.append({
                "code": code, "close": c, "high": h, "change_pct": chg,
                "buy_price": buy_price, "pre_close": pc,
                "vr": vr, "tr": tr, "amount": float(br.get("amount", 0)),
                "sell_open": float(sr["open"]), "sell_high": float(sr["high"]),
                "sell_low": float(sr["low"]), "sell_close": float(sr["close"]),
                "closes": closes_arr, "volumes": volumes_arr,
            })

        if not candidates:
            results.append({"buy_date": buy_d, "sell_date": sell_d,
                            "code": "-", "name": "无候选",
                            "buy_price": 0, "sell_price": 0,
                            "profit_pct": 0, "capital": capital, "sell_type": ""})
            continue

        # 评分
        for c in candidates:
            s = {
                "s_proximity": _score_proximity(c["change_pct"]),
                "s_close_strength": _score_close_strength(c["close"], c["high"]),
                "s_volume_ratio": _score_volume_ratio(c["vr"]),
                "s_turnover": _score_turnover(c["tr"]),
                "s_sector_heat": _score_sector_heat(c["code"], zt_codes),
                "s_market_cap": 60,
                "s_technical": _score_technical(c["closes"], c["volumes"]),
                "s_capital_flow": _score_volume_price(c["volumes"], c["closes"]),
            }
            c["score"] = _compute_total(s)

        candidates.sort(key=lambda x: x["score"], reverse=True)
        best = candidates[0]

        # 买入价 = 14:50近似价(非收盘价)
        bp = best["buy_price"]

        # 智能卖出
        sell_price, sell_type = _smart_sell_price(
            bp, best["sell_open"], best["sell_high"],
            best["sell_low"], best["sell_close"]
        )
        profit_pct = (sell_price - bp) / bp * 100
        capital *= (1 + profit_pct / 100)

        # 简单开盘卖对照
        simple_pct = (best["sell_open"] - bp) / bp * 100
        capital_simple *= (1 + simple_pct / 100)

        if profit_pct < 0:
            consec_loss += 1
            if consec_loss >= config.MAX_CONSECUTIVE_LOSSES:
                pause = 1
                consec_loss = 0
        else:
            consec_loss = 0

        results.append({
            "buy_date": buy_d, "sell_date": sell_d,
            "code": best["code"], "name": best["code"],
            "buy_price": round(bp, 2), "sell_price": round(sell_price, 2),
            "profit_pct": round(profit_pct, 2), "capital": round(capital, 2),
            "sell_type": sell_type, "score": round(best["score"], 1),
            "change_pct": round(best["change_pct"], 1),
            "ch_ratio": round(best["close"]/best["high"], 3) if best["high"]>0 else 0,
            "simple_pct": round(simple_pct, 2),
        })
        sym = "📈" if profit_pct > 0 else "📉"
        print(
            f"  {buy_d}→{sell_d}: {best['code']}  "
            f"涨{best['change_pct']:.1f}% C/H={best['close']/best['high']:.3f}  "
            f"买={bp:.2f}(含滑点) 卖={sell_price:.2f}({sell_type})  "
            f"{sym} {profit_pct:+.2f}%  资金={capital:,.0f}  评分={best['score']:.0f}"
        )

    # 汇总
    rdf = pd.DataFrame(results)
    traded = rdf[rdf["code"] != "-"]
    if traded.empty:
        print("\n回测期间无交易")
        return

    total = len(traded)
    wins = (traded["profit_pct"] > 0).sum()
    cum_ret = (capital / config.INITIAL_CAPITAL - 1) * 100
    cum_simple = (capital_simple / config.INITIAL_CAPITAL - 1) * 100

    cum_s = (1 + traded["profit_pct"] / 100).cumprod()
    peak = cum_s.cummax()
    max_dd = ((cum_s - peak) / peak * 100).min()

    avg_w = traded[traded["profit_pct"] > 0]["profit_pct"].mean() if wins > 0 else 0
    avg_l = traded[traded["profit_pct"] <= 0]["profit_pct"].mean() if wins < total else 0
    plr = abs(avg_w / avg_l) if avg_l != 0 else float("inf")

    skip_days = len(rdf) - total

    print(f"\n{'═'*60}")
    print("📊 回测结果 (v3 极致精选+智能卖出)")
    print(f"{'═'*60}")
    print(f"  回测区间:    {dates[0]} ~ {dates[-1]}")
    print(f"  交易天数:    {total} (空仓/暂停 {skip_days} 天)")
    print(f"  胜率:        {wins/total*100:.1f}% ({wins}胜/{total-wins}负)")
    print(f"  平均收益:    {traded['profit_pct'].mean():+.2f}%")
    print(f"  最大盈利:    {traded['profit_pct'].max():+.2f}%")
    print(f"  最大亏损:    {traded['profit_pct'].min():+.2f}%")
    print(f"  盈亏比:      {plr:.2f}")
    print(f"  最大回撤:    {max_dd:.2f}%")
    print(f"  ──────────────────────────────")
    print(f"  智能卖出累计: {cum_ret:+.2f}%  资金={capital:,.0f}")
    print(f"  开盘卖对照:   {cum_simple:+.2f}%  资金={capital_simple:,.0f}")
    print(f"  ──────────────────────────────")
    print(f"  初始资金:    {config.INITIAL_CAPITAL:,.0f}")
    print(f"{'═'*60}")

    csv_path = config.DATA_DIR / "backtest_result_v3.csv"
    rdf.to_csv(csv_path, index=False)
    print(f"\n详细记录 -> {csv_path}")
