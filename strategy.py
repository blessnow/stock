"""涨停预判选股策略 — 多因子综合评分 v2

核心改进:
  1. 新增"收盘封板力度"因子(close/high): 收盘价越接近最高价, 说明尾盘买压越强
  2. 涨幅门槛提高到7%(更接近涨停才有次日溢价)
  3. 量价配合纳入评分(替代资金流向)
  4. 技术面增加多日动量判断
"""

import time

import numpy as np
import pandas as pd
from loguru import logger

import config
from data_fetcher import (
    enrich_candidate,
    get_limit_up_from_quotes,
    get_realtime_quotes,
    get_stock_history,
    is_at_limit,
)


def _is_excluded(row: pd.Series) -> bool:
    code = str(row.get("code", ""))
    name = str(row.get("name", ""))
    if config.EXCLUDE_ST and ("ST" in name or "st" in name):
        return True
    if config.EXCLUDE_KC_BJ:
        if code.startswith("688") or code.startswith("8") or code.startswith("4"):
            return True
    price = row.get("price")
    if pd.isna(price) or price is None or price <= 0:
        return True
    return False


def _pre_filter(df: pd.DataFrame, min_chg: float = None) -> pd.DataFrame:
    min_chg = min_chg or config.MIN_CHANGE_PCT
    mask = (
        (df["change_pct"] >= min_chg)
        & (df["change_pct"] <= config.MAX_CHANGE_PCT)
        & (df["price"] > 0)
    )
    # 封板力度: 当前价/最高价 >= 阈值
    if "high" in df.columns:
        valid_high = df["high"] > 0
        close_high_ratio = df["price"] / df["high"].replace(0, 1)
        mask &= (~valid_high) | (close_high_ratio >= config.MIN_CLOSE_HIGH_RATIO)
    filtered = df[mask].copy()
    filtered = filtered[~filtered.apply(_is_excluded, axis=1)]

    # ★排除封死涨停的股票(实盘买不进去)
    # 精确判断: price == round(pre_close * (1+幅度), 2)
    # 幅度: 主板10%, 创业板20%, ST 5%
    if "pre_close" in filtered.columns and not filtered.empty:
        not_sealed = filtered.apply(
            lambda r: not is_at_limit(
                r["price"], r["pre_close"],
                str(r["code"]), str(r.get("name", ""))
            ),
            axis=1,
        )
        sealed_count = (~not_sealed).sum()
        if sealed_count > 0:
            logger.info(f"排除 {sealed_count} 只封死涨停股(实盘买不进)")
        filtered = filtered[not_sealed]

    return filtered.sort_values("change_pct", ascending=False).reset_index(drop=True)


# ── 评分函数(0-100) ──

def _score_proximity(pct: float) -> float:
    return min(100.0, (pct / 10.0) * 100)


def _score_close_strength(price: float, high: float) -> float:
    """收盘封板力度: close/high 越高越好"""
    if high <= 0:
        return 50.0
    ratio = price / high
    if ratio >= 0.995:
        return 100.0
    if ratio >= 0.98:
        return 85.0
    if ratio >= 0.97:
        return 70.0
    if ratio >= 0.95:
        return 50.0
    return 30.0


def _score_volume_ratio(vr: float) -> float:
    if vr < 1.5:
        return 20.0
    if vr <= 5.0:
        return min(100.0, 40 + (vr - 1.5) / 3.5 * 60)
    if vr <= 8.0:
        return 80.0 - (vr - 5.0) / 3.0 * 30
    return max(20.0, 50.0 - (vr - 8.0) * 5)


def _score_turnover(tr: float) -> float:
    if tr < 2:
        return 20.0
    if tr <= 5:
        return 20 + (tr - 2) / 3 * 40
    if tr <= 15:
        return 100.0
    return max(20.0, 100.0 - (tr - 15) * 5)


def _score_sector_heat(code: str, zt_codes: set) -> float:
    prefix = code[:3]
    count = sum(1 for c in zt_codes if c.startswith(prefix))
    return min(100.0, count * 20)


def _score_market_cap(mv_yi: float) -> float:
    if mv_yi <= 0:
        return 60.0
    if mv_yi < 20:
        return 30.0
    if mv_yi <= 50:
        return 60.0
    if mv_yi <= 200:
        return 100.0
    if mv_yi <= 500:
        return 70.0
    return 40.0


def _score_technical_from_hist(hist: pd.DataFrame) -> float:
    """技术面: 均线多头 + 突破前高 + 多日动量"""
    if hist.empty or len(hist) < 10:
        return 50.0
    close = hist["close"].values
    volume = hist["volume"].values
    score = 30.0

    # 均线多头排列
    ma5 = np.mean(close[-5:])
    ma10 = np.mean(close[-10:])
    if len(close) >= 20:
        ma20 = np.mean(close[-20:])
        if ma5 > ma10 > ma20:
            score += 20
        elif ma5 > ma10:
            score += 10
    elif ma5 > ma10:
        score += 12

    # 突破20日新高
    if len(close) > 1 and close[-1] > np.max(close[:-1]):
        score += 15

    # 量价配合: 近3日放量上涨
    if len(volume) >= 3 and len(close) >= 3:
        vol_up = volume[-1] > volume[-2] > volume[-3]
        price_up = close[-1] > close[-2] > close[-3]
        if vol_up and price_up:
            score += 20
        elif vol_up or price_up:
            score += 10

    # 3日涨幅动量
    if len(close) >= 4:
        mom_3d = (close[-1] - close[-4]) / close[-4] * 100
        if mom_3d > 10:
            score += 15
        elif mom_3d > 5:
            score += 8

    return min(100.0, score)


def _score_volume_price(hist: pd.DataFrame) -> float:
    """量价配合(替代资金流向): 今日量能 vs 历史, 配合价格趋势"""
    if hist.empty or len(hist) < 5:
        return 50.0
    vol = hist["volume"].values
    close = hist["close"].values
    score = 40.0

    # 今日量是近5日最大
    if vol[-1] == np.max(vol[-5:]):
        score += 25

    # 价涨量增
    if len(vol) >= 2 and vol[-1] > vol[-2] and close[-1] > close[-2]:
        score += 20

    # 非天量(量比不过分高, 避免出货)
    avg_5 = np.mean(vol[-5:])
    if avg_5 > 0 and vol[-1] / avg_5 < 5:
        score += 15

    return min(100.0, score)


def _compute_total(s: dict) -> float:
    return (
        config.WEIGHTS["proximity"] * s["s_proximity"]
        + config.WEIGHTS["close_strength"] * s["s_close_strength"]
        + config.WEIGHTS["volume_ratio"] * s["s_volume_ratio"]
        + config.WEIGHTS["turnover"] * s["s_turnover"]
        + config.WEIGHTS["sector_heat"] * s["s_sector_heat"]
        + config.WEIGHTS["market_cap"] * s["s_market_cap"]
        + config.WEIGHTS["technical"] * s["s_technical"]
        + config.WEIGHTS["capital_flow"] * s["s_capital_flow"]
    )


def select_stock() -> dict | None:
    """主选股入口"""
    logger.info("=" * 60)
    logger.info("开始选股流程 (14:40 涨停预判 v2)")

    quotes = get_realtime_quotes()
    if quotes.empty:
        logger.error("无法获取行情数据")
        return None
    logger.info(f"全市场共 {len(quotes)} 只股票")

    zt_codes = get_limit_up_from_quotes(quotes)
    logger.info(f"当日涨停/疑似涨停: {len(zt_codes)} 只")

    candidates = _pre_filter(quotes)
    logger.info(f"初筛(涨幅{config.MIN_CHANGE_PCT}-{config.MAX_CHANGE_PCT}%, 封板力度>={config.MIN_CLOSE_HIGH_RATIO}): {len(candidates)} 只")

    if candidates.empty:
        candidates = _pre_filter(quotes, min_chg=5.0)
        logger.warning(f"放宽到5%, 候选: {len(candidates)} 只")
        if candidates.empty:
            logger.warning("仍无候选")
            return None

    candidates = candidates.head(30)
    n_total = len(candidates)

    logger.info(f"为 {n_total} 只候选获取历史数据并评分...")
    scores = []
    for i, (_, row) in enumerate(candidates.iterrows()):
        code = str(row["code"])
        vol = row.get("volume", 0) or 0
        price = row.get("price", 0) or 0
        high = row.get("high", 0) or 0

        extra = enrich_candidate(code, vol)
        hist = get_stock_history(code, days=30)

        s = {
            "code": code,
            "name": row["name"],
            "price": price,
            "change_pct": row["change_pct"],
            "volume_ratio": extra["volume_ratio"],
            "turnover_rate": extra["turnover_rate"],
            "circ_mv_yi": extra["circ_mv_yi"],
            "s_proximity": _score_proximity(row["change_pct"]),
            "s_close_strength": _score_close_strength(price, high),
            "s_volume_ratio": _score_volume_ratio(extra["volume_ratio"]),
            "s_turnover": _score_turnover(extra["turnover_rate"]),
            "s_sector_heat": _score_sector_heat(code, zt_codes),
            "s_market_cap": _score_market_cap(extra["circ_mv_yi"]),
            "s_technical": _score_technical_from_hist(hist),
            "s_capital_flow": _score_volume_price(hist),
        }
        s["total"] = _compute_total(s)
        scores.append(s)

        if (i + 1) % 10 == 0:
            logger.info(f"  进度: {i+1}/{n_total}")
        time.sleep(0.05)

    score_df = pd.DataFrame(scores).sort_values("total", ascending=False)

    logger.info("─" * 50)
    logger.info("Top-5 候选:")
    for i, (_, row) in enumerate(score_df.head(5).iterrows()):
        logger.info(
            f"  #{i+1} {row['code']} {row['name']}  "
            f"涨幅={row['change_pct']:.2f}%  评分={row['total']:.1f}  "
            f"[接近={row['s_proximity']:.0f} 封板={row['s_close_strength']:.0f} "
            f"量比={row['s_volume_ratio']:.0f} 换手={row['s_turnover']:.0f} "
            f"板块={row['s_sector_heat']:.0f} 技术={row['s_technical']:.0f} "
            f"量价={row['s_capital_flow']:.0f}]"
        )

    best = score_df.iloc[0]
    result = {
        "code": best["code"],
        "name": best["name"],
        "buy_price": best["price"],
        "change_pct": best["change_pct"],
        "score": best["total"],
        "volume_ratio": best["volume_ratio"],
        "turnover_rate": best["turnover_rate"],
        "circ_mv_yi": best["circ_mv_yi"],
    }
    logger.info(f"选中: {result['code']} {result['name']}  价格={result['buy_price']}  评分={result['score']:.1f}")
    return result
