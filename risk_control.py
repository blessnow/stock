"""风控模块 — 交易前/后风险检查"""

import pandas as pd
from loguru import logger

import config


def check_pre_trade(trade_log: pd.DataFrame) -> dict:
    """交易前风控检查, 返回 {"allow": bool, "reason": str}"""

    if trade_log.empty:
        return {"allow": True, "reason": "首次交易"}

    completed = trade_log[trade_log["sell_price"].notna()].copy()
    if completed.empty:
        return {"allow": True, "reason": "无已完成交易"}

    # 1. 连续亏损检查
    recent = completed.tail(config.MAX_CONSECUTIVE_LOSSES)
    if len(recent) >= config.MAX_CONSECUTIVE_LOSSES:
        all_loss = all(recent["profit_pct"] < 0)
        if all_loss:
            return {
                "allow": False,
                "reason": f"连续亏损 {config.MAX_CONSECUTIVE_LOSSES} 次, 暂停交易一天",
            }

    # 2. 最大回撤检查
    cum_returns = (1 + completed["profit_pct"] / 100).cumprod()
    peak = cum_returns.cummax()
    drawdown = ((cum_returns - peak) / peak * 100).min()
    if drawdown < -config.MAX_DRAWDOWN_PCT:
        return {
            "allow": False,
            "reason": f"累计最大回撤 {drawdown:.2f}% 超过阈值 {config.MAX_DRAWDOWN_PCT}%",
        }

    # 3. 当日是否已持仓(避免重复买入)
    pending = trade_log[trade_log["sell_price"].isna()]
    if not pending.empty:
        return {"allow": False, "reason": "当前有未平仓持仓, 等待卖出"}

    return {"allow": True, "reason": "风控通过"}


def check_post_trade(profit_pct: float, trade_log: pd.DataFrame) -> str:
    """交易后风控评估, 返回风控建议"""
    messages = []
    if profit_pct < -config.MAX_SINGLE_LOSS_PCT:
        messages.append(f"⚠️ 单次亏损 {profit_pct:.2f}% 超过阈值 {config.MAX_SINGLE_LOSS_PCT}%")

    completed = trade_log[trade_log["sell_price"].notna()]
    if not completed.empty:
        recent_3 = completed.tail(3)
        avg_pct = recent_3["profit_pct"].mean()
        if avg_pct < -2:
            messages.append(f"⚠️ 近3笔平均收益 {avg_pct:.2f}%, 策略可能需要调整")

        win_rate = (completed["profit_pct"] > 0).mean() * 100
        if len(completed) >= 10 and win_rate < 40:
            messages.append(f"⚠️ 胜率 {win_rate:.1f}% 偏低(共{len(completed)}笔)")

    return " | ".join(messages) if messages else "✅ 风控正常"
