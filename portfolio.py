"""交易记录与收益追踪"""

from datetime import datetime

import pandas as pd
from loguru import logger

import config

COLUMNS = [
    "trade_date",       # 买入日期
    "code",             # 股票代码
    "name",             # 股票名称
    "buy_price",        # 买入价
    "buy_score",        # 选股评分
    "sell_date",        # 卖出日期
    "sell_price",       # 卖出价
    "profit_pct",       # 单次收益率(%)
    "cumulative_pct",   # 累计收益率(%)
    "capital",          # 当前资金
    "remark",           # 备注(风控信息等)
]


def load_trade_log() -> pd.DataFrame:
    if config.TRADE_LOG_PATH.exists():
        df = pd.read_csv(config.TRADE_LOG_PATH, dtype={"code": str})
        for col in COLUMNS:
            if col not in df.columns:
                df[col] = None
        return df
    return pd.DataFrame(columns=COLUMNS)


def save_trade_log(df: pd.DataFrame) -> None:
    df.to_csv(config.TRADE_LOG_PATH, index=False)
    logger.info(f"交易记录已保存 -> {config.TRADE_LOG_PATH}")


def record_buy(stock_info: dict) -> pd.DataFrame:
    """记录买入"""
    log = load_trade_log()
    new_row = {
        "trade_date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "code": stock_info["code"],
        "name": stock_info["name"],
        "buy_price": stock_info["buy_price"],
        "buy_score": round(stock_info["score"], 1),
        "sell_date": None,
        "sell_price": None,
        "profit_pct": None,
        "cumulative_pct": None,
        "capital": None,
        "remark": f"涨幅={stock_info['change_pct']:.2f}%",
    }
    new_df = pd.DataFrame([new_row])
    log = pd.concat([log.dropna(axis=1, how="all"), new_df], ignore_index=True)
    save_trade_log(log)
    logger.info(f"📝 买入记录: {stock_info['code']} {stock_info['name']} @ {stock_info['buy_price']}")
    return log


def record_sell(sell_price: float, remark: str = "") -> pd.DataFrame:
    """找到最近一笔未卖出的记录, 记录卖出"""
    log = load_trade_log()
    pending = log[log["sell_price"].isna()]
    if pending.empty:
        logger.warning("没有待卖出的持仓")
        return log

    idx = pending.index[-1]
    buy_price = log.loc[idx, "buy_price"]
    profit_pct = (sell_price - buy_price) / buy_price * 100

    # 计算累计收益率
    completed = log[log["sell_price"].notna()]
    if completed.empty:
        cumulative = profit_pct
        capital = config.INITIAL_CAPITAL * (1 + profit_pct / 100)
    else:
        prev_cum = completed.iloc[-1]["cumulative_pct"]
        if pd.isna(prev_cum):
            prev_cum = 0.0
        cumulative = (1 + prev_cum / 100) * (1 + profit_pct / 100) * 100 - 100
        capital = config.INITIAL_CAPITAL * (1 + cumulative / 100)

    log.loc[idx, "sell_date"] = datetime.now().strftime("%Y-%m-%d %H:%M")
    log.loc[idx, "sell_price"] = sell_price
    log.loc[idx, "profit_pct"] = round(profit_pct, 2)
    log.loc[idx, "cumulative_pct"] = round(cumulative, 2)
    log.loc[idx, "capital"] = round(capital, 2)
    if remark:
        log.loc[idx, "remark"] = str(log.loc[idx, "remark"]) + " | " + remark

    save_trade_log(log)

    logger.info(
        f"💰 卖出记录: {log.loc[idx, 'code']} {log.loc[idx, 'name']} "
        f"买={buy_price} 卖={sell_price}  "
        f"本次收益={profit_pct:+.2f}%  累计收益={cumulative:+.2f}%  "
        f"资金={capital:.0f}"
    )
    return log


def get_summary(log: pd.DataFrame | None = None) -> str:
    """生成收益汇总报告"""
    if log is None:
        log = load_trade_log()
    completed = log[log["sell_price"].notna()]
    if completed.empty:
        pending = log[log["sell_price"].isna()]
        if not pending.empty:
            return f"📊 当前持仓: {pending.iloc[-1]['code']} {pending.iloc[-1]['name']}, 等待卖出"
        return "📊 暂无交易记录"

    total_trades = len(completed)
    wins = (completed["profit_pct"] > 0).sum()
    win_rate = wins / total_trades * 100
    avg_profit = completed["profit_pct"].mean()
    max_profit = completed["profit_pct"].max()
    max_loss = completed["profit_pct"].min()
    cumulative = completed.iloc[-1]["cumulative_pct"]
    capital = completed.iloc[-1]["capital"]

    cum_series = (1 + completed["profit_pct"] / 100).cumprod()
    peak = cum_series.cummax()
    max_drawdown = ((cum_series - peak) / peak * 100).min()

    # 盈亏比
    avg_win = completed[completed["profit_pct"] > 0]["profit_pct"].mean() if wins > 0 else 0
    avg_loss_val = completed[completed["profit_pct"] <= 0]["profit_pct"].mean() if wins < total_trades else 0
    profit_loss_ratio = abs(avg_win / avg_loss_val) if avg_loss_val != 0 else float("inf")

    lines = [
        "═" * 50,
        "📊 交易绩效汇总",
        "═" * 50,
        f"  总交易次数:  {total_trades}",
        f"  胜率:        {win_rate:.1f}% ({wins}胜/{total_trades - wins}负)",
        f"  平均收益:    {avg_profit:+.2f}%",
        f"  最大盈利:    {max_profit:+.2f}%",
        f"  最大亏损:    {max_loss:+.2f}%",
        f"  盈亏比:      {profit_loss_ratio:.2f}",
        f"  最大回撤:    {max_drawdown:.2f}%",
        f"  累计收益率:  {cumulative:+.2f}%",
        f"  当前资金:    {capital:,.0f} (初始={config.INITIAL_CAPITAL:,.0f})",
        "═" * 50,
    ]

    pending = log[log["sell_price"].isna()]
    if not pending.empty:
        p = pending.iloc[-1]
        lines.append(f"  📌 当前持仓: {p['code']} {p['name']} @ {p['buy_price']}")

    return "\n".join(lines)
