"""交易执行器 — 负责买入/卖出动作的调度"""

from loguru import logger

from data_fetcher import get_next_open_price
from portfolio import get_summary, load_trade_log, record_buy, record_sell
from risk_control import check_post_trade, check_pre_trade
from strategy import select_stock


def do_buy() -> bool:
    """14:40 选股并买入, 返回是否成功"""
    logger.info("🕐 14:40 开始选股买入流程")

    # 风控前检查
    log = load_trade_log()
    rc = check_pre_trade(log)
    if not rc["allow"]:
        logger.warning(f"🚫 风控拒绝: {rc['reason']}")
        return False

    # 执行选股
    stock = select_stock()
    if stock is None:
        logger.warning("❌ 未选出合适股票, 今日空仓")
        return False

    # 记录买入
    record_buy(stock)
    logger.info(f"✅ 买入完成: {stock['code']} {stock['name']} @ {stock['buy_price']}")
    return True


def do_sell() -> bool:
    """次日 9:35 卖出持仓, 返回是否成功"""
    logger.info("🕐 9:35 开始卖出流程")

    log = load_trade_log()
    pending = log[log["sell_price"].isna()]
    if pending.empty:
        logger.info("无持仓, 无需卖出")
        return False

    row = pending.iloc[-1]
    code = str(row["code"])
    name = row["name"]

    sell_price = get_next_open_price(code)
    if sell_price is None or sell_price <= 0:
        logger.error(f"❌ 获取 {code} {name} 卖出价失败, 稍后重试")
        return False

    log = record_sell(sell_price)
    completed = log[log["sell_price"].notna()]
    if not completed.empty:
        last = completed.iloc[-1]
        rc_msg = check_post_trade(last["profit_pct"], log)
        logger.info(f"风控评估: {rc_msg}")

    summary = get_summary(log)
    logger.info("\n" + summary)
    return True
