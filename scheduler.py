"""定时调度器 — 每个交易日自动执行选股/买卖"""

import datetime
import time

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger
from loguru import logger

import config
from trader import do_buy, do_sell

# 非交易日列表(需定期更新, 此处只放示例; 实际使用应从接口获取)
_NON_TRADING_DATES: set[str] = set()


def _is_trading_day() -> bool:
    """判断今天是否为交易日(周一到周五且非节假日)"""
    today = datetime.date.today()
    if today.weekday() >= 5:
        return False
    if today.strftime("%Y-%m-%d") in _NON_TRADING_DATES:
        return False
    return True


def _job_buy():
    if not _is_trading_day():
        logger.info("非交易日, 跳过买入")
        return
    try:
        do_buy()
    except Exception as e:
        logger.exception(f"买入任务异常: {e}")


def _job_sell():
    if not _is_trading_day():
        logger.info("非交易日, 跳过卖出")
        return
    try:
        do_sell()
    except Exception as e:
        logger.exception(f"卖出任务异常: {e}")


def start_scheduler():
    """启动定时任务"""
    scheduler = BlockingScheduler(timezone="Asia/Shanghai")

    scheduler.add_job(
        _job_sell,
        CronTrigger(
            hour=config.SELL_HOUR,
            minute=config.SELL_MINUTE,
            day_of_week="mon-fri",
            timezone="Asia/Shanghai",
        ),
        id="sell_job",
        name="次日开盘卖出",
        misfire_grace_time=300,
    )

    scheduler.add_job(
        _job_buy,
        CronTrigger(
            hour=config.SELECT_HOUR,
            minute=config.SELECT_MINUTE,
            day_of_week="mon-fri",
            timezone="Asia/Shanghai",
        ),
        id="buy_job",
        name="14:40选股买入",
        misfire_grace_time=300,
    )

    logger.info("📅 定时任务已注册:")
    logger.info(f"   卖出: 每交易日 {config.SELL_HOUR}:{config.SELL_MINUTE:02d}")
    logger.info(f"   买入: 每交易日 {config.SELECT_HOUR}:{config.SELECT_MINUTE:02d}")
    logger.info("按 Ctrl+C 停止")

    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("调度器已停止")
