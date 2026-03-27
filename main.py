"""A股涨停预判量化交易系统 — 主入口

用法:
    python main.py run                        # 启动自动调度
    python main.py select                     # 立即选股(不买入)
    python main.py buy                        # 立即选股并买入
    python main.py sell                       # 立即卖出
    python main.py status                     # 查看持仓与绩效
    python main.py backtest 20                # 回测最近20个交易日
    python main.py backtest 20260102 20260131 # 回测指定日期区间
"""

import sys

from loguru import logger

import config

logger.add(
    config.LOG_DIR / "trade_{time:YYYY-MM-DD}.log",
    rotation="1 day",
    retention="30 days",
    level="INFO",
    encoding="utf-8",
)


def cmd_run():
    from scheduler import start_scheduler
    start_scheduler()


def cmd_select():
    from strategy import select_stock
    result = select_stock()
    if result:
        print(f"\n🎯 选中股票: {result['code']} {result['name']}")
        print(f"   当前价: {result['buy_price']}")
        print(f"   涨幅:   {result['change_pct']:.2f}%")
        print(f"   评分:   {result['score']:.1f}")
    else:
        print("\n❌ 未选出合适股票")


def cmd_buy():
    from trader import do_buy
    do_buy()


def cmd_sell():
    from trader import do_sell
    do_sell()


def cmd_status():
    from portfolio import get_summary
    print(get_summary())


def cmd_backtest(days: int = 20, start: str = "", end: str = ""):
    from backtest import run_backtest
    run_backtest(days=days, start=start, end=end)


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return

    cmd = sys.argv[1].lower()
    dispatch = {
        "run": cmd_run,
        "select": cmd_select,
        "buy": cmd_buy,
        "sell": cmd_sell,
        "status": cmd_status,
    }

    if cmd == "backtest":
        if len(sys.argv) >= 4 and len(sys.argv[2]) == 8:
            cmd_backtest(start=sys.argv[2], end=sys.argv[3])
        else:
            n = int(sys.argv[2]) if len(sys.argv) > 2 else 20
            cmd_backtest(days=n)
    elif cmd in dispatch:
        dispatch[cmd]()
    else:
        print(f"未知命令: {cmd}")
        print(__doc__)


if __name__ == "__main__":
    main()
