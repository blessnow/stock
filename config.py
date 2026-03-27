"""全局配置"""
from pathlib import Path

BASE_DIR = Path(__file__).parent
LOG_DIR = BASE_DIR / "logs"
DATA_DIR = BASE_DIR / "data"
TRADE_LOG_PATH = BASE_DIR / "trade_log.csv"

LOG_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)

# ── 选股时间 ──
SELECT_HOUR = 14
SELECT_MINUTE = 40
# 买入截止时间(14:55前必须下单, 14:57进入集合竞价不能挂单)
BUY_DEADLINE_HOUR = 14
BUY_DEADLINE_MINUTE = 55

# ── 卖出时间(次日开盘5分钟) ──
SELL_HOUR = 9
SELL_MINUTE = 35

# ── 选股参数(v3 优化后) ──
# 涨幅区间: 只选接近涨停的股票(回测验证: 更严格=更高胜率)
MIN_CHANGE_PCT = 7.0
MAX_CHANGE_PCT = 10.1  # 放宽上限, 靠 is_at_limit() 精确排除封死涨停股

# ★ 封板力度: close/high 须 >= 此值(核心指标)
# 0.995 = 收盘价在最高价99.5%以上, 意味着尾盘封住/接近涨停
MIN_CLOSE_HIGH_RATIO = 0.995

# 换手率区间
MIN_TURNOVER_RATE = 2.0
MAX_TURNOVER_RATE = 25.0

# 量比下限
MIN_VOLUME_RATIO = 1.5

# 流通市值区间(亿元)
MIN_MARKET_CAP = 20.0
MAX_MARKET_CAP = 500.0

# ── 风控参数 ──
MAX_SINGLE_LOSS_PCT = 5.0
MAX_DRAWDOWN_PCT = 15.0
MAX_CONSECUTIVE_LOSSES = 3
EXCLUDE_ST = True
EXCLUDE_KC_BJ = True
MIN_LIST_DAYS = 60

# ── 评分权重(8因子) ──
WEIGHTS = {
    "proximity": 0.20,       # 涨幅接近涨停
    "close_strength": 0.20,  # ★封板力度(close/high)
    "volume_ratio": 0.12,    # 量比
    "turnover": 0.08,        # 换手率适中度
    "sector_heat": 0.10,     # 板块热度
    "market_cap": 0.05,      # 市值适中度
    "technical": 0.15,       # 技术面(均线/趋势/动量)
    "capital_flow": 0.10,    # 量价配合
}

# ── 模拟资金 ──
INITIAL_CAPITAL = 100000.0
