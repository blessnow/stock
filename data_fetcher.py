"""数据获取层

获取全市场行情的方式:
  1. akshare stock_info_a_code_name() 获取全部代码列表(5000+)
  2. hq.sinajs.cn 分批获取实时报价(每批800只, ~7批完成)
  3. akshare stock_zh_a_daily() 获取个股历史日线
"""

import math
import re
import time
from pathlib import Path
from typing import Optional

import akshare as ak
import pandas as pd
import requests
from loguru import logger

HEADERS = {
    "Referer": "https://finance.sina.com.cn",
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
}
MAX_RETRIES = 3
RETRY_DELAY = 2

_history_cache: dict[str, pd.DataFrame] = {}
_code_list_cache: list[str] | None = None
CODE_LIST_FILE = Path(__file__).parent / "data" / "stock_codes.csv"


def _retry(fn, retries=MAX_RETRIES, delay=RETRY_DELAY):
    for attempt in range(retries):
        try:
            return fn()
        except Exception as e:
            if attempt < retries - 1:
                logger.warning(f"请求失败({attempt+1}/{retries}), {delay}s后重试: {e}")
                time.sleep(delay)
            else:
                raise


def _code_to_sina(code: str) -> str:
    code = str(code).strip()
    if code.startswith("6") or code.startswith("9"):
        return f"sh{code}"
    return f"sz{code}"


def _get_all_codes() -> list[str]:
    """获取全A股代码列表(带本地缓存)"""
    global _code_list_cache
    if _code_list_cache is not None:
        return _code_list_cache

    # 尝试读本地缓存
    if CODE_LIST_FILE.exists():
        df = pd.read_csv(CODE_LIST_FILE, dtype={"code": str})
        _code_list_cache = df["code"].tolist()
        logger.info(f"[本地缓存] 加载 {len(_code_list_cache)} 只股票代码")
        return _code_list_cache

    # 从网络获取并缓存
    try:
        df = _retry(ak.stock_info_a_code_name)
        codes = df["code"].astype(str).tolist()
        CODE_LIST_FILE.parent.mkdir(parents=True, exist_ok=True)
        df[["code", "name"]].to_csv(CODE_LIST_FILE, index=False)
        _code_list_cache = codes
        logger.info(f"[akshare] 获取并缓存 {len(codes)} 只股票代码")
        return codes
    except Exception as e:
        logger.error(f"获取股票代码列表失败: {e}")
        return []


def _parse_sina_hq_line(line: str) -> dict | None:
    """解析 var hq_str_sh600519="name,open,pre_close,price,high,low,..." """
    m = re.match(r'var hq_str_(s[hz]\d+)="(.+)"', line.strip())
    if not m:
        return None
    full_code = m.group(1)
    fields = m.group(2).split(",")
    if len(fields) < 32:
        return None
    code = full_code[2:]
    try:
        pre_close = float(fields[2])
        price = float(fields[3])
        if pre_close <= 0 or price <= 0:
            return None
        change_pct = round((price - pre_close) / pre_close * 100, 2)
        return {
            "code": code,
            "name": fields[0],
            "open": float(fields[1]),
            "pre_close": pre_close,
            "price": price,
            "high": float(fields[4]),
            "low": float(fields[5]),
            "volume": float(fields[8]),
            "amount": float(fields[9]),
            "change_pct": change_pct,
        }
    except (ValueError, IndexError):
        return None


def get_realtime_quotes() -> pd.DataFrame:
    """通过 hq.sinajs.cn 获取全市场实时行情"""
    codes = _get_all_codes()
    if not codes:
        return pd.DataFrame()

    all_items = []
    batch_size = 800
    total_batches = (len(codes) + batch_size - 1) // batch_size

    for batch_idx in range(total_batches):
        start = batch_idx * batch_size
        batch = codes[start:start + batch_size]
        sina_codes = [_code_to_sina(c) for c in batch]

        try:
            url = f"https://hq.sinajs.cn/list={','.join(sina_codes)}"
            r = requests.get(url, headers=HEADERS, timeout=30)
            if r.status_code == 200:
                for line in r.text.strip().split("\n"):
                    info = _parse_sina_hq_line(line)
                    if info:
                        all_items.append(info)
        except Exception as e:
            logger.warning(f"批次 {batch_idx+1}/{total_batches} 失败: {e}")

        if batch_idx < total_batches - 1:
            time.sleep(0.15)

    if not all_items:
        logger.error("无法获取实时行情")
        return pd.DataFrame()

    df = pd.DataFrame(all_items)
    # 占位字段, 后续补充
    df["volume_ratio"] = 0.0
    df["turnover_rate"] = 0.0
    df["circ_mv_yi"] = 0.0

    logger.info(f"[hq.sinajs.cn] 获取 {len(df)} 只股票实时行情")
    return df


def get_stock_history(code: str, days: int = 30) -> pd.DataFrame:
    """个股历史日线(带内存缓存)"""
    cache_key = f"{code}_{days}"
    if cache_key in _history_cache:
        return _history_cache[cache_key].copy()
    try:
        sina_code = _code_to_sina(code)
        df = _retry(lambda: ak.stock_zh_a_daily(symbol=sina_code, adjust="qfq"))
        if df is None or df.empty:
            return pd.DataFrame()
        for c in ["open", "close", "high", "low", "volume", "amount"]:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce")
        if "turnover" in df.columns:
            df["turnover_rate"] = pd.to_numeric(df["turnover"], errors="coerce") * 100
        result = df.tail(days).reset_index(drop=True)
        _history_cache[cache_key] = result
        return result.copy()
    except Exception as e:
        logger.debug(f"获取 {code} 历史失败: {e}")
        return pd.DataFrame()


def enrich_candidate(code: str, current_volume: float) -> dict:
    """补充量比/换手率/流通市值"""
    info = {"volume_ratio": 2.0, "turnover_rate": 5.0, "circ_mv_yi": 0.0}
    hist = get_stock_history(code, days=10)
    if hist.empty or len(hist) < 2:
        return info
    try:
        n = min(5, len(hist) - 1)
        avg_vol = hist["volume"].iloc[-(n+1):-1].mean()
        if avg_vol > 0 and current_volume > 0:
            info["volume_ratio"] = round(current_volume / avg_vol, 2)
        if "turnover_rate" in hist.columns:
            tr = hist["turnover_rate"].iloc[-1]
            if not pd.isna(tr) and tr > 0:
                info["turnover_rate"] = round(float(tr), 2)
        if info["turnover_rate"] > 0 and "amount" in hist.columns:
            amt = hist["amount"].iloc[-1]
            if not pd.isna(amt) and amt > 0:
                info["circ_mv_yi"] = round(amt / (info["turnover_rate"] / 100) / 1e8, 1)
    except Exception:
        pass
    return info


def get_limit_up_from_quotes(quotes: pd.DataFrame) -> set:
    if quotes.empty:
        return set()
    zt = quotes[quotes["change_pct"] >= 9.5]
    return set(zt["code"].astype(str).tolist())


def get_next_open_price(code: str) -> Optional[float]:
    """获取最新价"""
    try:
        sina_code = _code_to_sina(code)
        url = f"https://hq.sinajs.cn/list={sina_code}"
        r = requests.get(url, headers=HEADERS, timeout=10)
        info = _parse_sina_hq_line(r.text.strip())
        if info:
            return info["price"]
    except Exception as e:
        logger.error(f"获取 {code} 卖出价失败: {e}")
    return None


def _get_limit_pct(code: str, name: str = "") -> float:
    """返回个股涨停幅度(小数): 主板0.10, 创业板0.20, ST 0.05"""
    if "ST" in name or "st" in name:
        return 0.05
    # 创业板 300/301 + 科创板 688
    if code.startswith("3") or code.startswith("688"):
        return 0.20
    # 主板(沪深)
    return 0.10


def calc_limit_price(pre_close: float, code: str = "", name: str = "") -> float:
    """精确计算涨停价 = round(昨收 * (1 + 幅度), 2)"""
    pct = _get_limit_pct(code, name)
    return round(pre_close * (1 + pct), 2)


def is_at_limit(price: float, pre_close: float, code: str = "", name: str = "") -> bool:
    """判断价格是否 == 涨停价(精确到分, 封死涨停实盘买不进)"""
    limit = calc_limit_price(pre_close, code, name)
    return price == limit
