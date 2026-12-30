import os, time, logging, requests
import pandas as pd
from dotenv import load_dotenv

load_dotenv()
BASE = "https://apiv2.nobitex.ir"
INTERVAL = int(os.getenv("SCAN_INTERVAL_SECONDS", "600"))
TOP_MARKETS = int(os.getenv("TOP_MARKETS", "20"))
MIN_VOLUME_IRT = float(os.getenv("MIN_VOLUME_IRT", "5000000000"))
TG_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TG_CHAT = os.getenv("TELEGRAM_CHAT_ID", "").strip()
logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

session = requests.Session()
session.headers.update({"User-Agent": "SadraAITrader/0.1"})

def get_json(url, params=None):
    r = session.get(url, params=params, timeout=20)
    r.raise_for_status()
    return r.json()

def get_market_stats():
    data = get_json(f"{BASE}/market/stats")
    if data.get("status") != "ok":
        raise RuntimeError(f"Nobitex stats error: {data}")
    stats = data.get("stats", {})
    # Nobitex may include legacy/global keys; keep only pair keys.
    markets = []
    for key, item in stats.items():
        if "-" not in key or not isinstance(item, dict):
            continue
        src, dst = key.split("-", 1)
        # Nobitex market stats uses "rls" for the rial quote,
        # while its UDF candle symbols use "IRT".
        quote_symbol = "IRT" if dst.lower() == "rls" else dst.upper()
        symbol = f"{src.upper()}{quote_symbol}"
        if item.get("isClosed"):
            continue
        if dst.lower() not in ("rls", "usdt"):
            continue
        try:
            price = float(item.get("latest") or 0)
            vol = float(item.get("volumeDst") or 0)
            change = float(item.get("dayChange") or 0)
        except (TypeError, ValueError):
            continue
        min_quote_volume = MIN_VOLUME_IRT if dst.lower() == "rls" else 10000.0
        if price > 0 and vol >= min_quote_volume:
            markets.append({"symbol": symbol, "pair": key, "price": price,
                            "volume": vol, "day_change": change})
    markets.sort(key=lambda x: x["volume"], reverse=True)
    return markets[:TOP_MARKETS]

def get_candles(symbol, resolution, bars=220):
    now = int(time.time())
    seconds = {"15": 900, "60": 3600, "240": 14400}.get(str(resolution), 3600)
    start = now - seconds * bars
    data = get_json(f"{BASE}/market/udf/history", {
        "symbol": symbol, "resolution": str(resolution), "from": start, "to": now
    })
    if data.get("s") != "ok":
        return None
    df = pd.DataFrame({
        "time": data.get("t", []), "open": data.get("o", []),
        "high": data.get("h", []), "low": data.get("l", []),
        "close": data.get("c", []), "volume": data.get("v", [])
    })
    if len(df) < 60:
        return None
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.dropna().reset_index(drop=True)

def rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/period, adjust=False).mean()
    rs = gain / loss.replace(0, 1e-12)
    return 100 - (100 / (1 + rs))

def analyze_timeframe(df):
    c = df["close"]
    ema20 = c.ewm(span=20, adjust=False).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()
    ema200 = c.ewm(span=200, adjust=False).mean()
    r = rsi(c)
    macd = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    signal = macd.ewm(span=9, adjust=False).mean()
    vol_mean = df["volume"].rolling(20).mean()
    last = len(df) - 1
    score, reasons = 0, []
    if c.iloc[last] > ema20.iloc[last] > ema50.iloc[last]:
        score += 2; reasons.append("قیمت بالای EMA20 و EMA50")
    elif c.iloc[last] < ema20.iloc[last] < ema50.iloc[last]:
        score -= 2; reasons.append("روند کوتاه‌مدت نزولی")
    if c.iloc[last] > ema200.iloc[last]:
        score += 1; reasons.append("بالای EMA200")
    else:
        score -= 1; reasons.append("پایین EMA200")
    if macd.iloc[last] > signal.iloc[last]:
        score += 1; reasons.append("MACD مثبت")
    else:
        score -= 1; reasons.append("MACD منفی")
    rv = float(r.iloc[last])
    if 45 <= rv <= 65:
        score += 1; reasons.append(f"RSI متعادل ({rv:.0f})")
    elif rv > 75:
        score -= 1; reasons.append(f"RSI داغ ({rv:.0f})")
    elif rv < 30:
        reasons.append(f"RSI اشباع فروش ({rv:.0f})؛ به‌تنهایی سیگنال خرید نیست")
    if pd.notna(vol_mean.iloc[last]) and vol_mean.iloc[last] > 0 and df["volume"].iloc[last] > 1.5 * vol_mean.iloc[last]:
        score += 1 if c.iloc[last] > df["open"].iloc[last] else -1
        reasons.append("حجم کندل اخیر بالاتر از میانگین")
    return score, rv, reasons

def analyze_market(market):
    symbol = market["symbol"]
    # Slight pause to be polite to the public API.
    time.sleep(0.35)
    d15 = get_candles(symbol, "15", 220)
    time.sleep(0.35)
    d60 = get_candles(symbol, "60", 220)
    time.sleep(0.35)
    d240 = get_candles(symbol, "240", 220)
    if any(x is None for x in (d15, d60, d240)):
        return None
    s15, r15, why15 = analyze_timeframe(d15)
    s60, r60, why60 = analyze_timeframe(d60)
    s240, r240, why240 = analyze_timeframe(d240)
    total = s15 * 0.25 + s60 * 0.40 + s240 * 0.35
    # This is a rule-based ranking score, not a calibrated probability.
    return {
        **market, "score": total, "rsi_15m": r15, "rsi_1h": r60, "rsi_4h": r240,
        "reasons": list(dict.fromkeys(why60 + why240))[:5]
    }

def send_telegram(message):
    if not TG_TOKEN or not TG_CHAT:
        print(message)
        return
    url = f"https://api.telegram.org/bot{TG_TOKEN}/sendMessage"
    resp = requests.post(url, json={"chat_id": TG_CHAT, "text": message}, timeout=20)
    resp.raise_for_status()

def format_report(results):
    lines = ["🧠 SADRA AI TRADER | گزارش اسکن نوبیتکس", ""]
    if not results:
        lines.append("در این نوبت داده کافی برای رتبه‌بندی به دست نیامد.")
    else:
        for i, x in enumerate(results[:3], 1):
            mood = "متمایل به صعود" if x["score"] >= 1.5 else "خنثی/نامشخص" if x["score"] > -1 else "متمایل به نزول"
            lines += [
                f"{i}) {x['symbol']} | امتیاز {x['score']:.2f} (امتیاز ترکیبی) | {mood}",
                f"قیمت آخرین معامله: {x['price']:,.0f}",
                f"تغییر ۲۴ساعته: {x['day_change']:.2f}% | RSI پانزده‌دقیقه: {x['rsi_15m']:.0f} | یک‌ساعته: {x['rsi_1h']:.0f}",
                "دلایل: " + "؛ ".join(x["reasons"]),
                ""
            ]
    lines += ["این رتبه‌بندی سیگنال قطعی یا احتمال آماری نیست؛ قبل از هر تصمیم، نمودار و نقدشوندگی را بررسی کن.",
              "این نسخه فقط داده عمومی می‌خواند و هیچ سفارش یا معامله‌ای ثبت نمی‌کند."]
    return "\n".join(lines)

def run_once():
    markets = get_market_stats()
    logging.info("Found %s liquid open markets", len(markets))
    results = []
    for idx, market in enumerate(markets, 1):
        try:
            logging.info("Scanning %s (%s/%s)", market["symbol"], idx, len(markets))
            item = analyze_market(market)
            if item:
                results.append(item)
        except Exception as e:
            logging.warning("%s skipped: %s", market["symbol"], e)
    results.sort(key=lambda x: x["score"], reverse=True)
    send_telegram(format_report(results))

def main():
    logging.info("SADRA AI TRADER started. Public data only; no trading permissions.")
    if os.getenv("RUN_ONCE", "").lower() in ("1", "true", "yes"):
        try:
            run_once()
        except Exception:
            logging.exception("Scan failed")
            raise
        return
    while True:
        started = time.time()
        try:
            run_once()
        except Exception:
            logging.exception("Scan failed")
        elapsed = time.time() - started
        time.sleep(max(30, INTERVAL - elapsed))

if __name__ == "__main__":
    main()
