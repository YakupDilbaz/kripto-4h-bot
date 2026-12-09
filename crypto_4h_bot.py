import os
import sys
import json
import time
import argparse
from pathlib import Path
from datetime import datetime, timezone, timedelta

import requests
import pandas as pd
import numpy as np

# ==============================================================================
# KONFIGURASYON — DOGRULANMIS 4H KRIPTO PORTFOYU (SIFIR-REPAINT)
# ==============================================================================
STRATEGIES = [
    {"symbol": "BTCUSDT", "N": 20, "atr_mult": 3.5, "use_ema": True, "decimals": 2},
    {"symbol": "ETHUSDT", "N": 40, "atr_mult": 3.5, "use_ema": True, "decimals": 2},
    {"symbol": "SOLUSDT", "N": 40, "atr_mult": 3.5, "use_ema": True, "decimals": 2},
]

INTERVAL = "4h"
KLINE_LIMIT = 1000  # ~166 gunluk 4H mum (EMA200 isinmasi + acik islem takibi icin yeterli)
STATE_FILE = Path(__file__).parent / "state.json"
TSI = timezone(timedelta(hours=3))

ENDPOINTS = [
    "https://data-api.binance.vision/api/v3/klines",
    "https://api.binance.com/api/v3/klines",
]


def load_env_file():
    """python-dotenv olmasa bile .env dosyasini okur."""
    env_path = Path(__file__).parent / ".env"
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        os.environ.setdefault(k, v)


def get_config():
    load_env_file()
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.getenv("TELEGRAM_CHAT_ID", "").strip()
    balance = float(os.getenv("ACCOUNT_BALANCE", "5000"))
    risk_pct = float(os.getenv("RISK_PCT", "0.005"))
    return token, chat_id, balance, risk_pct


def send_telegram(token: str, chat_id: str, text: str) -> bool:
    if not token or not chat_id:
        print("[UYARI] TELEGRAM_BOT_TOKEN veya TELEGRAM_CHAT_ID eksik! Mesaj gonderilemedi.")
        print(text)
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        r = requests.post(
            url,
            json={"chat_id": chat_id, "text": text, "parse_mode": "HTML"},
            timeout=15,
        )
        r.raise_for_status()
        return True
    except Exception as e:
        print(f"[HATA] Telegram gonderim hatasi: {e}")
        return False


def fetch_closed_klines(symbol: str, interval: str = INTERVAL, limit: int = KLINE_LIMIT) -> pd.DataFrame:
    """Binance'ten sadece KESIN KAPANMIS mumlari ceker (sifir-repaint)."""
    data = None
    for url in ENDPOINTS:
        try:
            r = requests.get(
                url,
                params={"symbol": symbol, "interval": interval, "limit": limit},
                timeout=15,
            )
            r.raise_for_status()
            data = r.json()
            break
        except Exception:
            continue

    if not data:
        raise RuntimeError(f"{symbol} verisi Binance API'den cekilemedi.")

    df = pd.DataFrame(
        data,
        columns=[
            "open_time", "open", "high", "low", "close", "volume",
            "close_time", "qav", "trades", "tbbav", "tbqav", "ignore",
        ],
    )
    now_ms = int(time.time() * 1000)
    df["open_time"] = df["open_time"].astype(np.int64)
    df["close_time"] = df["close_time"].astype(np.int64)

    # Hala olusmakta olan canli mumu kesinlikle at (sifir-repaint garantisi)
    df = df[df["close_time"] <= now_ms].copy()

    for col in ["open", "high", "low", "close"]:
        df[col] = df[col].astype(float)
    df["time"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df = df.sort_values("open_time").reset_index(drop=True)
    return df


def evaluate_strategy(df: pd.DataFrame, N: int, mult: float, use_ema: bool = True) -> dict:
    """
    Backtest motoruyla %100 ayni sifir-repaint mantigi son 1000 kapali mumda
    calistirir; mevcut pozisyon durumunu ve SON KAPALI MUMDAKI olaylari doner.
    """
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    open_times = df["open_time"].to_numpy(dtype=np.int64)

    # Wilder ATR(14)
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False).mean().to_numpy(dtype=float)

    # EMA(200) + 5 mumluk egim
    ema200_s = df["close"].ewm(span=200, adjust=False).mean()
    ema200 = ema200_s.to_numpy(dtype=float)
    ema_slope = (ema200_s - ema200_s.shift(5)).to_numpy(dtype=float)

    # Sifir-repaint Donchian (shift(1))
    dc_high = df["high"].shift(1).rolling(N).max().to_numpy(dtype=float)
    dc_low = df["low"].shift(1).rolling(N).min().to_numpy(dtype=float)

    pos = 0
    entry = 0.0
    entry_time_ms = 0
    init_risk = 0.0
    current_sl = 0.0
    hh = 0.0
    ll = 0.0

    last_idx = len(df) - 1
    last_bar_events = []

    start_i = max(206, N + 2)
    for i in range(start_i, len(df)):
        is_last = (i == last_idx)

        if pos == 1:
            if low[i] <= current_sl:
                r_mult = (current_sl - entry) / init_risk
                if is_last:
                    last_bar_events.append({
                        "type": "EXIT",
                        "direction": "LONG",
                        "entry": entry,
                        "exit_price": current_sl,
                        "r_mult": r_mult,
                    })
                pos = 0
                continue

            old_sl = current_sl
            if high[i] > hh:
                hh = high[i]
            current_sl = max(current_sl, hh - mult * atr[i])
            if is_last and current_sl > old_sl:
                locked_r = (current_sl - entry) / init_risk
                last_bar_events.append({
                    "type": "SL_UPDATE",
                    "direction": "LONG",
                    "entry": entry,
                    "old_sl": old_sl,
                    "new_sl": current_sl,
                    "locked_r": locked_r,
                    "close": close[i],
                })

        elif pos == -1:
            if high[i] >= current_sl:
                r_mult = (entry - current_sl) / init_risk
                if is_last:
                    last_bar_events.append({
                        "type": "EXIT",
                        "direction": "SHORT",
                        "entry": entry,
                        "exit_price": current_sl,
                        "r_mult": r_mult,
                    })
                pos = 0
                continue

            old_sl = current_sl
            if low[i] < ll:
                ll = low[i]
            current_sl = min(current_sl, ll + mult * atr[i])
            if is_last and current_sl < old_sl:
                locked_r = (entry - current_sl) / init_risk
                last_bar_events.append({
                    "type": "SL_UPDATE",
                    "direction": "SHORT",
                    "entry": entry,
                    "old_sl": old_sl,
                    "new_sl": current_sl,
                    "locked_r": locked_r,
                    "close": close[i],
                })

        else:
            if np.isnan(dc_high[i]) or np.isnan(atr[i]) or atr[i] <= 0:
                continue
            long_ok = close[i] > dc_high[i]
            short_ok = close[i] < dc_low[i]
            if use_ema:
                long_ok = long_ok and (close[i] > ema200[i]) and (ema_slope[i] > 0)
                short_ok = short_ok and (close[i] < ema200[i]) and (ema_slope[i] < 0)

            if long_ok:
                pos = 1
                entry = close[i]
                entry_time_ms = int(open_times[i])
                init_risk = mult * atr[i]
                current_sl = entry - init_risk
                hh = high[i]
                if is_last:
                    last_bar_events.append({
                        "type": "ENTRY",
                        "direction": "LONG",
                        "entry": entry,
                        "sl": current_sl,
                        "atr": atr[i],
                        "dc_level": dc_high[i],
                    })
            elif short_ok:
                pos = -1
                entry = close[i]
                entry_time_ms = int(open_times[i])
                init_risk = mult * atr[i]
                current_sl = entry + init_risk
                ll = low[i]
                if is_last:
                    last_bar_events.append({
                        "type": "ENTRY",
                        "direction": "SHORT",
                        "entry": entry,
                        "sl": current_sl,
                        "atr": atr[i],
                        "dc_level": dc_low[i],
                    })

    # Bir sonraki 4H mum icin hazir kirilim seviyeleri (bilgi amacli)
    next_dc_high = float(df["high"].tail(N).max())
    next_dc_low = float(df["low"].tail(N).min())
    trend_bias = "YUKSELIS" if (close[last_idx] > ema200[last_idx] and ema_slope[last_idx] > 0) else (
        "DUSUS" if (close[last_idx] < ema200[last_idx] and ema_slope[last_idx] < 0) else "NOTR/YATAY"
    )

    return {
        "last_candle_ms": int(open_times[last_idx]),
        "last_candle_time_tsi": datetime.fromtimestamp(open_times[last_idx] / 1000, tz=TSI).strftime("%Y-%m-%d %H:%M TSİ"),
        "last_close": float(close[last_idx]),
        "atr": float(atr[last_idx]),
        "ema200": float(ema200[last_idx]),
        "trend_bias": trend_bias,
        "next_dc_high": next_dc_high,
        "next_dc_low": next_dc_low,
        "pos": pos,
        "entry": float(entry),
        "entry_time_ms": entry_time_ms,
        "init_risk": float(init_risk),
        "current_sl": float(current_sl),
        "events": last_bar_events,
    }


def load_state() -> dict:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_state(state: dict):
    STATE_FILE.write_text(json.dumps(state, indent=2), encoding="utf-8")


def fmt(val: float, dec: int) -> str:
    return f"{val:,.{dec}f}"


def format_event_message(sym: str, cfg: dict, res: dict, ev: dict, balance: float, risk_pct: float) -> str:
    dec = cfg["decimals"]
    risk_usd = balance * risk_pct

    if ev["type"] == "ENTRY":
        icon = "🟢" if ev["direction"] == "LONG" else "🔴"
        sl_dist = abs(ev["entry"] - ev["sl"])
        sl_pct = (sl_dist / ev["entry"]) * 100.0 if ev["entry"] else 0.0
        qty = (risk_usd / sl_dist) if sl_dist > 0 else 0.0
        notional = qty * ev["entry"]

        return (
            f"{icon} <b>YENİ SİNYAL: {sym} {ev['direction']} (4H)</b>\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"⚙️ Ayar: Donchian({cfg['N']}) | ATR({cfg['atr_mult']}x) | EMA200 ON\n"
            f"💵 Giriş (Kapanış): <code>{fmt(ev['entry'], dec)}</code>\n"
            f"🛑 İlk Stop-Loss: <code>{fmt(ev['sl'], dec)}</code> (-%{sl_pct:.2f})\n"
            f"📏 ATR(14): <code>{fmt(ev['atr'], dec)}</code>\n"
            f"💰 Risk (%{risk_pct*100:.2f} / ${balance:,.0f}): <b>${risk_usd:.2f}</b>\n"
            f"📦 Pozisyon: <code>{qty:.4f}</code> adet (~${notional:,.0f})\n"
            f"🎯 TP: Sabit TP Yok — Chandelier Trailing SL\n"
            f"🕒 Mum: {res['last_candle_time_tsi']}"
        )

    if ev["type"] == "SL_UPDATE":
        return (
            f"🔄 <b>TRAILING SL GÜNCELLEME: {sym} {ev['direction']} (4H)</b>\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"💵 Giriş: <code>{fmt(ev['entry'], dec)}</code> | Son Fiyat: <code>{fmt(ev['close'], dec)}</code>\n"
            f"📉 Eski SL: <code>{fmt(ev['old_sl'], dec)}</code>\n"
            f"🛡️ <b>Yeni SL: <code>{fmt(ev['new_sl'], dec)}</code></b>\n"
            f"🔒 Kilitlenen/Mevcut R: <b>{ev['locked_r']:+.2f} R</b>\n"
            f"🕒 Mum: {res['last_candle_time_tsi']}"
        )

    if ev["type"] == "EXIT":
        icon = "✅" if ev["r_mult"] > 0 else "❌"
        pnl_usd = risk_usd * ev["r_mult"]
        return (
            f"{icon} <b>POZİSYON KAPANDI (SL): {sym} {ev['direction']} (4H)</b>\n"
            f"━━━━━━━━━━━━━━━━━━\n"
            f"💵 Giriş: <code>{fmt(ev['entry'], dec)}</code>\n"
            f"🏁 Çıkış (SL): <code>{fmt(ev['exit_price'], dec)}</code>\n"
            f"📊 Sonuç: <b>{ev['r_mult']:+.2f} R</b> (~{pnl_usd:+.2f}$)\n"
            f"🕒 Mum: {res['last_candle_time_tsi']}"
        )

    return ""


def build_status_report(results: list, balance: float, risk_pct: float) -> str:
    now_str = datetime.now(tz=TSI).strftime("%Y-%m-%d %H:%M TSİ")
    lines = [
        "🤖 <b>KRİPTO 4H DONCHIAN BOTU — GÜNCEL DURUM</b>",
        f"🕒 {now_str} | Kasa: ${balance:,.0f} | Risk: %{risk_pct*100:.2f}",
        "━━━━━━━━━━━━━━━━━━",
    ]
    for cfg, res in results:
        sym = cfg["symbol"]
        dec = cfg["decimals"]
        if res["pos"] == 1:
            r_now = (res["last_close"] - res["entry"]) / res["init_risk"]
            pos_str = f"🟢 <b>LONG</b> | Giriş: <code>{fmt(res['entry'], dec)}</code> | SL: <code>{fmt(res['current_sl'], dec)}</code> ({r_now:+.2f}R)"
        elif res["pos"] == -1:
            r_now = (res["entry"] - res["last_close"]) / res["init_risk"]
            pos_str = f"🔴 <b>SHORT</b> | Giriş: <code>{fmt(res['entry'], dec)}</code> | SL: <code>{fmt(res['current_sl'], dec)}</code> ({r_now:+.2f}R)"
        else:
            pos_str = (
                f"⚪ <b>NAKİTTE</b> (Trend: {res['trend_bias']})\n"
                f"   ↳ Kırılım: Üst <code>{fmt(res['next_dc_high'], dec)}</code> | Alt <code>{fmt(res['next_dc_low'], dec)}</code>"
            )
        lines.append(f"<b>{sym}</b> (N={cfg['N']}|ATR={cfg['atr_mult']}) | Fiyat: <code>{fmt(res['last_close'], dec)}</code>\n{pos_str}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Kripto 4H Donchian + Chandelier ATR Telegram Botu")
    parser.add_argument("--test", action="store_true", help="Telegram kanalina test & guncel durum mesaji gonderir")
    parser.add_argument("--status", action="store_true", help="Sadece terminale guncel durumu basar (Telegram atmaz)")
    args = parser.parse_args()

    token, chat_id, balance, risk_pct = get_config()
    state = load_state()
    results = []

    for cfg in STRATEGIES:
        sym = cfg["symbol"]
        df = fetch_closed_klines(sym)
        res = evaluate_strategy(df, cfg["N"], cfg["atr_mult"], cfg["use_ema"])
        results.append((cfg, res))

    if args.status:
        print(build_status_report(results, balance, risk_pct).replace("<b>", "").replace("</b>", "").replace("<code>", "").replace("</code>", ""))
        return

    if args.test:
        msg = build_status_report(results, balance, risk_pct)
        ok = send_telegram(token, chat_id, msg)
        print("Test mesaji Telegram kanalina gonderildi." if ok else "Test mesaji gonderilemedi.")
        return

    # Normal canli calisma modu (4H mum kapanislarinda)
    sent_count = 0
    for cfg, res in results:
        sym = cfg["symbol"]
        last_ms = res["last_candle_ms"]
        prev_ms = state.get(sym, {}).get("last_notified_ms", 0)

        if last_ms <= prev_ms:
            print(f"[{sym}] Son kapali mum ({res['last_candle_time_tsi']}) zaten islendi, geciliyor.")
            continue

        for ev in res["events"]:
            msg = format_event_message(sym, cfg, res, ev, balance, risk_pct)
            if msg:
                send_telegram(token, chat_id, msg)
                sent_count += 1

        state[sym] = {
            "last_notified_ms": last_ms,
            "last_candle_time_tsi": res["last_candle_time_tsi"],
            "pos": res["pos"],
            "current_sl": round(res["current_sl"], cfg["decimals"]) if res["pos"] != 0 else 0.0,
        }

    save_state(state)
    print(f"Tamamlandi. Gonderilen bildirim sayisi: {sent_count}")


if __name__ == "__main__":
    main()
