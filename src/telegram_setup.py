"""Finds your chat id from the bot token in .env, saves it, and sends a test message.
Usage: 1) put TELEGRAM_TOKEN in ~/fyp/.env  2) send any message to your bot  3) python telegram_setup.py"""
import requests
from config import BASE, TELEGRAM_TOKEN

if not TELEGRAM_TOKEN:
    raise SystemExit("TELEGRAM_TOKEN is empty in .env")
base = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}"
r = requests.get(f"{base}/getUpdates", timeout=15).json()
if not r.get("ok"):
    raise SystemExit(f"Telegram rejected the token: {r}")
chats = {u["message"]["chat"]["id"] for u in r["result"] if "message" in u}
if not chats:
    raise SystemExit("No messages yet - open your bot in Telegram, press Start / send 'hi', then rerun.")
chat_id = sorted(chats)[0]
lines = [l for l in (BASE / ".env").read_text().splitlines() if not l.startswith("TELEGRAM_CHAT_ID")]
lines.append(f"TELEGRAM_CHAT_ID={chat_id}")
(BASE / ".env").write_text("\n".join(lines) + "\n")
ok = requests.post(f"{base}/sendMessage", data={"chat_id": chat_id,
     "text": "AI Security System connected."}, timeout=15).ok
print("chat id saved; test message sent:", ok)
