"""Telegram alerts. Silently logs locally if no token is configured."""
import cv2
import requests
from config import TELEGRAM_TOKEN, TELEGRAM_CHAT_ID, CAPTURES
from attendance import now

def save_snapshot(frame, tag):
    CAPTURES.mkdir(exist_ok=True)
    p = CAPTURES / f"{tag}_{now().replace(':', '-').replace(' ', '_')}.jpg"
    cv2.imwrite(str(p), frame)
    return p

def send_alert(text, image_path=None):
    print(f"[ALERT] {text}")
    if not (TELEGRAM_TOKEN and TELEGRAM_CHAT_ID):
        return False
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}"
    try:
        if image_path:
            with open(image_path, "rb") as f:
                r = requests.post(f"{url}/sendPhoto", data={"chat_id": TELEGRAM_CHAT_ID, "caption": text},
                                  files={"photo": f}, timeout=15)
        else:
            r = requests.post(f"{url}/sendMessage", data={"chat_id": TELEGRAM_CHAT_ID, "text": text}, timeout=15)
        return r.ok
    except requests.RequestException as e:
        print(f"[telegram] failed: {e}")
        return False
