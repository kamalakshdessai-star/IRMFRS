import os
import time
import json
import requests
import sys

sys.stdout.reconfigure(encoding="utf-8")

# -------------------------------
# CONFIG
# -------------------------------
TOKEN = "8749601932:AAEGoIk8AjEzOlX7vzoPbEhI5_yv5XvCcqA"
WATCH_FOLDER = r"C:\Users\Kamlaksh\Desktop\Dlink Proj\sus images"
DEVICE_ID = "DCS-F5615-L1C"

CHECK_INTERVAL = 2  # seconds

# -------------------------------
# LOAD CHAT ID
# -------------------------------
def get_chat_id(device_id):
    try:
        with open("devices.json", "r") as f:
            db = json.load(f)
            return db.get(device_id)
    except:
        return None

# -------------------------------
# SEND IMAGE
# -------------------------------
def send_image(chat_id, image_path):

    url = f"https://api.telegram.org/bot{TOKEN}/sendPhoto"

    try:
        # 🔹 Extract filename
        filename = os.path.basename(image_path)

        # 🔹 Get timestamp from file creation time
        timestamp = os.path.getctime(image_path)
        time_str = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(timestamp))

        with open(image_path, "rb") as img:
            files = {"photo": img}
            data = {
                "chat_id": chat_id,
                "caption": (
                    f"🚨 Alert from {DEVICE_ID}\n"
                    f"📁 File: {filename}\n"
                    f"🕒 Time: {time_str}"
                )
            }

            response = requests.post(url, data=data, files=files)
            print("✅ Sent:", filename)

    except Exception as e:
        print("❌ Error:", e)

# -------------------------------
# GET LATEST IMAGE
# -------------------------------
def get_latest_image(folder):

    files = [
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    if not files:
        return None

    return max(files, key=os.path.getctime)

# -------------------------------
# MAIN LOOP
# -------------------------------
def watch_folder():

    print("👀 Watching folder... (Press CTRL+C to stop)")

    chat_id = get_chat_id(DEVICE_ID)

    if not chat_id:
        print("❌ Device not paired!")
        return

    last_sent = None

    try:
        while True:

            latest = get_latest_image(WATCH_FOLDER)

            if latest and latest != last_sent:
                send_image(chat_id, latest)
                last_sent = latest

            time.sleep(CHECK_INTERVAL)

    except KeyboardInterrupt:
        print("\n🛑 Stopped watching folder safely.")

# -------------------------------
# RUN
# -------------------------------
if __name__ == "__main__":
    watch_folder()