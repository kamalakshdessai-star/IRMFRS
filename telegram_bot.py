import json
from telegram import Update
from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, filters, ContextTypes

TOKEN = "8749601932:AAEGoIk8AjEzOlX7vzoPbEhI5_yv5XvCcqA"
PAIR_FILE = "pairing.json"
DEVICE_FILE = "devices.json"

# Temporary storage (chat_id → code)
pending_users = {}

# -------------------------------
# LOAD / SAVE
# -------------------------------
def load(file):
    try:
        with open(file, "r") as f:
            return json.load(f)
    except:
        return {}

def save(file, data):
    with open(file, "w") as f:
        json.dump(data, f, indent=4)

# -------------------------------
# START
# -------------------------------
async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "🔐 Secure Pairing System\n\n"
        "Step 1:\n"
        "/pair <CODE>\n\n"
        "Example:\n"
        "/pair A7K9P2\n\n"
        "Step 2:\n"
        "After verification, enter your device model number\n\n"
        "Example:\n"
        "DCS-F5615-L1C"
    )

# -------------------------------
# STEP 1 — RECEIVE CODE
# -------------------------------
async def pair(update: Update, context: ContextTypes.DEFAULT_TYPE):

    if len(context.args) == 0:
        await update.message.reply_text("❌ Enter pairing code.\nExample:\n/pair A7K9P2")
        return

    code = context.args[0].upper()
    chat_id = update.message.chat_id

    pairing_db = load(PAIR_FILE)

    if code not in pairing_db:
        await update.message.reply_text("❌ Invalid or expired code")
        return

    # store temporarily
    pending_users[chat_id] = code

    await update.message.reply_text("✅ Code verified!\n\nNow enter your device model number:")

# -------------------------------
# STEP 2 — RECEIVE MODEL NUMBER
# -------------------------------
async def receive_model(update: Update, context: ContextTypes.DEFAULT_TYPE):

    chat_id = update.message.chat_id
    model = update.message.text.strip().upper()

    if chat_id not in pending_users:
        return  # ignore unrelated messages

    code = pending_users[chat_id]
    pairing_db = load(PAIR_FILE)

    # verify again
    if code not in pairing_db:
        await update.message.reply_text("❌ Code expired. Try again.")
        return

    device_id_expected = pairing_db[code]

    # OPTIONAL CHECK (recommended)
    if model != device_id_expected:
        await update.message.reply_text("❌ Model number does not match code!")
        return

    # save mapping
    device_db = load(DEVICE_FILE)
    device_db[model] = chat_id
    save(DEVICE_FILE, device_db)

    # remove used code
    del pairing_db[code]
    save(PAIR_FILE, pairing_db)

    # clear pending
    del pending_users[chat_id]

    await update.message.reply_text(f"✅ Device {model} paired successfully!")

# -------------------------------
# MAIN
# -------------------------------
app = ApplicationBuilder().token(TOKEN).build()

app.add_handler(CommandHandler("start", start))
app.add_handler(CommandHandler("pair", pair))
app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, receive_model))

print("Bot running...")
app.run_polling()