import json
import random
import string
import sys

sys.stdout.reconfigure(encoding="utf-8")

PAIR_FILE = "pairing.json"

def generate_code():
    return ''.join(random.choices(string.ascii_uppercase + string.digits, k=6))

def create_pairing(device_id):
    try:
        with open(PAIR_FILE, "r") as f:
            db = json.load(f)
    except:
        db = {}

    code = generate_code()
    db[code] = device_id

    with open(PAIR_FILE, "w") as f:
        json.dump(db, f, indent=4)

    print("", flush=True)
    print("=" * 44, flush=True)
    print(f"   PAIRING CODE  :  {code}", flush=True)
    print(f"   Send to user  :  /pair {code}", flush=True)
    print("=" * 44, flush=True)
    print("", flush=True)

    return code


# TEST
create_pairing("DCS-F5615-L1C")
