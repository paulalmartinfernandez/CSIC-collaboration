import requests
from cryoet_data_portal import Client, Run

RUN_ID = 35016
client = Client()
run = Run.get_by_id(client, RUN_ID)

total = 0
for ann in run.annotations:
    for f in ann.files:
        r = requests.head(f.https_path, allow_redirects=True)
        size = int(r.headers.get("Content-Length", 0))
        total += size
        print(f"{ann.object_name:45s} {f.format:12s} {size/1e6:8.1f} MB")

print(f"\nTOTAL: {total/1e9:.2f} GB")