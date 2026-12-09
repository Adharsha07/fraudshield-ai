"""Stream synthetic transactions to the local API. Run: python simulate.py --n 200 --delay 0.2"""
import argparse
import time

import httpx

from fraudshield import data


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--delay", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=99)
    args = p.parse_args()

    df = data.generate(n=args.n, seed=args.seed)
    flagged = 0
    with httpx.Client(base_url=args.url, timeout=10) as client:
        for _, row in df.iterrows():
            payload = {k: row[k].item() for k in data.RAW_COLUMNS}
            r = client.post("/score", json=payload)
            r.raise_for_status()
            flagged += r.json()["flagged"]
            time.sleep(args.delay)
    print(f"Sent {args.n} simulated transactions, {flagged} flagged.")


if __name__ == "__main__":
    main()
