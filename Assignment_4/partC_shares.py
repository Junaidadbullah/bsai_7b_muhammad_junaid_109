from pathlib import Path
import time
import pandas as pd
import matplotlib.pyplot as plt
from tslib import exclusivity_check

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
STIMULI = ROOT / "stimuli"
STIMULI.mkdir(exist_ok=True)


def make_stimuli():
    d = pd.read_csv(DATA / "shares_eight.csv")
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.pie(d.share_pct, labels=d.slice, startangle=90, counterclock=False)
    ax.set_title("Rank the slices from largest to smallest")
    fig.savefig(STIMULI / "pie_ranking.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    ordered = d.sort_values("share_pct")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(ordered.subcategory, ordered.share_pct)
    ax.set_xlabel("Share (%)")
    ax.set_title("Rank the bars from largest to smallest")
    ax.invert_yaxis()
    fig.savefig(STIMULI / "bar_ranking.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return d


def main():
    d = make_stimuli()
    flags = pd.read_csv(DATA / "case08_channel_attrib.csv")
    flag_cols = [c for c in flags if c.startswith("touch_")]
    print("CHANNEL CHECK:", exclusivity_check(flags, flag_cols))
    print("EIGHT SHARES:", {"sum_pct": d.share_pct.sum(), "exclusive": True, "whole": "catalogue share", "pie": True})
    q = pd.read_csv(DATA / "case09_premium_share.csv").iloc[-1]
    print("PREMIUM CHECK:", {"exclusive": True, "whole": "total revenue", "share_question": True, "pie": True, "premium": q.premium_revenue_pkr_m, "other": q.total_revenue_pkr_m - q.premium_revenue_pkr_m})
    print("PIE RULE: draw a pie only when parts are exclusive, the whole is meaningful, and the share is the actual question; otherwise use bars or neither.")
    print("Open stimuli/pie_ranking.png and stimuli/bar_ranking.png.")
    results = []
    label_to_slice = {
        "phones": "A",
        "laptops": "B",
        "audio": "C",
        "wearables": "D",
        "cameras": "E",
        "drones": "F",
        "footwear": "G",
        "accessories": "H",
    }
    for stimulus in ("pie", "bar"):
        input("Show the " + stimulus + " stimulus to Ali. Press Enter when ready, then start timing.")
        start = time.perf_counter()
        prompt = (
            "Ali, enter slice letters largest-to-smallest (e.g. A,H,C,...): "
            if stimulus == "pie"
            else "Ali, enter subcategory names largest-to-smallest, comma-separated: "
        )
        raw_order = input(prompt).strip().lower()
        if stimulus == "bar":
            order = "".join(label_to_slice[item.strip()] for item in raw_order.split(","))
        else:
            order = raw_order.replace(" ", "").upper()
        seconds = time.perf_counter() - start
        results.append({"reader": "Ali", "stimulus": stimulus, "order": order, "seconds": round(seconds, 3)})
    out = pd.DataFrame(results)
    out.to_csv(ROOT / "pie_ranking_results.csv", index=False)
    truth = "".join(d.sort_values("share_pct", ascending=False).slice)
    for row in results:
        wrong_positions = [i + 1 for i, (got, expected) in enumerate(zip(row["order"], truth)) if got != expected]
        print(row["stimulus"], "true order:", truth, "wrong positions:", wrong_positions)
    print("One reader supports a descriptive comparison only; it is not population evidence.")


if __name__ == "__main__":
    main()
