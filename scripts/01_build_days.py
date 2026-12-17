"""Cache the hourly benchmark-feeder data of all 365 days: baseline demand, available PV and prices per bus (MW).

Demand = SimBench load + heat pumps + vehicles charging as soon as they connect (uncontrolled). The controllable devices are
the batteries at PV buses and the reactive power of the PV inverters. Stock assumptions are those of the scenario module.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
from gridrl import scenario

ROOT = Path(__file__).resolve().parents[1]


def ev_profile(a) -> np.ndarray:
    prof = np.zeros(24)
    if a.ev_kwh <= 0:
        return prof
    left = a.ev_kwh
    order = list(np.where(a.ev_window)[0])
    # window wraps midnight: start with the evening hours, then the morning hours of the same day (treated as the same day: stylised)
    order = [h for h in order if h >= 12] + [h for h in order if h < 12]
    for h in order:
        e = min(a.ev_kw, left)
        prof[h] = e
        left -= e
        if left <= 1e-9:
            break
    return prof


def main() -> None:
    w = scenario.World()
    n = w.feeder.n
    days = 365
    load = np.zeros((days, n, 24)); pv = np.zeros((days, n, 24)); price = np.zeros((days, 24))
    bkw = np.zeros(n); pvr = np.zeros(n)
    for d in range(days):
        for a in w.agents(d):
            load[d, a.bus] += (a.load + a.hp + ev_profile(a)) / 1000.0
            pv[d, a.bus] += a.pv / 1000.0
            bkw[a.bus] = a.battery_kw / 1000.0
            pvr[a.bus] = a.pv_rating / 1000.0
        price[d] = w.price(d)[0]
        if d % 60 == 0:
            print("day", d, flush=True)
    f = w.feeder
    np.savez_compressed(ROOT / "data" / "days.npz", load=load, pv=pv, price=price, batt_mw=bkw, pv_mw=pvr, parent=f.parent, r=f.r, x=f.x,
                        rating=f.rating, order=f.order)
    print("saved", load.shape, "battery MW", bkw.sum(), "PV MW", pvr.sum(), "peak load MW", load.sum(1).max())


if __name__ == "__main__":
    main()
