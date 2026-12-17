"""Compare the backward-forward power flow of the environment with pandapower on the SimBench net for random injections."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandapower as pp
from gridrl import network
from gridrl.network import V_SLACK

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    f, meta = network.from_simbench()
    net, pos = meta["net"], meta["position"]
    inv = {v: k for k, v in pos.items()}
    net.load.p_mw = 0.0; net.load.q_mvar = 0.0
    net.sgen.p_mw = 0.0; net.sgen.q_mvar = 0.0
    if len(net.storage):
        net.storage.p_mw = 0.0; net.storage.q_mvar = 0.0
    net.ext_grid.vm_pu = V_SLACK
    # neutralise the tap so that the transformer ratio is nominal, as in the per-unit feeder model
    net.trafo["tap_pos"] = net.trafo["tap_neutral"]
    rng = np.random.default_rng(0)
    idx = []
    for b in range(f.n):
        idx.append(pp.create_sgen(net, bus=inv[b], p_mw=0.0, q_mvar=0.0))
    errs = []
    for trial in range(30):
        p = rng.normal(0, 0.004, f.n) + 0.002 * (trial % 3 - 1)
        q = rng.normal(0, 0.0015, f.n)
        net.sgen.loc[idx, "p_mw"] = p; net.sgen.loc[idx, "q_mvar"] = q
        pp.runpp(net, init="dc", tolerance_mva=1e-9, max_iteration=50)
        ref = np.array([net.res_bus.vm_pu.loc[inv[b]] for b in range(f.n)])
        mine = f.power_flow(p[:, None], q[:, None], tol=1e-10)["vm"][:, 0]
        errs.append(np.abs(ref - mine).max())
    out = {"max_abs_error_pu": float(max(errs)), "mean_of_max_error_pu": float(np.mean(errs)), "trials": len(errs)}
    (ROOT / "results" / "power_flow_check.json").write_text(json.dumps(out, indent=1))
    print(out)


if __name__ == "__main__":
    main()
