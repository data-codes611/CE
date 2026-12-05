"""Reproduce v4 and separate edge reversal from absence on aligned bootstrap draws."""
from pathlib import Path

import numpy as np
import pandas as pd

from panel import STABLE_FREQUENCY, blocks, fit, preprocess
from public_case import (BOOTSTRAP_DRAWS, BLOCK_LENGTH, KEY, NODES, RESULTS,
                         SEED, checked_array)

SUPPORTS = {
    "v4": {},
    "two-way effects": {"stage": 2},
}


def run():
    cells = pd.read_csv(RESULTS / "public_lgfv_sample.csv")
    x = checked_array(cells, KEY, list(NODES))
    assert x.shape == (11,20,6)
    adjusted, std, ranks, before = preprocess(x)
    recovery = pd.read_csv(RESULTS / "public_lgfv_edges.csv")
    ref = np.zeros((3,6,6))
    for r in recovery.itertuples():
        ref[r.lag,NODES.index(r.target),NODES.index(r.source)] = r.frequency
    retained = std**2 / np.var(before,axis=(0,1))
    np.testing.assert_allclose(np.var(adjusted,axis=(0,1)),1)
    pd.DataFrame({"node":NODES,"rank":ranks,"fraction_FE_variance_after_PCA":retained}).to_csv(
        RESULTS/"iteration_v4_factor_variation.csv",index=False
    )
    alt = cells.SPR_Equal
    market = {"weight_correlation": cells.SPR.corr(alt),
              "weight_absolute_gap_median_bps": (cells.SPR-alt).abs().median(),
              "weight_absolute_gap_max_bps": (cells.SPR-alt).abs().max(),
              "mean_eligible_bonds": cells.n_bond_codes.mean()}
    pd.DataFrame([market]).to_csv(RESULTS/"iteration_v4_weight_comparison.csv",index=False)
    rng = np.random.default_rng(SEED)
    draws = [blocks(x.shape[1],BLOCK_LENGTH,rng) for _ in range(BOOTSTRAP_DRAWS)]
    for settings, opts in SUPPORTS.items():
        selected = fit(x,finance_nodes=(5,),**opts)["support"]
        boot = np.array([fit(x[:,idx],segments=seam,finance_nodes=(5,),**opts)["support"]
                         for idx,seam in draws])
        freq = boot.mean(axis=0)
        if settings == "v4":
            np.testing.assert_allclose(freq,ref,atol=1e-14)
        cases = [
            ("DRI-PCY skeleton",boot[:,0,2,3] | boot[:,0,3,2]),
            ("FLD-SPR skeleton",boot[:,0,1,5] | boot[:,0,5,1]),
            ("FLD→SPR current",boot[:,0,5,1]),
            ("SPR→FLD current",boot[:,0,1,5]),
            ("EHD→SPR any lag",boot[:,:,5,0].any(axis=1)),
            ("EHD→SPR lag two",boot[:,2,5,0]),
        ]
        rows = [{"case": label,"inclusions": int(mask.sum()),"frequency":mask.mean()}
                for label,mask in cases]
        rows.append({"case":"Selected directions strictly above 0.75",
                     "inclusions":int((selected & (freq > STABLE_FREQUENCY)).sum()),"frequency":np.nan})
        pd.DataFrame(rows).to_csv(RESULTS/f"iteration_v4_{'original' if settings=='v4' else 'two_way'}.csv",
                                  index=False)
        print(settings, pd.DataFrame(rows).to_string(index=False),flush=True)
    print(pd.DataFrame({"node":NODES,"rank":ranks,"retained_variance":retained}).to_string(index=False))
    print(market,flush=True)


if __name__ == "__main__":
    run()

