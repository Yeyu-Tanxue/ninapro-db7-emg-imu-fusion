import csv
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from scipy.io import loadmat
from experiment import capg_spatial_rms, classify, EPS, CAPG_TEST

def compare(s):
    keys = [(g,t) for g in range(1,9) for t in range(1,11)]
    with ZipFile(f"data/capg/dba-s{s}.zip") as z:
        grids = []
        for g,t in keys:
            with z.open(f"{s:03}-{g:03}-{t:03}.mat") as f:
                rec = loadmat(f)
            assert tuple(rec[k].item() for k in ("subject","gesture","trial")) == (s,g,t)
            grids.append(capg_spatial_rms(rec["data"]))
    x = np.concatenate(grids)
    y,r = np.repeat(keys,10,axis=0).T
    trial = np.repeat(np.arange(80),10)
    with np.load(f"results/capg_s{s:02}_predictions.npz") as ref:
        truth = ref["truth"]
        assert np.array_equal(y[np.isin(r,CAPG_TEST)],truth)
        def predict(a):
            _,p = classify(np.log(a.reshape(800,-1)+EPS),y,r,trial,CAPG_TEST,np.arange(1,9))
            return p

        rows = {}
        for step in (2,4):
            n = 128//step**2
            pooled = predict(x.reshape(800,8//step,step,16//step,step).mean(axis=(2,4)))
            if n==32:
                np.testing.assert_array_equal(pooled,ref["Pooled 32"])
            row = [s, (truth==pooled).mean()]
            for i,j in np.ndindex(step,step):
                pred = predict(x[:,i::step,j::step])
                if (i,j)==(0,0):
                    np.testing.assert_array_equal(pred,ref[f"Sparse {n}"])
                row.append((truth==pred).mean())
            rows[n] = row
    return rows

if __name__ == "__main__":
    rows = [compare(s) for s in range(1,19)]
    for n,filename,headers in [
        (32,"capg_offsets.csv",["top_left","top_right","bottom_left","bottom_right"]),
        (8,"capg_offsets8.csv",[f"r{i+1}c{j+1}" for i,j in np.ndindex(4,4)])]:
        with (Path("results")/filename).open("w",newline="") as f:
            w=csv.writer(f)
            w.writerow(["subject","pooled",*headers])
            w.writerows(r[n] for r in rows)
