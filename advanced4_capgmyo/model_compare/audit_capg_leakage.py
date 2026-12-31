import argparse
import csv
import hashlib
import io
import json
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from scipy.io import loadmat
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiment import CAPG_TEST, ROOT, capg_features, capg_spatial_rms, classify
from fit_alternatives import SEED
from prepare_inputs import CACHE, SUBJECTS

OUT = ROOT / "model_compare" / "capg_leakage_audit"
CLASSES = np.arange(1, 9)
KEYS = [(gesture, repetition) for gesture in CLASSES for repetition in range(1, 11)]
SAMPLES, WINDOW, WINDOWS = 1000, 100, 10
PERMUTATIONS = 32


def digest(x):
    data = np.ascontiguousarray(x, dtype="<f8")
    return hashlib.blake2b(data, digest_size=16).digest()


def read_trials(subject):
    archive_path = ROOT / "data" / "capg" / f"dba-s{subject}.zip"
    items = {}
    with ZipFile(archive_path) as archive:
        for name in archive.namelist():
            m = re.fullmatch(r"(\d{3})-(\d{3})-(\d{3})\.mat", Path(name).name)
            if not m:
                continue
            ids = tuple(map(int, m.groups()))
            assert ids[0] == subject and ids[1:] not in items
            raw = loadmat(io.BytesIO(archive.read(name)), variable_names=("subject", "gesture", "trial", "data"))
            assert tuple(raw[k].item() for k in ("subject", "gesture", "trial")) == ids
            signal = np.ascontiguousarray(raw["data"], dtype="<f8").copy()
            assert signal.shape == (SAMPLES, 128) and np.isfinite(signal).all()
            signal[signal == 0.] = 0.
            items[ids[1:]] = signal
    assert set(items) == set(KEYS)
    return np.stack([items[k] for k in KEYS])


def overlaps(train, test):
    hashes = {digest(row) for row in train}
    return sum(digest(row) in hashes for row in test)


def fit_predict(x, truth, train, labels=None):
    model = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(
        solver="lsqr", shrinkage="auto", priors=np.full(len(CLASSES), 1 / len(CLASSES))))
    model.fit(x[train], truth[train] if labels is None else labels)
    np.testing.assert_allclose(model[0].mean_, x[train].mean(axis=0), atol=1e-12)
    return model.predict(x[~train])


def run(subject):
    tag = f"capg_s{subject:02d}"
    raw = read_trials(subject)
    trial_test = np.isin([r for _, r in KEYS], CAPG_TEST)
    truth, reps = np.repeat(KEYS, WINDOWS, axis=0).T
    trials = np.repeat(np.arange(len(KEYS)), WINDOWS)
    test = np.repeat(trial_test, WINDOWS)
    assert test.sum() == (~test).sum() == 400 and set(trials[test]).isdisjoint(trials[~test])
    windows = raw.reshape(-1, WINDOW, 128)
    duplicate_trials = overlaps(raw[~trial_test], raw[trial_test])
    duplicate_windows = overlaps(windows[~test], windows[test])
    duplicate_frames = overlaps(raw[~trial_test].reshape(-1, 128), raw[trial_test].reshape(-1, 128))
    features = capg_features(np.concatenate([capg_spatial_rms(x) for x in raw]))
    with (np.load(ROOT / "results" / f"{tag}_predictions.npz") as lda,
          np.load(CACHE / f"{tag}.npz") as cache,
          np.load(ROOT / "model_compare" / "capg_xgb" / f"{tag}.npz") as xgb):
        for k, v in (("truth", truth), ("repetition", reps), ("trial", trials)):
            np.testing.assert_array_equal(lda[k], v[test])
            np.testing.assert_array_equal(xgb[k], v[test])
            np.testing.assert_array_equal(cache[k], v)
        np.testing.assert_array_equal(cache["test"], test)
        np.testing.assert_allclose(cache["x"], features["Full 128"], atol=2e-6, rtol=1e-6)
        scores, identical_feature_windows = {}, {}
        for key, x in features.items():
            result, p = classify(x, truth, reps, trials, CAPG_TEST, CLASSES)
            np.testing.assert_array_equal(p, lda[key])
            scores[key] = result["balanced_accuracy"]
            identical_feature_windows[key] = overlaps(x[~test], x[test])

    full = features["Full 128"]
    earlier = reps <= 5
    p = fit_predict(full, truth, earlier)
    chronological = float(balanced_accuracy_score(truth[~earlier], p))
    rng = np.random.default_rng(SEED + subject)
    labels = truth[~test].reshape(-1, WINDOWS)[:, 0]
    shuffled = []
    for _ in range(PERMUTATIONS):
        p = fit_predict(full, truth, ~test, labels=np.repeat(rng.permutation(labels), WINDOWS))
        shuffled.append(float(balanced_accuracy_score(truth[test], p)))
    result = {"subject": subject, "trials": len(KEYS), "test_windows": int(test.sum()),
              "duplicate_trials": duplicate_trials, "duplicate_windows": duplicate_windows,
              "duplicate_frames": duplicate_frames, "identical_feature_windows": identical_feature_windows,
              "lda_scores": scores, "chronological_lda128": chronological, "shuffled_trial_labels": shuffled}
    print(tag, f"duplicates {duplicate_trials}/{duplicate_windows}/{duplicate_frames}",
          f"odd-even {scores['Full 128']:.4f}", f"early-late {chronological:.4f}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = [t.result() for t in as_completed([pool.submit(run, s) for s in SUBJECTS["capg"]])]
    results.sort(key=lambda x: x["subject"])
    assert len(results) == 18 and sum(r["trials"] for r in results) == 1440
    assert sum(r["test_windows"] for r in results) == 7200
    summary = {key: sum(r[key] for r in results) for key in ("trials", "test_windows", "duplicate_trials", "duplicate_windows", "duplicate_frames")}
    summary["identical_feature_windows"] = {k: sum(r["identical_feature_windows"][k] for r in results)
                                             for k in results[0]["identical_feature_windows"]}
    summary["lda_scores"] = {k: float(np.mean([r["lda_scores"][k] for r in results])) for k in results[0]["lda_scores"]}
    summary["chronological_lda128"] = float(np.mean([r["chronological_lda128"] for r in results]))
    negative = np.array([r["shuffled_trial_labels"] for r in results])
    summary["shuffled_trial_labels_mean"] = float(negative.mean())
    summary["shuffled_trial_labels_repeats_per_subject"] = PERMUTATIONS
    (OUT / "audit.json").write_text(json.dumps({"summary": summary, "subjects": results}, indent=2) + "\n")
    rows = [{"subject": r["subject"], "odd_even_lda128": r["lda_scores"]["Full 128"],
             "chronological_lda128": r["chronological_lda128"], "shuffled_labels_mean": float(np.mean(r["shuffled_trial_labels"]))}
             for r in results]
    with (OUT / "subject_checks.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    dest = OUT.parent / "CapgMyo_DBa_Leakage_Audit.zip"
    temp = dest.with_suffix(".zip.part")
    with ZipFile(temp, "w", ZIP_DEFLATED) as z:
        for path in (Path(__file__), OUT / "audit.json", OUT / "subject_checks.csv"):
            z.write(path, path.name)
    with ZipFile(temp) as z:
        assert len(z.namelist()) == 3 and z.testzip() is None
    temp.replace(dest)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
