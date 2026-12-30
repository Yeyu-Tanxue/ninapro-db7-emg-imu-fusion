import argparse
import csv
import hashlib
import io
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
import sklearn
from scipy.io import loadmat
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
DB7_TEST = (2, 5)
DB7_MAT_SUBJECT_IDS = {18: 19, 21: 1, 22: 2}
CAPG_TEST = (2, 4, 6, 8, 10)
EPS = 1e-12
DB7_KEYS = ("subject", "exercise", "emg", "acc", "gyro", "mag", "stimulus",
            "repetition", "restimulus", "rerepetition")
COLORS = {"sEMG": "#146e76", "IMU": "#7969a2", "Fusion": "#c35835"}


def signal_windows(labels, repetitions, length, hop):
    assert labels.ndim == 1 and labels.shape == repetitions.shape
    changes = (labels[1:] != labels[:-1]) | (repetitions[1:] != repetitions[:-1])
    edges = np.r_[0, np.flatnonzero(changes) + 1, len(labels)]
    last_rep, trial = 0, 0
    starts, classes, groups, trials, trial_classes = [], [], [], [], []
    last_label = 0
    for start, end in zip(edges[:-1], edges[1:]):
        label, rep = int(labels[start]), int(repetitions[start])
        if label > 0:
            if rep not in range(1, 7):
                raise ValueError(f"Unexpected movement repetition {rep} for label {label}")
            trial += 1
            last_rep = rep
            last_label = label
        if last_rep == 0 or end - start < length:
            continue
        offsets = np.arange(start, end - length + 1, hop)
        starts.extend(offsets)
        classes.extend([label] * len(offsets))
        groups.extend([last_rep] * len(offsets))
        trials.extend([trial] * len(offsets))
        trial_classes.extend([last_label] * len(offsets))
    return tuple(np.asarray(a, dtype=np.int32) for a in (starts, classes, groups, trials, trial_classes))


def window_statistics(emg, imu, starts, length):
    emg_features, imu_features = [], []
    offsets = np.arange(length)
    for index in range(0, len(starts), 128):
        samples = starts[index:index + 128, None] + offsets
        signal = emg[samples]
        log_rms = np.log(np.sqrt(np.mean(np.square(signal), axis=1)) + EPS)
        log_wl = np.log(np.mean(np.abs(np.diff(signal, axis=1)), axis=1) + EPS)
        sign = signal > np.mean(signal, axis=1, keepdims=True)
        zc_rate = np.mean(sign[:, 1:] != sign[:, :-1], axis=1)
        emg_features.append(np.concatenate([log_rms, log_wl, zc_rate], axis=1))
        signals = [sensor[samples] for sensor in imu]
        imu_features.append(np.concatenate([stat(data, axis=1) for data in signals
                                            for stat in (np.mean, np.std)], axis=1))
    return np.concatenate(emg_features), np.concatenate(imu_features)


def classify(features, truth, repetitions, trials, test_reps, classes):
    test = np.isin(repetitions, test_reps)
    assert set(trials[test]).isdisjoint(trials[~test]), "One trial spans train and test"
    assert np.array_equal(np.unique(truth[test]), classes), "Missing test classes"
    assert np.array_equal(np.unique(truth[~test]), classes), "Missing training classes"
    if not np.isfinite(features).all():
        raise ValueError("Nonfinite features")
    model = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(
        solver="lsqr", shrinkage="auto", priors=np.full(len(classes), 1 / len(classes))))
    model.fit(features[~test], truth[~test])
    predicted = model.predict(features[test])
    matrix = confusion_matrix(truth[test], predicted, labels=classes)
    tp = matrix.diagonal()
    true_count = matrix.sum(axis=1)
    predicted_count = matrix.sum(axis=0)
    assert np.all(true_count > 0) and matrix.sum() == test.sum()
    score = {"accuracy": float(tp.sum() / matrix.sum()),
             "balanced_accuracy": float((tp / true_count).mean()),
             "macro_f1": float((2 * tp / (true_count + predicted_count)).mean()),
             "train_windows": int((~test).sum()), "test_windows": int(test.sum()),
             "n_features": int(features.shape[1]), "confusion": matrix.tolist()}
    return score, predicted


def read_db7(archive, member):
    with archive.open(member) as handle:
        raw = loadmat(io.BytesIO(handle.read()), variable_names=DB7_KEYS)
    missing = set(DB7_KEYS) - raw.keys()
    if missing:
        raise ValueError(f"{member} missing {sorted(missing)}")
    return raw


def plot_db7_example(raw, subject, out):
    nominal, corrected = (raw[key].ravel() for key in ("stimulus", "restimulus"))
    nominal_rep = raw["repetition"].ravel()
    first = np.flatnonzero(nominal > 0)[0]
    start = max(0, first - 2_000)
    end = min(len(nominal), start + 24 * 2_000)
    i = np.arange(start, end, 4)
    t = (i - first) / 2_000
    fig, axes = plt.subplots(4, figsize=(10.5, 6.4), sharex=True, layout="constrained",
                            gridspec_kw={"height_ratios": [2, 1.6, 1, 0.9]})
    for ax in axes:
        ax.fill_between(t, 0, 1, where=nominal[i] > 0, transform=ax.get_xaxis_transform(),
                        color="#d4ebe4", alpha=0.55, step="post", linewidth=0)
    axes[0].plot(t, raw["emg"][i, 0], linewidth=0.6, color="#146e76", label="Channel 1")
    axes[0].plot(t, raw["emg"][i, 7], linewidth=0.5, alpha=0.68, color="#c35835", label="Channel 8")
    axes[0].legend(loc="upper right", ncols=2)
    axes[0].set_ylabel("sEMG\n(file units)")
    axes[1].plot(t, raw["acc"][i, :3], linewidth=0.8, label=["X", "Y", "Z"])
    axes[1].set_ylabel("Accelerometer\n(file units)")
    axes[1].legend(loc="upper right", ncols=3)
    axes[2].step(t, nominal[i], where="post", linewidth=1.0, color="#778385", label="Cue")
    axes[2].step(t, corrected[i], where="post", linewidth=1.1, color="#c35835", label="Relabeled")
    axes[2].legend(loc="upper right", ncols=2)
    axes[2].set_ylabel("Class ID")
    axes[3].step(t, nominal_rep[i], where="post", color="#146e76", linewidth=1.0)
    axes[3].set_ylabel("Cue rep.")
    axes[3].set_xlabel("Time relative to first cue (s)")
    fig.savefig(out / f"db7_s{subject:02d}_waveform.png", dpi=160)
    plt.close(fig)
    edges = np.r_[0, np.flatnonzero(nominal[1:] != nominal[:-1]) + 1, len(nominal)]
    active = nominal[edges[:-1]] > 0
    onset = edges[:-1][active]
    movement = np.flatnonzero((corrected > 0) & np.r_[True, corrected[1:] != corrected[:-1]])
    return {"first_three_cue_s": ((onset[:3] - first) / 2_000).tolist(),
            "first_three_relabeled_s": ((movement[:3] - first) / 2_000).tolist(),
            "first_three_cue_durations_s": (np.diff(edges)[active][:3] / 2_000).tolist(),
            "first_two_rest_durations_s": ((onset[1:3] - edges[1:][active][:2]) / 2_000).tolist()}


def db7_subject(subject, path, out):
    collected = []
    protocol = []
    waveform = None
    with ZipFile(path) as archive:
        members = sorted(name for name in archive.namelist() if name.lower().endswith(".mat"))
        if len(members) != 2:
            raise ValueError(f"{path} should contain exactly two exercise files")
        for exercise, member in enumerate(members, 1):
            raw = read_db7(archive, member)
            emg = raw["emg"]
            imu = [raw[key] for key in ("acc", "gyro", "mag")]
            labels = raw["restimulus"].ravel().astype(np.int32)
            reps = raw["rerepetition"].ravel().astype(np.int32)
            mat_subject = int(raw["subject"].item())
            expected_mat_subject = DB7_MAT_SUBJECT_IDS.get(subject, subject)
            assert Path(member).name.lower() == f"s{subject}_e{exercise}_a1.mat", member
            assert mat_subject == expected_mat_subject and raw["exercise"].item() == exercise, (
                subject, member, mat_subject, raw["exercise"].item())
            assert emg.shape == (len(labels), 12) and reps.shape == labels.shape
            assert all(x.shape == (len(labels), 36) for x in imu)
            n_movements = 17 if exercise == 1 else (21 if subject == 21 else 23)
            assert labels.min() == 0
            ids = np.unique(labels[labels > 0])
            if exercise == 2 and np.array_equal(ids, np.arange(1, n_movements + 1)):
                labels[labels > 0] += 17
            first_class = 1 if exercise == 1 else 18
            expected = np.arange(first_class, first_class + n_movements)
            assert np.array_equal(np.unique(labels[labels > 0]), expected), (subject, exercise, ids)
            starts, target, repetition, trial, trial_class = signal_windows(labels, reps, 400, 200)
            for label in expected:
                assert np.array_equal(np.unique(repetition[target == label]), np.arange(1, 7)), (
                    subject, exercise, label, np.unique(repetition[target == label]))
            emg_x, imu_x = window_statistics(emg, imu, starts, 400)
            assert emg_x.shape == (len(target), 36) and imu_x.shape == (len(target), 216)
            sample_count = len(emg)
            protocol.append({"exercise": exercise, "mat_subject": mat_subject,
                             "samples": sample_count, "movement_classes": n_movements,
                             "windows": len(starts), "archive_member": member})
            if subject == 1 and exercise == 1:
                waveform = plot_db7_example(raw, subject, out)
            collected.append((emg_x, imu_x, target, repetition, trial + 10_000 * exercise,
                              starts, np.full(len(target), exercise, dtype=np.int8), trial_class))
            del raw, emg, imu

    emg_x, imu_x, truth, repetitions, trials, starts, exercises, trial_classes = [
        np.concatenate(a) for a in zip(*collected)]
    fusion = np.concatenate([emg_x, imu_x], axis=1)
    predictions = {}
    results = {"subject": subject, "cohort": "Intact" if subject < 21 else "Amputee",
               "exercises": protocol, "waveform": waveform, "scores": {}}
    for scope, classes in [("common", np.arange(39)), ("native", np.unique(truth))]:
        use = np.isin(trial_classes, classes)
        test = use & np.isin(repetitions, DB7_TEST)
        preds = {"truth": truth[test], "repetition": repetitions[test], "trial": trials[test],
                 "start_sample": starts[test], "exercise": exercises[test]}
        condition = {"labels": classes.tolist(), "models": {}}
        for mode, features in (("sEMG", emg_x), ("IMU", imu_x), ("Fusion", fusion)):
            score, preds[mode] = classify(features[use], truth[use], repetitions[use], trials[use],
                                          DB7_TEST, classes)
            condition["models"][mode] = score
        for name, data in preds.items():
            predictions[f"{scope}_{name}"] = data
        results["scores"][scope] = condition
    active_train = (truth > 0) & ~np.isin(repetitions, DB7_TEST)
    rest_train = (truth == 0) & ~np.isin(repetitions, DB7_TEST)
    rms_by_channel = np.median(emg_x[active_train, :12], axis=0) - np.median(emg_x[rest_train, :12], axis=0)
    results["training_emg_median_active_rest_db"] = float(np.median(rms_by_channel) * 20 / np.log(10))
    save_result(out, f"db7_s{subject:02d}", results, predictions)
    return results


def capg_spatial_rms(signal):
    assert signal.shape == (1000, 128) and np.isfinite(signal).all()
    grid = signal.reshape(10, 100, 16, 8).transpose(0, 1, 3, 2)
    energy = np.mean(np.square(grid), axis=1)
    assert energy.shape == (10, 8, 16)
    return np.sqrt(energy)


def capg_features(rms):
    return {"Full 128": np.log(rms.reshape(-1, 128) + EPS),
            "Sparse 32": np.log(rms[:, ::2, ::2].reshape(-1, 32) + EPS),
            "Sparse 8": np.log(rms[:, ::4, ::4].reshape(-1, 8) + EPS),
            "Pooled 32": np.log(rms.reshape(-1, 4, 2, 8, 2).mean(axis=(2, 4)).reshape(-1, 32) + EPS)}


def plot_capg_example(maps, out):
    vmax = np.percentile(maps, 99)
    fig, axes = plt.subplots(2, 4, figsize=(10.8, 5.2), layout="constrained")
    for index, ax in enumerate(axes.flat):
        im = ax.imshow(maps[index], cmap="magma", vmin=0, vmax=vmax, interpolation="nearest")
        ax.set_title(f"Gesture {index + 1}")
        ax.set_xticks([0, 5, 10, 15], [1, 6, 11, 16])
        ax.set_yticks([0, 3, 7], [1, 4, 8])
    fig.supxlabel("Grid column")
    fig.supylabel("Grid row")
    fig.colorbar(im, ax=axes, label="Median window RMS (file units)", shrink=0.82, extend="max")
    fig.savefig(out / "capg_s01_grid.png", dpi=160)
    plt.close(fig)


def capg_subject(subject, path, out):
    items = {}
    with ZipFile(path) as archive:
        for member in archive.namelist():
            name = Path(member).name
            match = re.fullmatch(r"(\d{3})-(\d{3})-(\d{3})\.mat", name)
            if not match:
                continue
            ids = tuple(map(int, match.groups()))
            assert ids[0] == subject and ids[1:] not in items
            with archive.open(member) as handle:
                raw = loadmat(io.BytesIO(handle.read()))
            assert tuple(raw[key].item() for key in ("subject", "gesture", "trial")) == ids
            items[ids[1:]] = capg_spatial_rms(raw["data"])

    keys = [(gesture, trial) for gesture in range(1, 9) for trial in range(1, 11)]
    assert set(items) == set(keys), f"Subject {subject} should provide 80 distinct trials"
    rms = np.concatenate([items[key] for key in keys])
    truth, repetitions = np.repeat(keys, 10, axis=0).T
    trials = np.repeat(np.arange(len(keys)), 10)
    classes = np.arange(1, 9)
    test = np.isin(repetitions, CAPG_TEST)
    predictions = {"truth": truth[test], "repetition": repetitions[test], "trial": trials[test]}
    scores = {}
    for mode, features in capg_features(rms).items():
        scores[mode], predictions[mode] = classify(features, truth, repetitions, trials, CAPG_TEST, classes)
    if subject == 1:
        plot_capg_example(np.stack([np.median(items[(g, 1)], axis=0) for g in classes]), out)
    result = {"subject": subject, "trials": len(keys), "labels": classes.tolist(), "models": scores}
    save_result(out, f"capg_s{subject:02d}", result, predictions)
    return result


def save_result(out, name, result, predictions):
    np.savez_compressed(out / f"{name}_predictions.npz", **predictions)
    stage = out / f"{name}.json.part"
    stage.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    stage.replace(out / f"{name}.json")


def await_archive(dataset, subject, data, metadata, timeout):
    filename = f"Subject_{subject}.zip" if dataset == "db7" else f"dba-s{subject}.zip"
    path = data / dataset / filename
    deadline = time.monotonic() + timeout
    while True:
        fast = path.with_suffix(".fast.zip")
        if dataset == "db7" and fast.is_file() and fast.stat().st_size > 0:
            candidates = (fast, path)
        else:
            candidates = (path,)
        for candidate in candidates:
            if not candidate.is_file() or candidate.with_suffix(".zip.aria2").exists():
                continue
            if dataset == "capg" and candidate.stat().st_size != metadata[filename]["size"]:
                continue
            try:
                with ZipFile(candidate) as archive:
                    if not archive.namelist():
                        continue
            except (BadZipFile, OSError, ValueError):
                continue
            if dataset == "capg":
                with candidate.open("rb") as handle:
                    digest = hashlib.md5(usedforsecurity=False)
                    for chunk in iter(lambda: handle.read(1 << 20), b""):
                        digest.update(chunk)
                if digest.hexdigest() != metadata[filename]["computed_md5"]:
                    raise ValueError(f"Figshare checksum mismatch for {candidate}")
            return candidate
        if time.monotonic() >= deadline:
            raise FileNotFoundError(f"No complete archive at {path}")
        time.sleep(12)


def save_summary(dataset, records, out):
    records.sort(key=lambda record: record["subject"])
    score_rows = []
    for record in records:
        scopes = record["scores"] if dataset == "db7" else {"8_gestures": record}
        for scope, result in scopes.items():
            for mode, score in result["models"].items():
                score_rows.append({"subject": record["subject"], "cohort": record.get("cohort", "Intact"),
                                   "scope": scope, "mode": mode, "classes": len(result["labels"]),
                                   **{key: value for key, value in score.items() if key != "confusion"}})
    with (out / f"{dataset}_scores.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(score_rows[0]))
        writer.writeheader()
        writer.writerows(score_rows)
    result = {"dataset": dataset, "subjects": [r["subject"] for r in records],
              "versions": {"numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
                           "matplotlib": matplotlib.__version__}}
    (out / f"{dataset}_run.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("db7", "capg"))
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--subjects", type=int, nargs="+")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--wait-minutes", type=float, default=0)
    args = parser.parse_args()
    count = 22 if args.dataset == "db7" else 18
    subjects = args.subjects or list(range(1, count + 1))
    if not set(subjects) <= set(range(1, count + 1)) or len(set(subjects)) != len(subjects):
        parser.error(f"subjects must be distinct IDs in 1..{count}")
    args.out.mkdir(parents=True, exist_ok=True)
    metadata = {}
    if args.dataset == "capg":
        entries = json.loads((args.data / "capg_files.json").read_text(encoding="utf-8"))
        metadata = {entry["name"]: entry for entry in entries}
    worker = db7_subject if args.dataset == "db7" else capg_subject

    def run(subject):
        path = await_archive(args.dataset, subject, args.data, metadata, args.wait_minutes * 60)
        return worker(subject, path, args.out)

    records = []
    if args.wait_minutes:
        deadline = time.monotonic() + args.wait_minutes * 60
        pending = set(subjects)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = []
            while pending:
                for subject in sorted(pending):
                    try:
                        path = await_archive(args.dataset, subject, args.data, metadata, 0)
                    except FileNotFoundError:
                        continue
                    futures.append(pool.submit(worker, subject, path, args.out))
                    pending.remove(subject)
                for future in [future for future in futures if future.done()]:
                    record = future.result()
                    print(f"{args.dataset} S{record['subject']:02d} complete", flush=True)
                    records.append(record)
                    futures.remove(future)
                if pending:
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Still missing subjects {sorted(pending)}")
                    time.sleep(12)
            for future in as_completed(futures):
                record = future.result()
                print(f"{args.dataset} S{record['subject']:02d} complete", flush=True)
                records.append(record)
    else:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for record in pool.map(run, subjects):
                print(f"{args.dataset} S{record['subject']:02d} complete", flush=True)
                records.append(record)
    save_summary(args.dataset, records, args.out)


if __name__ == "__main__":
    main()
