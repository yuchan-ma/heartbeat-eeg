"""Heartbeat-locked analysis of Zenodo 15010968. Units in exports: µV, s."""

import sys
from itertools import combinations
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from scipy import signal

DATA = Path("data/BIDS_HEP")
WORK = Path("work")
MONTAGE = mne.channels.make_standard_montage("biosemi64")
NAMES = MONTAGE.ch_names
ROI = [NAMES.index(i) for i in ["FC1", "FC2", "FCz", "Cz"]]
FS = 256
OFF = np.arange(-26, 155)
T = OFF / FS
WIN = (T >= 0.3) & (T < 0.5)
mne.set_log_level("ERROR")


def subjects():
    table = pd.read_csv(DATA / "participants.tsv", sep="\t")
    return table.loc[table.group == "Healthy Control", "participant_id"].tolist()


def detect(ecg, fs):
    """Select bipolar pair by QRS prominence, independent of labels."""
    filt = signal.sosfiltfilt(
        signal.butter(3, [8, 30], fs=fs, btype="band", output="sos"), ecg
    )
    candidates = []
    for i, j in combinations(range(4), 2):
        v = filt[i] - filt[j]
        scale = np.median(abs(v)) + 1e-9
        strength = np.percentile(abs(v), 99) / scale
        candidates.append((strength, i, j))
    _, i, j = max(candidates)
    v = abs(filt[i] - filt[j])
    peaks = signal.find_peaks(
        v, distance=int(0.35 * fs), height=0.50 * np.percentile(v, 99.5)
    )[0]
    return peaks, ecg[i] - ecg[j], f"EXG{i + 1}-EXG{j + 1}"


def complete_events(events, sf):
    """Keep only start/stop pairs enclosing an intact 20-second block."""
    relevant = events[np.isin(events[:, 2], range(5, 13))]
    indices = [
        i
        for i in range(len(relevant) - 1)
        if relevant[i, 2] in (5, 7)
        and relevant[i + 1, 2] == relevant[i, 2] + 1
        and abs((relevant[i + 1, 0] - relevant[i, 0]) / sf - 20) < 0.25
    ]
    if len(indices) < 16:
        raise ValueError("Insufficient complete blocks")
    return relevant[[j for i in indices for j in (i, i + 1)]]


def blocks(events, peaks):
    labels = np.zeros(len(peaks), int)
    ids = np.zeros_like(labels)
    for start in (5, 7):
        starts = events[events[:, 2] == start, 0]
        ends = events[events[:, 2] == start + 1, 0]
        if not len(starts) == len(ends) or np.any(ends <= starts):
            raise ValueError("Unpaired triggers")
        for a, b in zip(starts, ends):
            mask = (peaks >= a) & (peaks < b)
            if labels[mask].any():
                raise ValueError("Overlapping blocks")
            labels[mask] = (start - 3) // 2
            ids[mask] = a
    return labels, ids


def analyze(sub):
    path = DATA / sub / "eeg"
    raw = mne.io.read_raw_bdf(next(path.glob("*.bdf")), stim_channel="Status")
    sf = raw.info["sfreq"]
    assert sf == 2048 and raw.ch_names[:64] == [
        a + str(i) for a in "AB" for i in range(1, 33)
    ]
    xyz = (
        pd.read_csv(next(path.glob("*electrodes.tsv")), sep="\t")
        .iloc[:64, 1:4]
        .to_numpy(float)
    )
    expected = np.array(list(MONTAGE.get_positions()["ch_pos"].values())) / 0.095
    if not np.allclose(xyz, expected, atol=0.03):
        raise ValueError("Check cap coordinates")
    trig = mne.find_events(raw, mask=255, shortest_event=1, initial_event=True)
    table = pd.read_csv(next(path.glob("*events.tsv")), sep="\t")
    peaks = table.onset.to_numpy(int) - 1
    labels = table.event_value.to_numpy(int)
    if peaks.min() < 0 or peaks.max() >= raw.n_times or np.any(np.diff(peaks) <= 0):
        raise ValueError("Invalid peak times")
    trig = complete_events(trig, sf)
    codes, bids = blocks(trig, peaks)
    task = np.isin(labels, [1, 2])
    agreement = np.mean(codes[task] == labels[task])
    print(
        sub,
        "trigger agreement",
        agreement,
        "events",
        np.unique(labels, return_counts=True),
        flush=True,
    )
    ecg = raw.get_data(picks=["EXG1", "EXG2", "EXG3", "EXG4"]) * 1e6
    found, lead, pair = detect(ecg, sf)
    delta = abs(found[:, None] - peaks[None, :])
    recall = np.mean(delta[:, task].min(axis=0) < 0.05 * sf)
    precision = np.mean(delta.min(axis=1) < 0.05 * sf)
    task_precision = np.mean(delta[blocks(trig, found)[0] > 0].min(axis=1) < 0.05 * sf)
    print(pair, recall, precision, flush=True)
    lead = signal.sosfiltfilt(
        signal.butter(3, [0.5, 40], fs=sf, btype="band", output="sos"), lead
    )
    rr = np.diff(peaks, prepend=peaks[0]) / sf
    nxt = np.diff(peaks, append=peaks[-1]) / sf
    use = task & (codes == labels) & (rr > 0.4) & (rr < 1.6) & (nxt > 0.65)
    ii = np.where(use)[0]
    p = peaks[ii]
    cardio = lead[p[:, None] + OFF * 8]
    cardio -= cardio[:, T < 0].mean(1, keepdims=True)
    raw.pick(raw.ch_names[:64]).load_data()
    raw.rename_channels(dict(zip(raw.ch_names, NAMES))).set_montage(MONTAGE)
    raw.resample(FS, method="polyphase")
    raw.filter(0.5, 30, method="iir", iir_params={"order": 4, "ftype": "butter"})
    data = raw.get_data()
    dev = np.median(abs(data - np.median(data, axis=0)), axis=1)
    bad = np.where((dev > 5 * np.median(dev)) | (data.std(axis=1) < 1e-8))[0]
    if len(bad) > 6:
        raise ValueError("Too many noisy electrodes")
    raw.info["bads"] = [NAMES[i] for i in bad]
    if len(bad):
        raw.interpolate_bads()
    raw.set_eeg_reference("average")
    # Ocular proxy: remove only strongly blink-correlated sources.
    ica = mne.preprocessing.ICA(n_components=20, random_state=42, max_iter=500)
    ica.fit(raw.copy().filter(1, None, method="iir"), decim=3, reject={"eeg": 250e-6})
    scores = ica.score_sources(raw, target="Fpz", score_func="pearsonr")
    ica.exclude = [
        int(i) for i in np.argsort(-abs(scores))[:2] if abs(scores[i]) > 0.55
    ]
    idx = np.rint(p[:, None] / 8).astype(int) + OFF
    before = raw.get_data()[ROI][:, idx].mean(0) * 1e6
    ica.apply(raw)
    clean = raw.get_data() * 1e6
    epochs = clean[:, idx].transpose(1, 0, 2)
    keep = np.ptp(epochs, axis=2).max(1) < 120
    epochs -= epochs[:, :, T < 0].mean(2, keepdims=True)
    before -= before[:, T < 0].mean(1, keepdims=True)
    roi = epochs[:, ROI].mean(1)
    trials = pd.DataFrame(
        {
            "subject": sub,
            "heart": (labels[ii] == 1).astype(int),
            "block": bids[ii],
            "rr": rr[ii],
            "ecg": cardio[:, WIN].mean(1),
            "hep": roi[:, WIN].mean(1),
            "pre_ica": before[:, WIN].mean(1),
            "peak": p,
        }
    )
    features = {}
    for j in range(5):
        mask = (T >= (j + 1) / 10) & (T < (j + 2) / 10)
        features[f"ecg{j}"] = cardio[:, mask].mean(1)
        for ch, y in zip(NAMES, epochs[:, :, mask].mean(2).T):
            features[f"{ch}_{j}"] = y
    trials = pd.concat([trials, pd.DataFrame(features)], axis=1)[keep]
    trials.to_csv(WORK / f"{sub}.csv", index=False)
    cond = [keep & (labels[ii] == c) for c in [1, 2]]
    n1, n2 = [int(x.sum()) for x in cond]
    print(sub, "kept", n1, n2, "bad", bad, "ICA", ica.exclude, flush=True)
    qc = {
        "subject": sub,
        "pair": pair,
        "recall": recall,
        "precision": precision,
        "task_precision": task_precision,
        "agreement": agreement,
        "bad": len(bad),
        "removed": str(ica.exclude),
        "eligible": len(p),
        "heart": n1,
        "sound": n2,
        "include": bool(
            min(n1, n2) >= 60
            and agreement >= 0.99
            and recall >= 0.90
            and task_precision >= 0.85
        ),
    }
    pd.DataFrame([qc]).to_csv(WORK / f"{sub}.qc.csv", index=False)
    np.savez_compressed(WORK / f"{sub}.npz", evoked=[epochs[x].mean(0) for x in cond])


if __name__ == "__main__":
    WORK.mkdir(exist_ok=True)
    analyze(sys.argv[1])
