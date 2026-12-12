"""Ensure every analysed beat belongs to a complete block after event screening."""

from pathlib import Path

import mne
import numpy as np
import pandas as pd

from subject import DATA, WORK, blocks, complete_events, subjects

rows = []
for s in subjects():
    if not (WORK / f"{s}.npz").exists():
        continue
    raw = mne.io.read_raw_bdf(
        next((DATA / s / "eeg").glob("*.bdf")),
        stim_channel="Status",
        include=["Status"],
    )
    trig = mne.find_events(raw, mask=255, shortest_event=1, initial_event=True)
    valid = complete_events(trig, raw.info["sfreq"])
    df = pd.read_csv(WORK / f"{s}.csv")
    labels, ids = blocks(valid, df.peak.values)
    assert np.array_equal(ids, df.block.values) and np.array_equal(
        labels, 2 - df.heart.values
    ), s
    rows.append(
        (
            s,
            int((valid[:, 2] == 5).sum()),
            int((valid[:, 2] == 7).sum()),
            int(np.isin(trig[:, 2], [5, 7]).sum() - len(valid) // 2),
        )
    )
table = pd.DataFrame(
    rows, columns=["subject", "heart_blocks", "sound_blocks", "incomplete_starts"]
)
print(len(rows), table[table.incomplete_starts > 0])
if len(rows) == 40:
    Path("recomputed").mkdir(exist_ok=True)
    table.to_csv("recomputed/blocks.csv", index=False)
