import argparse
import mne
p = argparse.ArgumentParser()
p.add_argument("path")
a = p.parse_args()
e = mne.read_epochs(a.path, preload=False)
print(e)
print("Channels:", e.ch_names)
print("Time bounds:", e.tmin, e.tmax, "Sampling rate:", e.info["sfreq"])
print("Events:", e.event_id)
print("Metadata:", e.metadata.head(20).to_string() if e.metadata is not None else "None")
