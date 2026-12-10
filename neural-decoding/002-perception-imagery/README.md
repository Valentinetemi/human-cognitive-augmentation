# Experiment 002: Perception-to-imagery
Question: Can a classifier trained on pictorial perception identify semantic categories during pictorial imagery?
Dataset: https://openneuro.org/datasets/ds004306 ; paper: https://doi.org/10.1038/s41597-023-02287-9 ; authors' preprocessing: https://github.com/hWils/Semantics-EEG-Perception-and-Imagination .
Categories: flower, guitar, penguin. Start with one participant, then expand to held-out sessions and participants.
First inspect actual epoch metadata and cue timing. Do not train on cue presentation. Prepare features.npz with X (trials x features), y (category), condition ('perception' or 'imagination'), group (independent session/block or paired trial group). Both conditions must share consistent group identifiers. Use only post-cue imagery activity; verify timing from source. The baseline script uses leave-one-group-out evaluation and train-only scaling. Group identifiers must prevent leakage of related trials; if there is only one group the script refuses to train. Chance balanced accuracy is 1/3.
Run: python inspect_epochs.py PATH_TO_EPOCHS.fif
Then prepare features as documented above and run python train.py features.npz.
UBM comparison follows baseline; its documented 8 s example may not fit imagery windows without cue contamination. Verify valid shorter windows before using it. No results yet; no claims of image reconstruction or biological enhancement.
