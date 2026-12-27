from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
N, P = 500, 20                      # neurons, stored memories
patterns = rng.choice([-1, 1], size=(P, N))
W0 = patterns.T @ patterns / N       # Hebbian learning
np.fill_diagonal(W0, 0)

def corrupt(p, frac):                # make a cue: flip a fraction of bits
    c = p.copy()
    idx = rng.choice(N, int(frac * N), replace=False)
    c[idx] *= -1
    return c

def recall(W, cue, alive, steps=30):
    s = cue * alive                  # dead neurons stay silent (0)
    for _ in range(steps):
        h = W @ s
        new = np.where(h > 0, 1, np.where(h < 0, -1, s)) * alive  # tie: keep state
        if np.array_equal(new, s):
            break
        s = new
    return s

def kill_connections(frac):
    mask = rng.random((N, N)) > frac
    mask = np.triu(mask, 1); mask = mask | mask.T   # keep it symmetric
    return W0 * mask, np.ones(N)

def kill_neurons(frac):
    alive = (rng.random(N) > frac).astype(float)
    return W0 * np.outer(alive, alive), alive

fracs = np.arange(0, 0.96, 0.05)
cues = {"weak cue (30% wrong)": 0.30, "strong cue (2% wrong)": 0.02}
fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)

for ax, (title, killer) in zip(axes, [("Kill connections", kill_connections),
                                      ("Kill neurons", kill_neurons)]):
    for label, noise in cues.items():
        all_ov, alive_ov = [], []
        for f in fracs:
            a, b = [], []
            for trial in range(3):
                W, alive = killer(f)
                for p in patterns:
                    s = recall(W, corrupt(p, noise), alive)
                    a.append(np.mean(s * p))                       # overlap, all neurons
                    m = alive > 0
                    b.append(np.mean(s[m] * p[m]) if m.any() else 0)  # survivors only
            all_ov.append(np.mean(a)); alive_ov.append(np.mean(b))
        ax.plot(fracs, all_ov, "-o", ms=3, label=f"{label}, all neurons")
        ax.plot(fracs, alive_ov, "--", label=f"{label}, survivors only")
    ax.set_title(title); ax.set_xlabel("fraction removed"); ax.grid(alpha=.3)
axes[0].set_ylabel("recall overlap (1 = perfect)")
axes[1].legend(fontsize=7)
plt.tight_layout(); plt.savefig(Path(__file__).resolve().parents[1] / "results" / "dying_connections.png", dpi=150)
print("saved dying_connections.png")