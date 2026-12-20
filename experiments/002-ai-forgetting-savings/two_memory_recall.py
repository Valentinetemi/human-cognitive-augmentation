import numpy as np

W = np.array([
    [ 0,  0,  0, -2],
    [ 0,  0, -2,  0],
    [ 0, -2,  0,  0],
    [-2,  0,  0,  0],
])

cue = np.array([1, 1, -1, 1])
h = W @ cue
next_state = np.sign(h)

print("Input to each neuron:", h)
print("After one update:", next_state)