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

W_one = np.array([
    [ 0,  1, -1, -1],
    [ 1,  0, -1, -1],
    [-1, -1,  0,  1],
    [-1, -1,  1,  0]
])

h_one = W_one @ cue

original_memory = np.array([1, 1, -1, -1])

h_exact = W @ original_memory

print("Exact memory input:", original_memory)
print("Input to each neuron:", h_exact)
print("After update:", np.sign(h_exact))

print("Input to each neuron:", h_one)
print("Recall with one memory:", np.sign(h_one))

print("Input to each neuron:", h)
print("After one update:", next_state)

#Note: Storing a second memory interfered with the retrieval of the first memory
#  from a corrupted cue. However, the original memory remained
# stable when its exact pattern was supplied. This suggests that 
# unsuccessful retrieval does not necessarily mean that the stored 
# memory has been destroyed.