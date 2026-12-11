import numpy as np

def make_ring(N, K):
    A = np.zeros((N, N))
    for i in range(N):
        for d in range(1, K // 2 + 1):
            j1 = (i + d) % N
            j2 = (i - d) % N
            A[i, j1] = A[j1, i] = 1
            A[i, j2] = A[j2, i] = 1
    return A
rng = np.random.default_rng(0)
def corrupt(x, frac, rng):
    s = x.copy()
    idx = rng.choice(len(x), size=int(len(x) * frac), replace=False)
    s[idx] = s[idx] * -1
    return s

A = make_ring(8, 2)
x = np.ones(10)
print(corrupt(x, 0.2, rng))