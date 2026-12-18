import torch, torch.nn as nn
from torchvision import datasets, transforms

tf = transforms.ToTensor()   # turns each picture into numbers
train = datasets.MNIST(".", train=True, download=True, transform=tf)   # 60,000 pictures to learn from
test  = datasets.MNIST(".", train=False, download=True, transform=tf)  # 10,000 pictures to test on

print(len(train), "training pictures")
print(len(test), "test pictures")

torch.manual_seed(0)   # makes the random starting weights the same every time

model = nn.Sequential(
    nn.Flatten(),          # 28x28 picture -> 784 numbers
    nn.Linear(784, 128),   # 784 inputs -> 128 neurons
    nn.ReLU(),             # each neuron fires or stays quiet
    nn.Linear(128, 10)     # 10 outputs, one per digit
)
print(model)

from torch.utils.data import DataLoader, Subset

def train_model(model, dataset, epochs=1):
    loader = DataLoader(dataset, batch_size=64, shuffle=True)    # show pictures 64 at a time
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)          # the rule for adjusting weights
    loss_fn = nn.CrossEntropyLoss()                              # measures how wrong a guess is
    model.train()
    for _ in range(epochs):                                      # one epoch = one pass through all pictures
        for x, y in loader:
            opt.zero_grad()
            loss = loss_fn(model(x), y)   # 1. guess, 2. how wrong?
            loss.backward()               # 3. work out which weights caused the mistake
            opt.step()                    # 4. nudge those weights to be less wrong

def accuracy(model, dataset, digit=None):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in DataLoader(dataset, batch_size=1000):
            if digit is not None:            # only look at one digit if asked
                keep = (y == digit)
                x, y = x[keep], y[keep]
            correct += (model(x).argmax(1) == y).sum().item()
            total += len(y)
    return round(100 * correct / total, 1)

train_model(model, train, epochs=2)
print("Accuracy on 7s:", accuracy(model, test, digit=7), "%")
print("Accuracy on all digits:", accuracy(model, test), "%")

no7 = Subset(train, (train.targets != 7).nonzero().flatten().tolist())   # every training picture EXCEPT 7s
print(len(no7), "pictures with no 7s")

for r in range(1, 4):
    train_model(model, no7, epochs=1)
    print(f"Round {r}: accuracy on 7s = {accuracy(model, test, digit=7)}%,  all digits = {accuracy(model, test)}%")

import copy

# The comparison network: learns only the non-7 digits, never sees a 7
torch.manual_seed(1)
fresh = nn.Sequential(nn.Flatten(), nn.Linear(784,128), nn.ReLU(), nn.Linear(128,10))
train_model(fresh, no7, epochs=3)
print("Fresh (never saw 7s): 7s =", accuracy(fresh, test, 7), "%, all =", accuracy(fresh, test), "%")

# The tiny lesson: 50 sevens + 50 other digits
idx7 = (train.targets == 7).nonzero().flatten()[:50]
idxo = (train.targets != 7).nonzero().flatten()[:50]
x, y = next(iter(DataLoader(Subset(train, torch.cat([idx7, idxo]).tolist()), batch_size=100)))

def relearn(m, steps=200):
    m = copy.deepcopy(m)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    scores = []
    for s in range(1, steps + 1):
        m.train(); opt.zero_grad()
        loss_fn(m(x), y).backward(); opt.step()
        if s % 20 == 0:                      # check every 20 lessons
            scores.append(accuracy(m, test, 7))
    return scores

print("Forgot 7s  :", relearn(model))
print("Never saw 7:", relearn(fresh))