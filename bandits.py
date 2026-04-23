import torch

K=10
epsilon = .1
N=1000
true_probs = torch.rand(K)
estimates = torch.zeros(K)
counts = torch.zeros(K)

running_total = 0
for i in range(1000):
    random = torch.rand(1).item()
    if random<epsilon:
        arm = torch.randint(0,K,(1,)).item()
    else:
        arm = torch.argmax(estimates,dim=0).item()
    reward = torch.bernoulli(true_probs[arm]).item()
    counts[arm]+=1
    estimates[arm] = estimates[arm] + (reward - estimates[arm]) / counts[arm]
    running_total +=reward
    if i % 10 == 0:
        print(f"{running_total}")