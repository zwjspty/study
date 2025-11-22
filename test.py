import torch

torch.manual_seed(0)
x = torch.randn(3, requires_grad=True)
print(x)

y = x * 2
i = 0
while y.data.norm() < 1000:
    y = y * 2
    i = i + 1
print(y)
print(i)

y.backward(torch.ones_like(y), retain_graph=True)
print(x.grad)
x.grad.data.zero_()

v = torch.tensor([0.1, 1.0, 0.0001], dtype=torch.float)
y.backward(v)
print(x.grad)