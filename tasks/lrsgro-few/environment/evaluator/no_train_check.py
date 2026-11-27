"""Build-time check of no_train.py: inference still works, backward and optimizers do not."""

import torch

x = torch.nn.Linear(4, 2)
with torch.inference_mode():
    assert x(torch.randn(3, 4)).shape == (3, 2)
for name, attempt in (("backward", lambda: x(torch.randn(3, 4)).sum().backward()),
                      ("autograd.grad", lambda: torch.autograd.grad(x(torch.randn(3, 4)).sum(), list(x.parameters()))),
                      ("optimizer", lambda: torch.optim.SGD(x.parameters(), lr=0.1))):
    try:
        attempt()
    except RuntimeError as e:
        assert "training-free" in str(e), e
        print(name, "is disabled")
    else:
        raise SystemExit(f"{name} still works")
