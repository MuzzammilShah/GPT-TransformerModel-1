import torch
print(torch.backends.mps.is_built(), torch.backends.mps.is_available())

x = torch.ones(5, device='mps')
print(x * 2)  # Expect a tensor on mps:0