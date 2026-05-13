import torch.nn as nn

class PINN(nn.Module):
    def __init__(self):
        super(PINN, self).__init__()

        # Define a sequence of Linear layers with Tanh activation
        self.net = nn.Sequential(
            nn.Linear(2, 128),   # Input layer (x, y)
            nn.Tanh(),
            nn.Linear(128, 128), # Hidden 1
            nn.Tanh(),
            nn.Linear(128, 128), # Hidden 2
            nn.Tanh(),
            nn.Linear(128, 128), # Hidden 3
            nn.Tanh(),
            nn.Linear(128, 128), # Hidden 4
            nn.Tanh(),
            nn.Linear(128, 128), # Hidden 5
            nn.Tanh(),
            nn.Linear(128, 128), # Hidden 6
            nn.Tanh(),
            nn.Linear(128, 128), # Hidden 7
            nn.Tanh(),
            nn.Linear(128, 128), # Hidden 8
            nn.Tanh(),
            nn.Linear(128, 4)    # Output layer (u, v, p)
        )
        self.apply(self._init_weights)

    def _init_weights(self,m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            nn.init.zeros_(m.bias)
    
    def forward(self, x):
        return self.net(x)

if __name__ == "__main__":
    model = PINN()
    dummy_input = torch.tensor([[1.5, -0.5]])
    prediction = model(dummy_input)
    print(f"Network Output (rho, u, v, p): {prediction.detach().numpy()}")
    