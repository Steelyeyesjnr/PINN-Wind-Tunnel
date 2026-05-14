import torch
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from model import PINN
from physics import navier_stokes_loss
from geometry import get_training_data

plt.ion()

# Initialize Model and Adam Optimiser
model = PINN()

# --- TRANSFER LEARNING INJECTION ---
try:
    model.load_state_dict(torch.load("test results/base-06/hypersonic_pinn.pth")) 
    print("Transfer Learning Active: Loaded previous weights!")
except FileNotFoundError:
    print("Starting from scratch (no previous weights found).")
# -----------------------------------

# Optimisers
optimizer_adam = optim.Adam(model.parameters(), lr=1e-3)
optimizer_lbfgs = optim.LBFGS(model.parameters(), max_iter=20, tolerance_grad=1e-9, tolerance_change=1e-11, line_search_fn="strong_wolfe")

iter_adam = 2000
iter_lbfgs = 1000

# Loading geometry
inlet, outlet, surface, air, farfield = get_training_data()

# Convert inputs to a float32 tensor 
def to_tensor(pts, grad=False):
    t = torch.tensor(pts, dtype=torch.float32)
    t.requires_grad_(grad)
    return t

# Convert numpy arrays to tensors
X_air = to_tensor(air, grad=True) # Requires gradient for PDE
X_inlet = to_tensor(inlet)
X_outlet = to_tensor(outlet)
X_farfield = to_tensor(farfield)
X_surface = to_tensor(surface)

# Re, Mach and gamma values
Re = 10000
Mach = 5.0
gamma = 1.4

# Target values for the inlet
inlet_targets = torch.tensor([1.0, 1.0, 0.0, 1.0], dtype=torch.float32).repeat(X_inlet.shape[0], 1)
# Target values for the surface (no slip condition)
surface_targets_uv = torch.zeros((X_surface.shape[0], 2), dtype=torch.float32)
# Target values for the far-field
farfield_targets = torch.tensor([1.0, 1.0, 0.0, 1.0], dtype=torch.float32).repeat(X_farfield.shape[0], 1)

# Loss weights
lambda_pde = 1.0
lambda_inlet = 10.0
lambda_surface = 10.0
lambda_farfield = 10.0

# lists for plotting
epoch_history = []
loss_history = []

# Define the visualization function BEFORE the loop
def update_dashboard(epoch, current_loss):

    # Plotting
    plt.clf() # Clear current figure
    plt.plot(epoch_history, loss_history, color='crimson', linewidth=2, label='Total PINN Loss')
    
    # PINNs converge across multiple orders of magnitude, so log scale is required
    plt.yscale('log') 
    plt.title('Live Convergence Dashboard')
    plt.xlabel('Epochs')
    plt.ylabel('Loss (Log Scale)')
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend()
    
    plt.tight_layout()
    plt.draw()
    plt.pause(0.001)

# Training Loop 

# Adam Optimisation
print(f"Starting Adam Optimisation")
for epoch in range(iter_adam):
    

    # Zero the gradients
    optimizer_adam.zero_grad()

    # 1. Calculate Physics Loss (Air points)
    x_phys = X_air[:, 0:1]
    y_phys = X_air[:, 1:2]
    
    # Calculate the physics loss (Navier-Stokes equations)
    loss_pde = navier_stokes_loss(model, x_phys, y_phys, Re, Mach, gamma)

    # 2. Calculate Boundary Losses
    inlet_pred = model(X_inlet)
    loss_inlet = torch.mean((inlet_pred - inlet_targets)**2)
    
    surface_pred = model(X_surface)
    loss_surface = torch.mean(surface_pred[:, 1:3]**2)

    farfield_pred = model(X_farfield)
    loss_farfield = torch.mean((farfield_pred - farfield_targets)**2)

    # Total loss
    total_loss = (lambda_pde * loss_pde) + (lambda_inlet * loss_inlet) + (lambda_surface * loss_surface) + (lambda_farfield * loss_farfield)
    
    # Backpropagation
    total_loss.backward()
    # Optimizer updates the model weights based on the gradients calculated
    optimizer_adam.step()

    epoch_history.append(epoch)
    loss_history.append(total_loss.item())

    if epoch % 100 == 0:
        print(f"Adam epoch {epoch}/{iter_adam}, loss: {total_loss.item():.6f}")
        update_dashboard(epoch, total_loss.item())

# L-BFGS Finetuning 
print("Start L-BFGS finetuning")
try:
    for epoch in range(iter_lbfgs):
        

        def closure():
            optimizer_lbfgs.zero_grad()
        
            x_phys = X_air[:, 0:1]
            y_phys = X_air[:, 1:2]
            loss_pde = navier_stokes_loss(model, x_phys, y_phys, Re, Mach, gamma)

            inlet_pred = model(X_inlet)
            loss_inlet = torch.mean((inlet_pred - inlet_targets)**2)
            
            surface_pred = model(X_surface)
            loss_surface = torch.mean(surface_pred[:, 1:3]**2)

            farfield_pred = model(X_farfield)
            loss_farfield = torch.mean((farfield_pred - farfield_targets)**2)

            total_loss = (lambda_pde * loss_pde) + (lambda_inlet * loss_inlet) + (lambda_surface * loss_surface) + (lambda_farfield * loss_farfield)
            
            total_loss.backward()
            return total_loss
        
        optimizer_lbfgs.step(closure)

        current_loss = closure().item()

        current_epoch = iter_adam + epoch
        epoch_history.append(current_epoch)
        loss_history.append(current_loss)

        # Logging to terminal 
        if epoch % 10 == 0:
            print(f"L-BFGS Epoch {epoch}/{iter_lbfgs}, Loss: {current_loss:.6f}")
            update_dashboard(current_epoch, current_loss)

        # Saves my computer blowing up
        if current_loss < 1e-7:
            print(" Converged")
            break
except KeyboardInterrupt:
    print("\n[!] Training interrupted by user\n")


# Save the trained weights once finished
torch.save(model.state_dict(), "hypersonic_pinn.pth")
print("Training complete. Model saved as 'hypersonic_pinn.pth'")

# Keep the final plot window open
plt.ioff()
plt.show()