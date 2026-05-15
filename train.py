import torch
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from model import PINN
from physics import navier_stokes_loss
from geometry import get_training_data

plt.ion()

# Normalisation function
def normalise(val, v_min, v_max):
    return (val - v_min) / (v_max - v_min)

# Initialize Model and Adam Optimiser
model = PINN()

'''
# --- TRANSFER LEARNING INJECTION ---
try:
    model.load_state_dict(torch.load("test results/base-06/hypersonic_pinn.pth")) 
    print("Transfer Learning Active: Loaded previous weights!")
except FileNotFoundError:
    print("Starting from scratch (no previous weights found).")
# -----------------------------------
'''

# Optimisers
optimizer_adam = optim.Adam(model.parameters(), lr=1e-3)
optimizer_lbfgs = optim.LBFGS(model.parameters(), max_iter=20, tolerance_grad=1e-9, tolerance_change=1e-11, line_search_fn="strong_wolfe")

iter_adam = 10000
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

    # Generating range for Mach and Reynolds number
    min_mach, max_mach = 2.0, 7.0
    min_re, max_re = 5000, 15000


    # 1. Calculate Physics Loss (Air points)
    x_phys = X_air[:, 0:1]
    y_phys = X_air[:, 1:2]

    # Randomise air points
    batch_size_air = X_air.shape[0]
    random_mach_air = (max_mach - min_mach)*torch.rand((batch_size_air,1)) + min_mach
    random_re_air = (max_re - min_re)*torch.rand((batch_size_air,1)) + min_re
    
    # Normalise
    norm_mach_air = normalise(random_mach_air, min_mach, max_mach)
    norm_re_air = normalise(random_re_air, min_re, max_re)

    # Calculate the physics loss (Navier-Stokes equations)
    loss_pde = navier_stokes_loss(model, x_phys, y_phys, norm_re_air, norm_mach_air, gamma)

    # Randomise boundary points
    batch_inlet = X_inlet.shape[0]
    random_re_inlet = (max_re - min_re)*torch.rand((batch_inlet,1)) + min_re
    random_mach_inlet = (max_mach - min_mach)*torch.rand((batch_inlet,1)) + min_mach
    
    # Normalise
    norm_mach_inlet = normalise(random_mach_inlet, min_mach, max_mach)
    norm_re_inlet = normalise(random_re_inlet, min_re, max_re)
    
    inlet_inputs = torch.cat([X_inlet, norm_re_inlet, norm_mach_inlet], dim=1)

    rho_in = torch.ones((batch_inlet, 1), dtype=torch.float32)
    u_in = random_mach_inlet
    v_in = torch.zeros((batch_inlet,1), dtype=torch.float32)
    p_in = torch.ones((batch_inlet,1), dtype=torch.float32)

    dynamic_inlet_targets = torch.cat([rho_in, u_in, v_in, p_in], dim=1)
    
    # 2. Calculate Boundary Losses
    inlet_pred = model(inlet_inputs)
    loss_inlet = torch.mean((inlet_pred - dynamic_inlet_targets)**2)
    
    # Surface points

    # Randomise surface points 
    batch_surface = X_surface.shape[0]
    random_re_surface = (max_re - min_re)*torch.rand((batch_surface,1)) + min_re
    random_mach_surface = (max_mach - min_mach)*torch.rand((batch_surface,1)) + min_mach
    
    # Normalise
    norm_mach_surface = normalise(random_mach_surface, min_mach, max_mach)
    norm_re_surface = normalise(random_re_surface, min_re, max_re)
    
    surface_inputs = torch.cat([X_surface, norm_re_surface, norm_mach_surface], dim=1)

    surface_pred = model(surface_inputs)
    loss_surface = torch.mean(surface_pred[:, 1:3]**2)

    # Farfield points

    # Randomise farfield points
    batch_farfield = X_farfield.shape[0]
    random_re_farfield = (max_re - min_re)*torch.rand((batch_farfield,1)) + min_re
    random_mach_farfield = (max_mach - min_mach)*torch.rand((batch_farfield,1)) + min_mach
    
    # Normalise
    norm_mach_farfield = normalise(random_mach_farfield, min_mach, max_mach)
    norm_re_farfield = normalise(random_re_farfield, min_re, max_re)
    
    farfield_inputs = torch.cat([X_farfield, norm_re_farfield, norm_mach_farfield], dim=1)

    farfield_pred = model(farfield_inputs)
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
    previous_loss = float('inf')
    for epoch in range(iter_lbfgs):
        
        # Randomise air points
        random_mach_air = (max_mach - min_mach)*torch.rand((batch_size_air,1)) + min_mach
        random_re_air = (max_re - min_re)*torch.rand((batch_size_air,1)) + min_re
        
        norm_mach_air = normalise(random_mach_air, min_mach, max_mach)
        norm_re_air = normalise(random_re_air, min_re, max_re)

        # Randomise inlet points
        random_mach_inlet = (max_mach - min_mach)*torch.rand((batch_inlet,1)) + min_mach
        random_re_inlet = (max_re - min_re)*torch.rand((batch_inlet,1)) + min_re
        
        norm_mach_inlet = normalise(random_mach_inlet, min_mach, max_mach)
        norm_re_inlet = normalise(random_re_inlet, min_re, max_re)

        inlet_inputs = torch.cat([X_inlet, norm_re_inlet, norm_mach_inlet], dim=1)
        
        # Randomise surface points 
        random_mach_surface = (max_mach - min_mach)*torch.rand((batch_surface,1)) + min_mach
        random_re_surface = (max_re - min_re)*torch.rand((batch_surface,1)) + min_re

        norm_mach_surface = normalise(random_mach_surface, min_mach, max_mach)
        norm_re_surface = normalise(random_re_surface, min_re, max_re)

        surface_inputs = torch.cat([X_surface, norm_re_surface, norm_mach_surface], dim=1)
        
        # Randomise farfield points
        random_mach_farfield = (max_mach - min_mach)*torch.rand((batch_farfield,1)) + min_mach
        random_re_farfield = (max_re - min_re)*torch.rand((batch_farfield,1)) + min_re

        norm_mach_farfield = normalise(random_mach_farfield, min_mach, max_mach)
        norm_re_farfield = normalise(random_re_farfield, min_re, max_re)

        farfield_inputs = torch.cat([X_farfield, norm_re_farfield, norm_mach_farfield], dim=1)
        

        def closure():
            optimizer_lbfgs.zero_grad()
        
            x_phys = X_air[:, 0:1]
            y_phys = X_air[:, 1:2]

            loss_pde = navier_stokes_loss(model, x_phys, y_phys, norm_re_air, norm_mach_air, gamma)

            inlet_pred = model(inlet_inputs)
            loss_inlet = torch.mean((inlet_pred - inlet_targets)**2)
            
            surface_pred = model(surface_inputs)
            loss_surface = torch.mean(surface_pred[:, 1:3]**2)

            farfield_pred = model(farfield_inputs)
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
            print(f"L-BFGS Epoch {epoch}/{iter_lbfgs}, Loss: {current_loss:.10f}")
            update_dashboard(current_epoch, current_loss)

        # Saves my computer blowing up
        loss_change = abs(previous_loss - current_loss)
        if loss_change < 1e-8:
            print(f" L-BFGS flatlined. Early stopping triggered at Epoch {epoch}.")
            break

        previous_loss = current_loss

except KeyboardInterrupt:
    print("\n[!] Training interrupted by user\n")


# Save the trained weights once finished
torch.save(model.state_dict(), "hypersonic_pinn.pth")
print("Training complete. Model saved as 'hypersonic_pinn.pth'")

plt.savefig("Convergence_plot.png", dpi=300)
print("Final convergence plot saved as 'convergence_history.png'")

# Keep the final plot window open
plt.ioff()
plt.show()