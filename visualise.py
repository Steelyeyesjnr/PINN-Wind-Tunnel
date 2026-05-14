import torch
import numpy as np
import matplotlib.pyplot as plt
from model import PINN
from geometry import is_inside_capsule

# 1. Load the Trained Model
model = PINN()
try:
    model.load_state_dict(torch.load("hypersonic_pinn.pth"))
    print("Successfully loaded trained model weights.")
except FileNotFoundError:
    print("Error: Could not find 'hypersonic_pinn.pth'. Ensure you are in the correct directory.")
    exit()

model.eval() # Set to evaluation mode! 

# 2. Create a High-Resolution Grid
print("Generating high-resolution flow field...")
# Using 200x200 for a crisp, publication-quality contour plot
x_range = np.linspace(-2, 5, 200) 
y_range = np.linspace(-3, 3, 200)
X, Y = np.meshgrid(x_range, y_range)

grid_pts = torch.tensor(np.column_stack((X.ravel(), Y.ravel())), dtype=torch.float32)

# 3. Run Inference (Predict the flow)
with torch.no_grad():
    preds = model(grid_pts).numpy()

# Extract variables and reshape to match the 200x200 grid
u = preds[:, 1].reshape(200, 200)
v = preds[:, 2].reshape(200, 200)
p = preds[:, 3].reshape(200, 200)
vel_mag = np.sqrt(u**2 + v**2)

# 4. Extract Stagnation Pressure for Verification
# Centerline is at y=0, which corresponds to the middle row of our grid (index 100)
centerline_pressure = p[100, :]
max_pressure = np.max(centerline_pressure)
print(f"--> Predicted Max Stagnation Pressure: {max_pressure:.4f}")

# Convert the flattened grid points back to a numpy array for the geometry function
coords_for_mask = grid_pts.numpy()

# Call the exact function from geometry.py
flat_mask = is_inside_capsule(coords_for_mask)

# Reshape the flat 40,000-point mask back into the 200x200 grid
inside_capsule = flat_mask.reshape(200, 200)

# Overwrite the PINN's internal ghost data with NaNs
p[inside_capsule] = np.nan
vel_mag[inside_capsule] = np.nan

# 5. Plot the Results
fig, ax = plt.subplots(2, 1, figsize=(10, 10))

# Panel 1: Pressure Plot
cp1 = ax[0].contourf(X, Y, p, levels=100, cmap='jet')
fig.colorbar(cp1, ax=ax[0])
ax[0].set_title(f"Final Pressure Field (Peak P = {max_pressure:.2f})")
ax[0].set_xlabel("X Coordinate")
ax[0].set_ylabel("Y Coordinate")
ax[0].set_aspect('equal') # Keeps the capsule shape from stretching

# Panel 2: Velocity Magnitude Plot
cp2 = ax[1].contourf(X, Y, vel_mag, levels=100, cmap='viridis')
fig.colorbar(cp2, ax=ax[1])
ax[1].set_title(f"Final Velocity Magnitude")
ax[1].set_xlabel("X Coordinate")
ax[1].set_ylabel("Y Coordinate")
ax[1].set_aspect('equal')

plt.tight_layout()

# Save the high-res image and show it
plt.savefig("final_mach5_simulation.png", dpi=300)
print("Saved visualization as 'final_mach5_simulation.png'")


# Virtual probe function
def probe_wind_tunnel(model, x, y):
    point = torch.tensor([[x, y]], dtype=torch.float32)
    with torch.no_grad():
        prediction = model(point).numpy()[0]
    u, v, p = prediction[1], prediction[2], prediction[3]
    return u, v, p

# Click-listener function
def onclick(event):
    # Make sure we actually clicked inside the graph
    if event.xdata is not None and event.ydata is not None:
        x, y = event.xdata, event.ydata
        u, v, p = probe_wind_tunnel(model, x, y)
        print(f"probe @ X:{x:.2f}, Y:{y:.2f} | Velocity: u={u:.3f}, v={v:.3f} | Pressure: {p:.3f}")

fig = plt.gcf() # Get current figure
fig.canvas.mpl_connect('button_press_event', onclick)

# Pause execution until you close the window
plt.show()