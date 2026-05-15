#from visualise import grid_pts
#from visualise import X
import torch
import numpy as np
import matplotlib.pyplot as plt
from model import PINN
from geometry import is_inside_capsule

# Normalise 
def normalise(val, v_min, v_max):
    return (val - v_min) / (v_max - v_min)

# Create a High-Resolution Grid
def get_grid():
    print("Generating high-resolution flow field...")
    # Using 200x200 for a crisp, publication-quality contour plot
    x_range = np.linspace(-2, 5, 200) 
    y_range = np.linspace(-3, 3, 200)
    X, Y = np.meshgrid(x_range, y_range)
 
    grid_pts = torch.tensor(np.column_stack((X.ravel(), Y.ravel())), dtype=torch.float32)
    return X, Y, grid_pts

# Run Inference (Predict the flow)
def plot_1d_parametric_sweep(model):
    print("Generating 1D parametric sweep ...")
    mach_range = np.linspace(2, 7, 10) # 10 equally-spaced Mach numbers
    fixed_re = 10000
    gamma = 1.4

    cp_pinn = []

    x_centreline = torch.linspace(-2.0, -1.0, 100).unsqueeze(1)
    y_centreline = torch.zeros_like(x_centreline)

    for m in mach_range:
        norm_m = normalise(torch.tensor([[m]], dtype=torch.float32), 2.0, 7.0).repeat(100, 1)
        norm_re = normalise(torch.tensor([[fixed_re]], dtype=torch.float32), 5000, 15000).repeat(100, 1)
        
        inputs = torch.cat([x_centreline, y_centreline, norm_re, norm_m], dim=1)

        with torch.no_grad():
            preds = model(inputs).numpy()
        
        max_p = np.max(preds[:, 3])
        cp = (2/(gamma*m**2))*(max_p - 1)
        cp_pinn.append(cp)
    
    plt.figure(figsize=(8,5))
    plt.plot(mach_range, cp_pinn, 'r-o', linewidth=2, label="PINN predicted $C_{p, max}$")
    plt.xlabel("Mach Number")
    plt.ylabel("Pressure Coefficient ($C_{p, max}$)")
    plt.title("1D Parametric Sweep: Stagnation Point Pressure Coefficient vs Mach Number")
    plt.legend()
    plt.grid(True, ls='--')
    plt.savefig("mach_sweep.png", dpi=300)
    print("Saved stagnation point pressure coefficient vs mach number as 'mach_sweep.png'")

def plot_multi_panel_sweep(model):
    print("Generating multi-panel sweep...")
    mach_test = [2.0,4.0,7.0]
    fixed_re = 10000

    X, Y, grid_pts = get_grid()
    
    flat_mask = is_inside_capsule(grid_pts.numpy())
    inside_capsule = flat_mask.reshape(200,200)

    fig, axes = plt.subplots(1, 3, figsize=(15,5))

    for i, m in enumerate(mach_test):
        norm_m = normalise(torch.tensor([[m]], dtype=torch.float32), 2.0, 7.0).repeat(grid_pts.shape[0],1)
        norm_re = normalise(torch.tensor([[fixed_re]], dtype=torch.float32), 5000, 15000).repeat(grid_pts.shape[0],1)
        
        inputs = torch.cat([grid_pts, norm_re, norm_m], dim=1)

        with torch.no_grad():
            p_field = model(inputs).numpy()[:, 3].reshape(200, 200)

        p_field[inside_capsule] = np.nan

        cp = axes[i].contourf(X, Y, p_field, levels=50, cmap='jet')
        fig.colorbar(cp, ax=axes[i])
        axes[i].set_title(f"Pressure Field (Mach {m})")
        axes[i].set_xlabel("X Coordinate")
        if i == 0: axes[i].set_ylabel("Y Coordinate")
        axes[i].set_aspect('equal')
        
    plt.tight_layout()
    plt.savefig("mach_comparison_panel.png", dpi=300)
    print("Saved -> 'mach_comparison_panel.png'")

# Live probe
def start_interactive_probe(model, test_mach=5.0, test_re=10000.0):
    print(f"\nLaunching Live Probe (Mach {test_mach}, Re {test_re})...")
    X, Y, grid_pts = get_grid()
    flat_mask = is_inside_capsule(grid_pts.numpy())
    inside_capsule = flat_mask.reshape(200, 200)

    # Initial 4D grid prediction for the visual layer
    n_m = normalise(torch.tensor([[test_mach]], dtype=torch.float32), 2.0, 7.0).repeat(grid_pts.shape[0], 1)
    n_re = normalise(torch.tensor([[test_re]], dtype=torch.float32), 5000.0, 15000.0).repeat(grid_pts.shape[0], 1)
    
    inputs = torch.cat([grid_pts, n_re, n_m], dim=1)
    
    with torch.no_grad():
        p_field = model(inputs).numpy()[:, 3].reshape(200, 200)
        
    p_field[inside_capsule] = np.nan

    fig, ax = plt.subplots(figsize=(10, 6))
    cp = ax.contourf(X, Y, p_field, levels=100, cmap='jet')
    fig.colorbar(cp, ax=ax)
    ax.set_title(f"Live Probe Wind Tunnel (Click anywhere)\nOperating State: Mach {test_mach}, Re {test_re}")
    ax.set_xlabel("X Coordinate")
    ax.set_ylabel("Y Coordinate")
    ax.set_aspect('equal')

    # Internal probe function adapted for 4D
    def probe_wind_tunnel(model_pinn, x_val, y_val):
        pt_n_m = normalise(test_mach, 2.0, 7.0)
        pt_n_re = normalise(test_re, 5000.0, 15000.0)
        pt_tensor = torch.tensor([[x_val, y_val, pt_n_re, pt_n_m]], dtype=torch.float32)
        with torch.no_grad():
            prediction = model_pinn(pt_tensor).numpy()[0]
        return prediction[1], prediction[2], prediction[3]

    def onclick(event):
        if event.xdata is not None and event.ydata is not None:
            x, y = event.xdata, event.ydata
            u, v, p = probe_wind_tunnel(model, x, y)
            vel_mag = np.sqrt(u**2 + v**2)
            
            print("-" * 50)
            print(f" PROBE LOCATION : X={x:.2f}, Y={y:.2f}")
            print(f"VELOCITY      : {vel_mag:.3f} (u={u:.2f}, v={v:.2f})")
            print(f"PRESSURE (P)  : {p:.3f}")
            
            # Diagnostic freestream error calculation
            if x < -1.5:
                p_err = abs(p - 1.0) / 1.0 * 100
                print(f"FREESTREAM ERR : {p_err:.2f}% deviation from P=1.0 theory")

    fig.canvas.mpl_connect('button_press_event', onclick)
    plt.show()

# --- MAIN EXECUTION ---
if __name__ == "__main__":
    pinn_model = PINN()
    try:
        pinn_model.load_state_dict(torch.load("hypersonic_pinn.pth", weights_only=True))
        print("Successfully loaded trained model weights.")
    except FileNotFoundError:
        print("Error: Could not find 'hypersonic_pinn.pth'. Ensure you are in the correct directory.")
        exit()
        
    pinn_model.eval() # Secure evaluation mode
    
    # 1. Output the Theoretical Validation Trend
    plot_1d_parametric_sweep(pinn_model)
    
    # 2. Output the Flight Envelope Multi-Panel
    plot_multi_panel_sweep(pinn_model)
    
    # 3. Launch the Diagnostic Window
    start_interactive_probe(pinn_model, test_mach=5.0, test_re=10000.0)