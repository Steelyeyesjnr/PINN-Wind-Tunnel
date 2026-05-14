import numpy as np
from scipy.stats import qmc
import matplotlib.pyplot as plt

def generate_lhs_points(n_points, x_min, x_max, y_min, y_max):
    # Latin Hypercube Sampling
    sampler = qmc.LatinHypercube(d=2)
    sample = sampler.random(n=n_points)
    
    # Scale requires an array of lower bounds and upper bounds
    l_bounds = [x_min, y_min]
    u_bounds = [x_max, y_max]
    points = qmc.scale(sample, l_bounds, u_bounds)
    return points

def is_inside_capsule(coords, radius=1.0):
    x = coords[:, 0]
    y = coords[:, 1]
    inside_circle = (x**2 + y**2) < radius**2
    left_half = x <= 0
    
    return inside_circle & left_half

def get_training_data():
    # Domain bounds
    x_min, x_max = -2, 5
    y_min, y_max = -3, 3
    radius = 1.0

    # 1. AIR POINTS (Collocation)
    n_air = 10000
    raw_points = generate_lhs_points(n_air, x_min, x_max, y_min, y_max)
    inside_mask = is_inside_capsule(raw_points, radius)
    air = raw_points[~inside_mask]

    # 2. SURFACE POINTS (Semi-circle heat shield + flat back)
    n_surface_curve = 150
    n_surface_back = 50
    
    # The curved heat shield (from pi/2 to 3*pi/2)
    theta = np.linspace(np.pi/2, 3*np.pi/2, n_surface_curve)
    curve_x = radius * np.cos(theta)
    curve_y = radius * np.sin(theta)
    
    # The flat back (straight line up and down at x=0)
    back_y = np.linspace(-radius, radius, n_surface_back)
    back_x = np.zeros_like(back_y)
    
    # Combine them into one surface array
    surface_curve = np.column_stack((curve_x, curve_y))
    surface_back = np.column_stack((back_x, back_y))
    surface = np.vstack((surface_curve, surface_back))

    # 3. INLET POINTS (Explicitly on the far left wall)
    n_inlet = 100
    inlet_y = np.linspace(y_min, y_max, n_inlet)
    inlet_x = np.full_like(inlet_y, x_min)
    inlet = np.column_stack((inlet_x, inlet_y))

    # 4. OUTLET POINTS (Explicitly on the far right wall)
    n_outlet = 100
    outlet_y = np.linspace(y_min, y_max, n_outlet)
    outlet_x = np.full_like(outlet_y, x_max)
    outlet = np.column_stack((outlet_x, outlet_y))

    # 5. FAR-FIELD POINTS (Top and Bottom "Slip Walls")
    n_farfield = 150
    
    # Top boundary (y = 3)
    top_x = np.linspace(x_min, x_max, n_farfield)
    top_y = np.full_like(top_x, y_max)
    
    # Bottom boundary (y = -3)
    bottom_x = np.linspace(x_min, x_max, n_farfield)
    bottom_y = np.full_like(bottom_x, y_min)
    
    # Combine them
    farfield = np.vstack((np.column_stack((top_x, top_y)), 
                          np.column_stack((bottom_x, bottom_y))))

    return inlet, outlet, surface, air, farfield

def plot_domain(inlet, outlet, surface, air, farfield):
    plt.figure(figsize=(10, 6))
    
    # Plot everything with distinct colors
    plt.scatter(air[:, 0], air[:, 1], s=2, c='lightgray', label='Air')
    plt.scatter(inlet[:, 0], inlet[:, 1], s=15, c='blue', label='Inlet')
    plt.scatter(outlet[:, 0], outlet[:, 1], s=15, c='green', label='Outlet')
    plt.scatter(surface[:, 0], surface[:, 1], s=15, c='red', label='Capsule Surface')
    plt.scatter(farfield[:, 0], farfield[:, 1], s=15, c='purple', label='Farfield (Slip Walls)')
    
    plt.axis('equal') # Prevents the circle from looking like an oval
    plt.legend(loc='upper right')
    plt.title("PINN Computational Domain & Sampling")
    plt.xlabel("X Coordinate")
    plt.ylabel("Y Coordinate")
    plt.show()

if __name__ == "__main__":
    inlet, outlet, surface, air, farfield = get_training_data()
    plot_domain(inlet, outlet, surface, air, farfield)