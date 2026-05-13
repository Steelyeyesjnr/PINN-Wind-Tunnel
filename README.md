# Hypersonic Reentry 2D PINN
## Analysis of Neural Models for Aerodynamic Optimisation

**Project Goal:** To develop a lightweight, CPU-efficient Physics-Informed Neural Network (PINN) capable of simulating compressible, steady-state hypersonic flow over a 2D blunt-body reentry capsule. This model serves as the foundation for optimising heat shield geometry by minimising the drag coefficient ($C_d$) without traditional CFD mesh overhead.

## Project Status
- [x] **Phase 1: Mathematical Framework** (Compressible Navier-Stokes)
- [x] **Phase 2: Domain Scaffolding** (`geometry.py` & LHS Sampling)
- [x] **Phase 3: Neural Network Architecture** (`model.py` & Xavier Init)
- [x] **Phase 4: Physics Loss Implementation** (`physics.py` & Autograd)
- [ ] **Phase 5: Training, Optimisation & Visualisation** (In Progress)

---

## Phase 3: Neural Network Architecture (`model.py`)
The "brain" of the simulation is a Multi-Layer Perceptron (MLP) designed for high-dimensional gradient tracking:
- **Structure:** 4 hidden layers with 64 neurons each.
- **Activation:** `Tanh` functions are used to ensure the continuous second-order derivatives required for viscous stress calculations.
- **Initialisation:** **Xavier Normal (Glorot)** initialisation is applied to weights to prevent gradient vanishing during the early stages of hypersonic shock formation.
- **I/O:** Inputs $(x, y)$ coordinates; Outputs Fluid State vector $[\rho, u, v, p]$.

## Phase 4: Physics Loss Implementation (`physics.py`)
The model is governed by the **Steady-State, Compressible 2D Navier-Stokes Equations**. Instead of a mesh, we enforce physics via a composite loss function.

### Viscous Stress Tensor
We implement the full viscous stress components ($\tau$) to account for skin friction at high Mach numbers:
$$\tau_{xx} = 2\mu \frac{\partial u}{\partial x} - \frac{2}{3}\mu \left( \frac{\partial u}{\partial x} + \frac{\partial v}{\partial y} \right), \quad \tau_{xy} = \mu \left( \frac{\partial u}{\partial y} + \frac{\partial v}{\partial x} \right)$$

### The Residual System
The PINN minimises the squared residuals of three partial differential equations:
1. **Continuity:** $\nabla \cdot (\rho \vec{V}) = 0$
2. **X-Momentum:** $\rho(\vec{V} \cdot \nabla)u + \frac{\partial P}{\partial x} = \frac{\partial \tau_{xx}}{\partial x} + \frac{\partial \tau_{xy}}{\partial y}$
3. **Y-Momentum:** $\rho(\vec{V} \cdot \nabla)v + \frac{\partial P}{\partial y} = \frac{\partial \tau_{xy}}{\partial x} + \frac{\partial \tau_{yy}}{\partial y}$

## Phase 5: Training & Live Dashboard
Training utilises a weighted loss strategy to balance boundary adherence with physical laws:
$$L_{total} = w_{pde}L_{pde} + w_{inlet}L_{inlet} + w_{surf}L_{surf} + w_{far}L_{far}$$

- **Optimiser:** Initial convergence via **Adam** ($lr=1e-3$), with planned fine-tuning via **L-BFGS** for shock sharpening.
- **Live Visualisation:** An interactive Matplotlib dashboard (`plt.ion()`) monitors Pressure ($P$), Velocity Magnitude, and Physics Residuals every 500 epochs to verify shockwave stability without generating excessive image files.

## Future Work: Axisymmetric Upgrade (2.5D)
To increase fidelity, the engine will be upgraded to **Axisymmetric Navier-Stokes**. This adds source terms (e.g., $\frac{\rho v}{r}$) to account for the 3D nature of the capsule while remaining computationally efficient for local CPU execution.

# References 
## Navier Stokes
- https://web.stanford.edu/~cantwell/AA210A_Course_Material/AA210A_Lectures/AA210A_Chapter_6_Forms_of_the_equations_Brian_J_Cantwell.pdf
## Latin HyperCube Sampling
- https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.qmc.LatinHypercube.html
## Two Phase Optimisation
- https://arxiv.org/html/2409.07296v1
## L-BFGS 
- https://pages.cs.wisc.edu/~yudongchen/cs726_sp23/Lecture_23_L-BFGS.pdf
- https://towardsdatascience.com/numerical-optimization-based-on-the-l-bfgs-method-f6582135b0ca/