# Hypersonic Reentry 2D PINN
## Analysis of Neural Models for Aerodynamic Optimisation

**Project Goal:** To develop a lightweight, CPU-efficient Physics-Informed Neural Network (PINN) capable of simulating compressible, steady-state hypersonic flow over a 2D blunt-body reentry capsule. This model serves as the foundation for optimising heat shield geometry by minimising the drag coefficient ($C_d$) without traditional CFD mesh overhead.

## Project Status
- [x] **Phase 1: Mathematical Framework** (Compressible Navier-Stokes)
- [x] **Phase 2: Domain Scaffolding** (`geometry.py` & LHS Sampling)
- [x] **Phase 3: Neural Network Architecture** (`model.py` & Xavier Init)
- [x] **Phase 4: Physics Loss Implementation** (`physics.py` & Autograd)
- [x] **Phase 5: Training, Optimisation & Visualisation** (results in `test results/results.md`, test are ongoing)
- [ ] **Phase 6: Increasing Parametric Inputs to Include Mach and Reynolds Number** (In Progress)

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

## Analytical Verification: The Rayleigh Pitot Tube Formula

To mathematically verify the accuracy of the Physics-Informed Neural Network (PINN), the empirical predictions must be benchmarked against classical aerodynamic theory. For a blunt-body reentry capsule at hypersonic speeds, the most critical validation metric is the **Stagnation Pressure** at the tip of the heat shield. 

Because the flow is supersonic ($M > 1$), a detached normal shockwave forms ahead of the capsule. The exact theoretical pressure drop across this shockwave is governed by the **Rayleigh Pitot Tube Formula**.

### The Mathematical Benchmark
The formula relates the total stagnation pressure behind the shock ($P_{t2}$) to the static free-stream pressure ahead of the shock ($P_1$) as a function of the Mach number ($M_1$) and the specific heat ratio of air ($\gamma$):

$$\frac{P_{t2}}{P_1} = \left[ \frac{(\gamma + 1) M_1^2}{2} \right]^{\frac{\gamma}{\gamma - 1}} \left[ \frac{\gamma + 1}{2 \gamma M_1^2 - (\gamma - 1)} \right]^{\frac{1}{\gamma - 1}}$$

For our `Base-06` standard flight envelope, the parameters are:
* **$M_1$** (Free-stream Mach Number) = $5.0$
* **$\gamma$** (Heat Capacity Ratio for Air) = $1.4$

Plugging these values into the equation yields the exact theoretical pressure ratio:

$$\frac{P_{t2}}{P_1} = \left[ \frac{2.4 \times 25}{2} \right]^{3.5} \left[ \frac{2.4}{2.8 \times 25 - 0.4} \right]^{2.5} = 32.65$$

### Converting to Non-Dimensional Pressure Coefficient ($C_p$)
Because the PINN operates in a non-dimensionalised mathematical space to maintain gradient stability, we evaluate the stagnation pressure using the **Maximum Pressure Coefficient ($C_{p, max}$)**. The pressure coefficient normalises the massive 32.65x pressure jump against the dynamic pressure of the flow.

To validate the PINN's neural network predictions against classical aerodynamics, we derive this formula from fundamental principles:

**1. The Base Definition**
The pressure coefficient compares the local pressure jump on the capsule ($P - P_1$) to the kinetic energy of the incoming freestream air, known as dynamic pressure ($q_1$):
$$C_p = \frac{P - P_1}{q_1}$$

**2. Accounting for Compressibility**
At Mach 5, the fluid is highly compressible. By applying the Ideal Gas Law and the definition of the speed of sound ($a = \sqrt{\gamma R T}$), we can rewrite the dynamic pressure strictly in terms of Mach number ($M_1$) and the specific heat ratio ($\gamma$):
$$q_1 = \frac{\gamma}{2} P_1 M_1^2$$

**3. The Compressible $C_p$ Equation**
Substituting this compressible dynamic pressure back into the base definition yields the general formula for pressure coefficient in high-speed flow:
$$C_p = \frac{2}{\gamma M_1^2} \left[ \frac{P}{P_1} - 1 \right]$$

**4. The Stagnation Point (Normal Shock)**
The absolute maximum pressure in the flow field occurs at the stagnation point exactly on the nose of the capsule. By replacing the generic local pressure ($P$) with the total stagnation pressure directly behind the bow shock ($P_{t2}$), we arrive at the theoretical maximum $C_p$:
$$C_{p, max} = \frac{2}{\gamma M_1^2} \left[ \frac{P_{t2}}{P_1} - 1 \right]$$

**Mach 5 Baseline Validation**
For our specific baseline test, the stagnation pressure ratio ($\frac{P_{t2}}{P_1}$) is calculated analytically using standard Rayleigh Pitot Tube relations, resulting in a 32.65x pressure jump. Plugging this into the derived equation:

$$C_{p, max} = \frac{2}{1.4 \times 25} \left[ 32.65 - 1 \right] = 1.808$$

### Verification Result
* **Theoretical Analytical Target:** $1.808$
* **PINN Prediction (`Base-06`):** $1.697$
* **Delta:** $\sim 6.1\%$ Error

**Conclusion:** For a lightweight 4x64 neural network operating without traditional mesh-based shock-capturing schemes or artificial viscosity, predicting the massive non-linear discontinuity of a Mach 5 shockwave to within ~6% of the exact Rayleigh analytical solution is a highly successful validation of the surrogate model's underlying physics engine. This $1.697$ value now serves as the golden baseline to optimise our geometric shapes against.

## Key Findings: Grid Independence and Baseline Validation

A rigorous grid-independence study was conducted to establish a validated baseline for the aerodynamic optimisation of the reentry capsule. Initial testing utilising a sparse grid of 2,500 collocation points yielded a peak stagnation pressure of $C_p = 1.697$. However, subsequent high-resolution testing utilising 10,000 collocation points revealed that the initial sparse grid artificially inflated the pressure readings by masking gradient boundaries. 

At 10,000 points, the Physics-Informed Neural Network (PINN) converged to a strictly resolved peak stagnation pressure of $C_p = 1.650$ (Loss: $9.0 \times 10^{-6}$). When benchmarked against classical Rayleigh Pitot Tube analytical theory ($C_{p, max} = 1.808$), the 4x64 neural network architecture demonstrated an 8.7% error margin. Given the absence of a traditional mesh and the highly non-linear nature of a Mach 5 bow shock at $Re = 10,000$, this confirms the surrogate model accurately captures hypersonic discontinuities. 

The $1.650$ pressure coefficient and the 10,000-point sampling strategy now serve as the locked mathematical baseline. Future architectural upgrades will introduce parametric inputs ($Mach$, $Re$) to evaluate continuous aerodynamic performance across the entire reentry flight envelope.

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
## Compressible Flow Pitot Tube
- https://web.mit.edu/16.unified/www/SPRING/fluids/Spring2008/LectureNotes/f16.pdf
