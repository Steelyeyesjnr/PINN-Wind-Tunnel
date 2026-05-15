## Validation & Testing Log

| Test ID | Objective | Aero Parameters | Network & Training | Final Loss | Key Observations |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Base-01** | Baseline 2D Convergence | Mach: 5.0<br>Re: 1000<br>$\gamma$: 1.4 | 4x64 MLP (Tanh)<br>Adam ($1e^{-3}$)<br>Epochs: 10,000 | $0.001509$ | Successful convergence across 3 orders of magnitude. Clear detached shock and energy conversion observed. Peak stagnation pressure of 1.81 suggests the model successfully learned the Pressure Coefficient ($C_p$) or experienced shock smearing due to high viscosity ($Re=1000$). |
| **Base-02** | Implement L-BFGS Finisher | Mach: 5.0<br>Re: 1000<br>$\gamma$: 1.4 | 4x64 MLP (Tanh)<br>Adam ($1e^{-3}$) & L-BFGS (max_iter = 20)<br>Epochs: 10,000 | $0.000011$ | Loss dropped by two orders of magnitude immediately at phase transition. Peak stagnation pressure increased to 1.93, closely approaching the theoretical Newtonian $C_p$ limit of 2.0. Shockwave compression noticeably sharpened compared to Adam-only baseline. |
| **Base-03** | Parameter Optimisation (lambda change to 10.0) | Mach: 5.0<br>Re: 1000<br>$\gamma$: 1.4 | 4x64 MLP (Tanh)<br>Adam ($1e^{-3}$) & L-BFGS (max_iter = 20)<br>Epochs: 10,000 | $0.000033$ | Stagnation point mathematically verified via GUI probe (u≈0, p=1.925). Wake region remained unchanged despite 10x PDE weighting. Conclusion: Wake anomaly is not caused by loss imbalance |
| **Base-04** | Change achitecture slightly | Mach: 5.0<br>Re: 1000<br>$\gamma$: 1.4 | 8x128 MLP (Tanh)<br>Adam ($1e^{-3}$) & L-BFGS (max_iter = 20)<br>Epochs: 10,000 | $0.000004$ | Network experienced mode collapse/trivial solution. GUI probes confirmed uniform high pressure (~1.85) and near-zero velocity across the entire domain. The over-parameterised network bypassed boundary constraints to artificially zero-out PDE gradients. |
| **Base-05** | Change Re to 10000 | Mach: 5.0<br>Re: 10000<br>$\gamma$: 1.4 | 4x64 MLP (Tanh)<br>Adam ($1e^{-3}$) & L-BFGS (max_iter = 20)<br>Epochs: 10,000 | $0.000004$ | The network achieved a highly converged loss score, but GUI probes revealed a physically invalid "closed box" state (near-zero velocity and uniform high pressure across the entire domain). This was diagnosed as a missing farfield boundary condition. Without a forced free-stream boundary at the top and bottom of the domain, the network halted all momentum to artificially perfectly satisfy the Navier-Stokes equations. |
| **Base-06** | Base-05 with Farfield Boundary Condition fix | Mach: 5.0<br>Re: 10000<br>$\gamma$: 1.4 | 4x64 MLP (Tanh)<br>Adam ($1e^{-3}$) & L-BFGS (max_iter = 20)<br>Epochs: 10,000 | $0.000014$ | Complete success. The farfield boundary condition successfully opened the virtual wind tunnel. The model correctly generated a detached bow shock, free-stream recovery at the boundaries, and a physically accurate aerodynamic wake/shadow behind the blunt body. This confirms the 4x64 architecture is highly capable of modeling high-Reynolds hypersonic flow when boundary constraints are properly posed. |

## **Base-06** become somewhat of a foundation model to speed up learning

## Mach 15 test (Re = 10,000, Architecture = 4x64, LHS air points = 2500)
***Transfer learning active from Base-06***
| Mach | Adam Iterations | Final Loss | Peak Stagnation Pressure | Wake Velocity (u) | Notes / Shockwave Behavior |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 15.0 | 2000 | 0.000004 | 1.713 | 0.008 | Grid Resolution Failure. Network achieved low loss but failed to resolve physical shock jump. 2500 points insufficient for Mach 15 gradients; shockwave artificially smeared |


## Mach 15 test V2 (Re = 10,000, Architecture = 4x64, LHS air points = 10000)
***Transfer learning active from Base-06***
| Mach | Adam Iterations | Final Loss | Peak Stagnation Pressure | Wake Velocity (u) | Notes / Shockwave Behavior |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 15.0 | 2000 | 0.000013 | 1.660 | -0.005 | Fundamental Physics Failure. Despite 10,000 collocation points, peak pressure dropped below Mach 5 levels. Model exhibited severe Spectral Bias, artificially smearing the shockwave to minimise PDE loss gradients. Transfer learning trapped the optimiser in a non-physical local minimum. |

## Testing Mach 5 again (Re = 10,000, Architecture = 4x64, LHS air points = 10000)
***Transfer learning active from Base-06***
| Mach | Adam Iterations | Final Loss | Peak Stagnation Pressure | Wake Velocity (u) | Notes / Shockwave Behavior |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 5.0 (High-Res) | 2000* | 9.0e-6 | 1.650 | 0.000 | Grid-Independence Verified. 10,000 air points resolved the bow shock without artificial smearing. True 4x64 network capacity established with an 8.7% error against Rayleigh theory. Wake flow mathematically stagnant. (Transfer learning from Base-06 applied) |

## 4D Parametric Surrogate Development (Mach 2.0 - 7.0, Re 5,000 - 15,000)
***Transition from static solver to continuous flight envelope surrogate***

| Test ID | Objective | Aero Parameters | Network & Training | Final Loss | Key Observations |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Parametric-01** | Initial 4D Parametric Implementation | Mach: [2.0, 7.0]<br>Re: [5000, 15000]<br>$\gamma$: 1.4 | 4x64 MLP (Tanh)<br>Adam ($1e^{-3}$)<br>Epochs: 10,000 | 2.500000 | **Activation Saturation (Flatline).** Feeding raw Reynolds numbers (15,000) instantly saturated the Tanh layers, causing vanishing gradients. Required implementing Min-Max feature scaling [0, 1] for network inputs, coupled with physical denormalization within the PDE loss function to preserve viscosity ($\mu = 1/Re$) math. |
| **Parametric-02** | 4D Sweep with Normalised Inputs | Mach: [2.0, 7.0]<br>Re: [5000, 15000]<br>$\gamma$: 1.4 | 4x64 MLP (Tanh)<br>Adam & L-BFGS<br>Epochs: 10k + 1k | $5.95e^{-5}$ | **Mode Collapse / Parameter Neglect.** Network converged nicely but produced an identical flow field for Mach 2.0, 4.0, and 7.0. Identified that static inlet boundary conditions allowed the model to memorize one state. The network ignored the physical Mach parameter because the freestream $u$ velocity target was not dynamically tethered to it. |
| **Parametric-03** | Dynamic Boundary Constraints | Mach: [2.0, 7.0]<br>Re: [5000, 15000]<br>$\gamma$: 1.4 | 4x64 MLP (Tanh)<br>Adam & L-BFGS<br>Epochs: 10k + 1k | *Pending* | **Complete Success.** By actively coupling the $u_{inlet}$ target to the randomized Mach tensor per batch, the network successfully learned the shifting bow shock physics. Global trend validation confirmed the network accurately predicts the $C_p$ decay curve ($1/M^2$) matching Rayleigh Pitot theory. L-BFGS phase stabilized by moving resampling outside the `closure()` function. |