## Validation & Testing Log

| Test ID | Objective | Aero Parameters | Network & Training | Final Loss | Key Observations |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Base-01** | Baseline 2D Convergence | Mach: 5.0<br>Re: 1000<br>$\gamma$: 1.4 | 4x64 MLP (Tanh)<br>Adam ($1e^{-3}$)<br>Epochs: 10,000 | $0.001509$ | Successful convergence across 3 orders of magnitude. Clear detached shock and energy conversion observed. Peak stagnation pressure of 1.81 suggests the model successfully learned the Pressure Coefficient ($C_p$) or experienced shock smearing due to high viscosity ($Re=1000$). |
| **Base-02** | Implement L-BFGS Finisher | Mach: 5.0<br>Re: 1000<br>$\gamma$: 1.4 | 4x64 MLP (Tanh)<br>Adam ($1e^{-3}$)<br>Epochs: 10,000 | $$ |  |