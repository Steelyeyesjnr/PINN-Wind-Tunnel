import torch

def get_derivatives(u, x, y):
    """
    Helper function to calculate first-order partial derivatives.
    Returns du/dx and du/dy.
    """
    du_dxy = torch.autograd.grad(
        outputs=u,
        inputs=[x, y],
        grad_outputs=torch.ones_like(u),
        create_graph=True,
        retain_graph=True
    )
    du_dx = du_dxy[0]
    du_dy = du_dxy[1]
    return du_dx, du_dy


def navier_stokes_loss(model, x, y, Re_norm, Mach_norm, gamma=1.4):
    # 1. Get model predictions (rho, u, v, p)
    predictions = model(torch.cat([x, y, Re_norm, Mach_norm], dim=1))
    rho = predictions[:,0:1] # density
    u = predictions[:,1:2] # x-velocity
    v = predictions[:,2:3] # y-velocity
    p = predictions[:,3:4] # pressure

    # 2. Calculate first derivitive
    du_dx, du_dy = get_derivatives(u, x, y)
    dv_dx, dv_dy = get_derivatives(v, x, y)
    dp_dx, dp_dy = get_derivatives(p, x, y)

    # 3. Calculate derivitive of momentum
    rho_u = rho * u
    rho_v = rho * v
    d_rho_u_dx, d_rho_u_dy = get_derivatives(rho * u, x, y)
    d_rho_v_dx, d_rho_v_dy = get_derivatives(rho * v, x, y)

    # 4. Calculate viscouse stress 
    actual_Re = (Re_norm * 10000.0)+ 5000.0
    mu = 1.0/actual_Re
    div_u = du_dx + dv_dy
    tau_xx = 2 * mu * du_dx - (2.0/3.0)* mu * div_u
    tau_yy = 2 * mu * dv_dy - (2.0/3.0)* mu * div_u
    tau_xy = mu * (du_dy + dv_dx)

    # 5. Calculate derivatives of stresses
    d_tau_xx_dx, _ = get_derivatives(tau_xx, x, y)
    _, d_tau_xy_dy = get_derivatives(tau_xy, x, y)
    d_tau_xy_dx, _ = get_derivatives(tau_xy, x, y)
    _, d_tau_yy_dy = get_derivatives(tau_yy, x, y)

    # 6. Final PDE
    # Conservation of mass
    res_mass = d_rho_u_dx + d_rho_v_dy

    # X momentum equation
    res_x_momentum = (u * d_rho_u_dx + rho_u * du_dx) + (v * d_rho_u_dy + rho_u * dv_dy) + dp_dx - d_tau_xx_dx - d_tau_xy_dy  

    # Y momentum equation
    res_y_momentum = (u * d_rho_v_dx + rho_v * du_dx) + (v * d_rho_v_dy + rho_v * dv_dy) + dp_dy - d_tau_xy_dx - d_tau_yy_dy  

    # Loss function
    loss_pde = torch.mean(res_mass**2)+torch.mean(res_x_momentum**2)+torch.mean(res_y_momentum**2)

    return loss_pde

    
   
