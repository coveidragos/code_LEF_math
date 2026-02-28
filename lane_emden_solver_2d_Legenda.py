import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import diags, kron, eye
from scipy.sparse.linalg import spsolve
from mpl_toolkits.mplot3d import Axes3D
from matplotlib.lines import Line2D

def solve_lane_emden_2d():
    # 1. Domain and Grid Parameters
    N = 40
    L = 1.0
    h = L / (N + 1)
    x = np.linspace(h, L-h, N)
    y = np.linspace(h, L-h, N)
    X, Y = np.meshgrid(x, y)
    
    # Model parameters
    alpha = 0.5
    beta = 0.6
    mu = 2.0
    lam = 5.0
    sigma = mu + lam
    
    # 2. Laplacian 2D
    main_diag = 2.0 * np.ones(N)
    off_diag = -1.0 * np.ones(N-1)
    D1 = diags([off_diag, main_diag, off_diag], [-1, 0, 1], shape=(N, N))
    
    Identity = eye(N)
    A_geom = (kron(Identity, D1) + kron(D1, Identity)) / h**2
    A = A_geom + sigma * eye(N**2)
    A = A.tocsc()
    
    # Weights and Data
    p = 5.0 * np.ones(N**2)
    q = 3.0 * np.ones(N**2)
    
    # Fidelity data
    u0_2d = np.sin(np.pi * X) * np.sin(np.pi * Y)
    u0 = u0_2d.flatten()
    
    # 3. Principal torsion function e1
    e1_flat = spsolve(A, np.ones(N**2))
    e1 = e1_flat.reshape((N, N))
    
    # 4. Supersolution
    C1 = np.max(e1)
    max_p = np.max(p)
    max_u0 = np.max(u0)
    
    M = 1.0
    for _ in range(50):
        rhs = max_p * (M**alpha) * (C1**alpha) + lam * max_u0
        if M >= rhs:
            break
        M = rhs + 0.1
    
    super_sol = M * e1
    
    # 5. Monotone Iteration
    u_flat = np.zeros(N**2)
    v_flat = np.zeros(N**2)
    
    max_iters = 50
    tol = 1e-6
    
    for k in range(max_iters):
        u_old = u_flat.copy()
        
        rhs_u = p * (v_flat**alpha) + lam * u0
        u_flat = spsolve(A, rhs_u)
        
        rhs_v = q * (u_old**beta) + lam * u0
        v_flat = spsolve(A, rhs_v)
        
        if np.max(np.abs(u_flat - u_old)) < tol:
            print(f"Converged at iteration {k}")
            break
            
    u = u_flat.reshape((N, N))
    v = v_flat.reshape((N, N))

    # 6. 3D Visualization
    X_plot = np.linspace(0, L, N+2)
    Y_plot = np.linspace(0, L, N+2)
    X_m, Y_m = np.meshgrid(X_plot, Y_plot)
    
    u_full = np.zeros((N+2, N+2))
    u_full[1:-1, 1:-1] = u
    
    v_full = np.zeros((N+2, N+2))
    v_full[1:-1, 1:-1] = v
    
    super_full = np.zeros((N+2, N+2))
    super_full[1:-1, 1:-1] = super_sol

    fig = plt.figure(figsize=(16, 6))
    
    # Plot 1: u and v
    ax1 = fig.add_subplot(121, projection='3d')
    surf_u1 = ax1.plot_surface(X_m, Y_m, u_full, color='royalblue', alpha=0.85)
    wire_v1 = ax1.plot_wireframe(X_m, Y_m, v_full, color='darkorange', rcount=12, ccount=12, alpha=0.7)
    
    ax1.set_title("Solutions u and v in 2D Domain")
    ax1.set_xlabel("x")
    ax1.set_ylabel("y")
    ax1.set_zlabel("Amplitude")

    # Legend for plot 1
    ax1.legend(handles=[
        Line2D([0], [0], color='royalblue', lw=4, label='Solution u'),
        Line2D([0], [0], color='darkorange', lw=2, label='Solution v')
    ], loc='upper right')

    # Plot 2: u, v, and supersolution
    ax2 = fig.add_subplot(122, projection='3d')
    surf_super = ax2.plot_surface(X_m, Y_m, super_full, color='crimson', alpha=0.35)
    surf_u2 = ax2.plot_surface(X_m, Y_m, u_full, color='royalblue', alpha=0.9)
    wire_v2 = ax2.plot_wireframe(X_m, Y_m, v_full, color='darkorange', rcount=12, ccount=12, alpha=0.7)
    
    ax2.set_title("u, v, and Supersolution M·e1")
    ax2.set_xlabel("x")
    ax2.set_ylabel("y")
    ax2.set_zlabel("Amplitude")

    # Legend for plot 2
    ax2.legend(handles=[
        Line2D([0], [0], color='crimson', lw=4, label='Supersolution M·e1'),
        Line2D([0], [0], color='royalblue', lw=4, label='Solution u'),
        Line2D([0], [0], color='darkorange', lw=2, label='Solution v')
    ], loc='upper right')
    
    plt.tight_layout()
    plt.savefig('lane_emden_2d_results.png', dpi=300)
    print("3D results saved as 'lane_emden_2d_results.png'")

if __name__ == "__main__":
    solve_lane_emden_2d()
