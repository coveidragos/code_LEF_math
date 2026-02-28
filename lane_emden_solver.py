import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve

def solve_lane_emden():
    # 1. Parametrii sistemului
    N = 200  # Numar de puncte interioare
    L = 1.0  # Lungimea domeniului [0, L]
    x = np.linspace(0, L, N+2)
    h = x[1] - x[0]
    
    alpha = 0.5
    beta = 0.6
    mu = 5.0
    lam = 10.0
    sigma = mu + lam
    
    # Greutatile p(x) si q(x)
    p = 5.0 * np.ones(N)
    q = 3.0 * np.ones(N)
    
    # Datele u0 (o functie clopot pentru test)
    u0 = np.sin(np.pi * x[1:-1])
    
    # 2. Constructia matricei Laplace discretizate: -Delta + sigma*I
    # In 1D, -Delta w approx (2*w_i - w_{i-1} - w_{i+1}) / h^2
    main_diag = (2.0 / h**2 + sigma) * np.ones(N)
    off_diag = (-1.0 / h**2) * np.ones(N-1)
    A = diags([off_diag, main_diag, off_diag], [-1, 0, 1], shape=(N, N), format='csc')
    
    # 3. Calculul solutiei de torsiune e1: (-Delta + sigma*I) e1 = 1
    e1 = spsolve(A, np.ones(N))
    
    # 4. Calculul supersolutiei (M*e1, M*e1)
    # Gasim M astfel incat M >= ||p||*M^alpha*||e1||^alpha + lam*||u0||
    C1 = np.max(e1)
    max_p = np.max(p)
    max_u0 = np.max(u0)
    
    # Iteram pentru a gasi un M suficient de mare (M - k*M^alpha >= C)
    M = 1.0
    for _ in range(100):
        rhs = max_p * (M**alpha) * (C1**alpha) + lam * max_u0
        if M >= rhs:
            break
        M = rhs + 0.1
    
    super_u = M * e1
    sub_u = np.zeros(N)
    
    # 5. Iteratie Monotona (Punct Fix)
    u = np.zeros(N)
    v = np.zeros(N)
    
    tol = 1e-7
    max_iter = 100
    
    for k in range(max_iter):
        u_old = u.copy()
        
        # Rezolvam pasul u: (-Delta + sigma*I) u_{k+1} = p*v_k^alpha + lam*u0
        rhs_u = p * (v**alpha) + lam * u0
        u = spsolve(A, rhs_u)
        
        # Rezolvam pasul v: (-Delta + sigma*I) v_{k+1} = q*u_k^beta + lam*u0
        rhs_v = q * (u_old**beta) + lam * u0
        v = spsolve(A, rhs_v)
        
        diff = np.max(np.abs(u - u_old))
        if diff < tol:
            print(f"Convergenta atinsa la iteratia {k}")
            break
            
    # 6. Vizualizare
    plt.figure(figsize=(12, 7))
    
    # Adaugam conditiile la limita 0 pentru plot
    x_full = x
    u_full = np.concatenate(([0], u, [0]))
    v_full = np.concatenate(([0], v, [0]))
    super_full = np.concatenate(([0], super_u, [0]))
    sub_full = np.concatenate(([0], sub_u, [0]))
    
    plt.plot(x_full, u_full, 'b-', linewidth=2.5, label='Solutia u(x)')
    plt.plot(x_full, v_full, 'g--', linewidth=2.5, label='Solutia v(x)')
    plt.plot(x_full, super_full, 'r:', linewidth=2, label='Supersolutia (M*e1)')
    plt.plot(x_full, sub_full, 'k-', linewidth=1, label='Subsolutia (0)')
    
    plt.fill_between(x_full, sub_full, super_full, color='red', alpha=0.05, label='Intervalul Invariant')
    
    plt.title('Sistemul Lane-Emden-Fowler: Solutie vs Sub/Super-solutii', fontsize=14)
    plt.xlabel('x', fontsize=12)
    plt.ylabel('Amplitudine', fontsize=12)
    plt.legend(loc='best')
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plt.savefig('lane_emden_results.png', dpi=300)
    print("Graficul a fost salvat ca 'lane_emden_results.png'")

if __name__ == "__main__":
    solve_lane_emden()
