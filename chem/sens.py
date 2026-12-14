import sys, numpy as np, torch
sys.path.insert(0,'/home/maik/QuantumAI/chem')
import refit
for lim in (0.0200,0.0205,0.0210,0.0220,0.0240):
    refit.E1=refit.E2=lim
    w,W,r=refit.run(45,iters=25,inner=80,log=False)
    print(f'limit={lim:.4f} leff={r["leff"]:.5f} e1={r["e1"]:.6f} e2={r["e2"]:.6f} gap={r["gap"]:.6f} Lam={r["Lam"]:.3f}',flush=True)
