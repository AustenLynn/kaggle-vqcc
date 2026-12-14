"""Weight refit with split nonnegative variables (smooth L1) and L-BFGS-B; reports lambda_eff vs error limit."""
import sys, time, numpy as np, torch
from scipy.optimize import minimize
sys.path.insert(0,'/home/maik/QuantumAI/chem')
from model import Model
m=Model('/home/maik/QuantumAI/chem/pre_public.npz')
w0=m.d['w']; W0=m.d['W']; R,B,C=w0.shape; n=R*B*C; GAPF=3.914898
def metrics_split(x):
    p=x[:n].view(R,B,C); q=x[n:2*n].view(R,B,C); W=x[2*n:].view(R,C)
    w=p-q; r=m.metrics(w,W)
    # replace l1 by p+q (>= |w|), equal at optimum
    wB=W+w.sum(1); ev_abs=r['Lam']-0.25*((w.abs().sum(1)+wB.abs())**2).sum()
    lh2=0.25*(((p+q).sum(1)+torch.sqrt(wB*wB+1e-16))**2).sum()
    Lam=ev_abs+lh2; gc=torch.clamp(r['gap'],min=1.0,max=8.0); leff=torch.sqrt(gc*(2*Lam-gc))
    return r,leff
def solve(lim,x0,mus=(1e2,1e3,1e4,1e5,1e6,1e7),maxit=400):
    x=x0.copy(); bounds=[(0,None)]*(2*n)+[(None,None)]*(R*C)
    for mu in mus:
        def f(xn):
            if not np.all(np.isfinite(xn)): return 1e30,np.zeros_like(xn)
            x_=torch.tensor(xn,requires_grad=True); r,leff=metrics_split(x_)
            g=torch.stack([(r['e1']**2-lim**2)*1e4,(r['e2sq']-lim**2)*1e4,((GAPF+2e-9)-r['gap'])*10])
            L=leff+mu*(torch.clamp(g,min=0)**2).sum(); L.backward(); gr=x_.grad.numpy().copy()
            if not (np.isfinite(float(L)) and np.all(np.isfinite(gr))):
                print('nonfinite: L',float(L),'leff',float(leff),'gap',float(r['gap']),'Lam',float(r['Lam']),'badgrad',int((~np.isfinite(gr)).sum()),flush=True); return 1e30,np.zeros_like(xn)
            return float(L),gr
        res=minimize(f,x,jac=True,method='L-BFGS-B',bounds=bounds,options=dict(maxiter=maxit,maxcor=30,ftol=1e-15,gtol=1e-12))
        x=res.x
    with torch.no_grad():
        xt=torch.tensor(x); r=m.metrics((xt[:n]-xt[n:2*n]).view(R,B,C),xt[2*n:].view(R,C))
    return x,{k:float(v) for k,v in r.items()}
x0=np.concatenate([np.clip(w0,0,None).ravel(),np.clip(-w0,0,None).ravel(),W0.ravel()])
for lim in [float(a) for a in sys.argv[1:]]:
    t=time.time(); x,r=solve(lim,x0)
    print(f'limit={lim:.4f} leff={r["leff"]:.5f} e1={r["e1"]:.7f} e2={r["e2"]:.7f} gap={r["gap"]:.7f} Lam={r["Lam"]:.3f} t={time.time()-t:.0f}s',flush=True)
    np.save(f'/home/maik/QuantumAI/chem/sens_x_{lim}.npy',x)
