import sys, time, numpy as np, torch
sys.path.insert(0,'/home/maik/QuantumAI/chem')
from model import Model
torch.manual_seed(0)
m=Model('/home/maik/QuantumAI/chem/pre_public.npz')
w0=m.d['w']; W0=m.d['W']; R,B,C0=w0.shape
E1=E2=0.02; GAPF=3.914898
def trunc(Cn):
    """Drop to Cn columns per group keeping sum_c w_c w_c^T as well as possible (G-metric SVD)."""
    w=np.zeros((R,B,Cn)); W=np.zeros((R,Cn))
    for r in range(R):
        G=m.d['G'][r*B:(r+1)*B, r*B:(r+1)*B]
        ev,U=np.linalg.eigh(G); ev=np.clip(ev,1e-12,None); Gh=(U*np.sqrt(ev))@U.T; Gih=(U/np.sqrt(ev))@U.T
        A=Gh@w0[r]; Uu,s,Vt=np.linalg.svd(A,full_matrices=False)
        if r==0 or r==R-1: print('grp',r,'sv tail',np.round(s[-8:],4),'head',np.round(s[:3],2))
        w[r]=w0[r]@Vt[:Cn].T; W[r]=W0[r]@Vt[:Cn].T
    return w,W
def run(Cn,iters=40,inner=60,margin=1e-9,log=True):
    if Cn==C0: w,W=w0.copy(),W0.copy()
    else: w,W=trunc(Cn)
    w=torch.tensor(w,requires_grad=True); W=torch.tensor(W,requires_grad=True)
    lam=torch.zeros(3); mu=torch.tensor([1e6,1e6,1e2])  # e1sq,e2sq (scaled 1e4), gap
    def cons(r):
        return torch.stack([(r['e1']**2-(E1-margin)**2)*1e4,(r['e2sq']-(E2-margin)**2)*1e4,(GAPF+1e-9)-r['gap']])
    best=None
    for it in range(iters):
        opt=torch.optim.LBFGS([w,W],lr=1,max_iter=inner,history_size=30,line_search_fn='strong_wolfe',tolerance_grad=1e-12,tolerance_change=1e-14)
        def closure():
            opt.zero_grad(); r=m.metrics(w,W); g=cons(r)
            L=r['leff']+(mu/2*torch.clamp(g+lam/mu,min=0)**2).sum()
            L.backward(); return L
        opt.step(closure)
        with torch.no_grad():
            r=m.metrics(w,W); g=cons(r); lam=torch.clamp(lam+mu*g,min=0)
            viol=float(torch.clamp(g,min=0).max())
            if viol>1e-7: mu=mu*2
            if log and (it%5==0 or it==iters-1): print(f'C={Cn} it={it} leff={float(r["leff"]):.6f} e1={float(r["e1"]):.8f} e2={float(r["e2"]):.8f} gap={float(r["gap"]):.7f} Lam={float(r["Lam"]):.4f} viol={viol:.2e}',flush=True)
    return w.detach().numpy(),W.detach().numpy(),{k:float(v) for k,v in r.items()}
if __name__=='__main__':
    for Cn in [int(a) for a in sys.argv[1:]]:
        t=time.time(); w,W,r=run(Cn); print('DONE',Cn,r,round(time.time()-t),'s',flush=True)
        np.savez(f'/home/maik/QuantumAI/chem/refit_C{Cn}.npz',w=w,W=W)
