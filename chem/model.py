import numpy as np, torch
from scipy.optimize import linear_sum_assignment
torch.set_default_dtype(torch.float64)
class Model:
    def __init__(s,path):
        d=np.load(path); s.d=d
        for k in ('u','v1','K','G','h1','S'): setattr(s,k,torch.tensor(d[k]))
        s.c0=float(d['c0']); s.beta1=float(d['beta1']); s.eta=int(d['eta']); s.ecore=float(d['ecore']); s.Eup=float(d['Eup'])
        s.N=76; s.base=s.h1-0.5*s.eta*s.S+s.beta1*torch.eye(76)
    def metrics(s,w,W,idx=None,eps=0.0):
        """w (R,B,C), W (R,C); idx: (R,B) long indices of vectors used (default 0..R*B-1)."""
        R,B,C=w.shape
        if idx is None: idx=torch.arange(R*B).reshape(R,B)
        fl=idx.reshape(-1)
        K=s.K[fl][:,fl]; G=s.G[fl][:,fl]; u=s.u[fl]
        # full weight vectors: (R*C, R*B)
        Wf=torch.zeros(R,C,R,B); 
        for r in range(R): Wf[r,:,r,:]=w[r].T
        Wf=Wf.reshape(R*C,R*B)
        lin=((Wf@K)*Wf).sum(); Q=Wf@G@Wf.T
        e2sq=s.c0-2*lin+(Q*Q).sum()
        coef=(w*W[:,None,:]).sum(2).reshape(-1)
        h1p=s.base-(u.T*coef)@u
        h1p=0.5*(h1p+h1p.T)
        ev,evec=torch.linalg.eigh(h1p)
        ov=(s.v1@evec).abs().detach().numpy()
        qi,ii=linear_sum_assignment(-ov)
        lam=torch.empty(76); lam[torch.tensor(qi)]=ev[torch.tensor(ii)]
        rec=(s.v1.T*lam)@s.v1
        e1=torch.linalg.norm(rec-h1p)
        ab=(lambda x: torch.sqrt(x*x+eps*eps)) if eps>0 else torch.abs
        lh1=ab(ev).sum(); wB=W+w.sum(1)
        lh2=0.25*((ab(w).sum(1)+ab(wB))**2).sum()
        Lam=lh1+lh2
        Esos=s.ecore-s.eta*s.beta1-(lh1-ev.sum())-0.5*(W**2).sum()
        gap=s.Eup-Esos
        leff=torch.sqrt(gap*(2*Lam-gap))
        return dict(e1=e1,e2=torch.sqrt(torch.clamp(e2sq,min=1e-30)),e2sq=e2sq,Lam=Lam,gap=gap,leff=leff)
