"""Feasibility with continuous vectors: min error_2 over (u, w) for a given shape, initialised from the public table."""
import sys, time, numpy as np, torch
V='/home/maik/QuantumAI/data/comp/verifiers'; sys.path.insert(0,V); sys.path.insert(0,V+'/../kickmix')
from dfthcsos.verify import load_inputs
torch.set_default_dtype(torch.float64)
src='/home/maik/QuantumAI/data/public_out/goodpjw/sub/dfthcsos/submission.npz'
pre=np.load('/home/maik/QuantumAI/chem/pre_public.npz')
inp=load_inputs(src); ref=inp.ref; N=76
tei=np.asarray(ref['tei'],float); S=pre['S']; dg=np.arange(N)
Tt=tei.copy(); Tt[:,:,dg,dg]+=0.5*S[:,:,None]; Tt[dg,dg,:,:]+=0.5*S[None,:,:]
Tt=torch.tensor(Tt.reshape(N*N,N*N)); c0=float((Tt*Tt).sum()); del tei
u0=pre['u'].reshape(9,127,N); w0=pre['w']
def e2sq(u,w):
    un=u/u.norm(dim=2,keepdim=True)
    X=torch.einsum('rbp,rbq,rbc->rcpq',un,un,w).reshape(-1,N*N)
    return c0-2*((X@Tt)*X).sum()+((X@X.T)**2).sum()
def init(R,B,C):
    """R must be 9 or 18 here; pick vectors/columns from the public table."""
    us=[];ws=[]
    for r in range(9):
        imp=np.abs(w0[r]).sum(1); 
        if R==9:
            sel=np.sort(np.argsort(-imp)[:B]); groups=[sel]
        else:
            order=np.argsort(-imp); groups=[np.sort(order[0:2*B:2]),np.sort(order[1:2*B:2])]
        for sel in groups:
            ww=w0[r][sel]; U_,s,Vt=np.linalg.svd(ww,full_matrices=False)
            k=min(C,len(s)); wn=np.zeros((len(sel),C)); wn[:,:k]=ww@Vt[:k].T
            if C>k: wn[:,k:]=1e-3*np.random.default_rng(0).standard_normal((len(sel),C-k))
            us.append(u0[r][sel]); ws.append(wn)
    return np.stack(us),np.stack(ws)
def fit(R,B,C,iters,train_u=True):
    u,w=init(R,B,C); shp_u,shp_w=u.shape,w.shape
    pu=torch.tensor(u.reshape(-1),requires_grad=train_u); pw=torch.tensor(w.reshape(-1),requires_grad=True)
    params=[pw]+([pu] if train_u else [])
    t=time.time(); n=[0]
    opt=torch.optim.LBFGS(params,lr=1,max_iter=iters,history_size=40,line_search_fn='strong_wolfe',tolerance_grad=1e-16,tolerance_change=1e-18)
    def cl():
        opt.zero_grad(); L=e2sq(pu.view(shp_u),pw.view(shp_w))*1e4; L.backward(); n[0]+=1
        if n[0]%50==0: print(f'  ({R},{B},{C}) eval {n[0]} e2={float(L)**0.5/100:.5f} t={time.time()-t:.0f}s',flush=True)
        return L
    opt.step(cl)
    with torch.no_grad(): e=float(e2sq(pu.view(shp_u),pw.view(shp_w)))**0.5
    print(f'RESULT shape=({R},{B},{C}) train_u={train_u} min_e2={e:.5f} evals={n[0]} time={time.time()-t:.0f}s',flush=True)
    np.savez(f'/home/maik/QuantumAI/chem/cont_{R}_{B}_{C}.npz',u=pu.detach().view(shp_u).numpy(),w=pw.detach().view(shp_w).numpy())
for a in sys.argv[2:]:
    R,B,C=map(int,a.split(',')); fit(R,B,C,int(sys.argv[1]))
