import sys, time, numpy as np, torch
sys.path.insert(0,'/home/maik/QuantumAI/chem')
from model import Model
m=Model('/home/maik/QuantumAI/chem/pre_public.npz')
E1=E2=0.02; GAPF=3.914898
def optimize(w,W,mask,iters=7,inner=150,margin=2e-9,tag='',mu0=1e1,eps=1e-7):
    w=torch.tensor(w,requires_grad=True); W=torch.tensor(W,requires_grad=True); mk=torch.tensor(mask)
    def cons(r): return torch.stack([(r['e1']**2-(E1-margin)**2)*1e4,(r['e2sq']-(E2-margin)**2)*1e4,((GAPF+2e-9)-r['gap'])*10])
    mu=mu0
    for it in range(iters):
        opt=torch.optim.LBFGS([w,W],lr=1,max_iter=inner,history_size=50,line_search_fn='strong_wolfe',tolerance_grad=1e-14,tolerance_change=1e-16)
        def closure():
            opt.zero_grad(); r=m.metrics(w*mk[:,None,:],W*mk,eps=eps); g=cons(r)
            L=r['leff']+mu*(torch.clamp(g,min=0)**2).sum(); L.backward(); return L
        opt.step(closure); mu*=10
    with torch.no_grad():
        r=m.metrics(w*mk[:,None,:],W*mk); g=cons(r); viol=float(torch.clamp(g,min=0).max())
    print(f'{tag} leff={float(r["leff"]):.5f} e1={float(r["e1"]):.7f} e2={float(r["e2"]):.7f} gap={float(r["gap"]):.6f} Lam={float(r["Lam"]):.3f} viol={viol:.1e}',flush=True)
    return w.detach().numpy(),W.detach().numpy(),{k:float(v) for k,v in r.items()},viol
def pick_columns(w,W,alive):
    R,B,C=w.shape; cols=[]
    for r in range(R):
        G=m.d['G'][r*B:(r+1)*B, r*B:(r+1)*B]; ev,U=np.linalg.eigh(G); Gh=(U*np.sqrt(np.clip(ev,1e-12,None)))@U.T
        idx=np.where(alive[r])[0]; A=Gh@w[r][:,idx]; _,s,Vt=np.linalg.svd(A,full_matrices=False)
        cols.append(idx[np.argmax(np.abs(Vt[-1]))])
    return cols
if __name__=='__main__':
    ndrop=int(sys.argv[1]); w=m.d['w'].copy(); W=m.d['W'].copy(); R,B,C=w.shape
    alive=np.ones((R,C),bool); t=time.time()
    for k in range(ndrop):
        cols=pick_columns(w,W,alive)
        for sfac in (0.7,0.4,0.15,0.0):
            mask=alive.astype(float)
            for r,c in enumerate(cols): mask[r,c]=sfac
            w,W,res,viol=optimize(w,W,mask,tag=f'drop{k+1} s={sfac}')
        for r,c in enumerate(cols): alive[r,c]=False; w[r,:,c]=0; W[r,c]=0
        w,W,res,viol=optimize(w,W,alive.astype(float),iters=20,tag=f'C={C-k-1} polish')
        Cn=C-k-1
        wn=np.stack([w[r][:,alive[r]] for r in range(R)]); Wn=np.stack([W[r][alive[r]] for r in range(R)])
        np.savez(f'/home/maik/QuantumAI/chem/refit2_C{Cn}.npz',w=wn,W=Wn)
        print('RESULT C',Cn,res,'viol',viol,round(time.time()-t),'s',flush=True)
