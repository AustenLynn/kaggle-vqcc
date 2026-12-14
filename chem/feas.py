import sys, time, numpy as np, torch
sys.path.insert(0,'/home/maik/QuantumAI/chem')
from model import Model
from refit2 import pick_columns
m=Model('chem/pre_public.npz')
w=m.d['w'].copy(); W=m.d['W'].copy(); R,B,C=w.shape
def min_e2(w,W,iters=600):
    shp=w.shape; p_=torch.tensor(np.ascontiguousarray(w).reshape(-1),requires_grad=True); Wt=torch.tensor(W)
    opt=torch.optim.LBFGS([p_],lr=1,max_iter=iters,history_size=60,line_search_fn='strong_wolfe',tolerance_grad=1e-16,tolerance_change=1e-18)
    def cl():
        opt.zero_grad(); L=m.metrics(p_.view(shp),Wt)['e2sq']*1e4; L.backward(); return L
    opt.step(cl); w=p_.detach().view(shp); r=m.metrics(w,Wt); return w.numpy().copy(),{k:float(v) for k,v in r.items()}
t=time.time(); _,r=min_e2(w,W); print('C=45 min e2 (unconstrained):',r['e2'],'Lam',r['Lam'],round(time.time()-t),'s',flush=True)
alive=np.ones((R,C),bool)
for k in range(int(sys.argv[1])):
    cols=pick_columns(w,W,alive)
    for r_,c in enumerate(cols): alive[r_,c]=False
    wn=np.stack([w[r_][:,alive[r_]] for r_ in range(R)]); Wn=np.stack([W[r_][alive[r_]] for r_ in range(R)])
    t=time.time(); wo,r=min_e2(wn,Wn); print(f'C={C-k-1} min e2:',r['e2'],'Lam',r['Lam'],'e1',r['e1'],round(time.time()-t),'s',flush=True)
    # write back for next drop
    for r_ in range(R): w[r_][:,alive[r_]]=wo[r_]; w[r_][:,~alive[r_]]=0
