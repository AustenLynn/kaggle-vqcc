import sys, numpy as np, math
from fractions import Fraction
from scipy.optimize import linprog
sys.path.insert(0,'/home/maik/QuantumAI/data/comp/verifiers')
import invsqrt.verify_submission_invsqrt as V
d=np.load('/home/maik/QuantumAI/inv/tags.npz'); G=int(d['G']); rot=[Fraction(s) for s in d['rot']]
bits=d['bits_1']; F=d['F_1'].astype(np.uint64); N=len(bits)
spec=V.ProblemSpecInvSqrt(width=22,max_x=N,beta=Fraction(1),precision_bits=24,shots_per_x=1,system_qubits=6540)
target,tol=V.reference_values(spec,np.arange(1,N+1,dtype=np.uint64))
B=np.stack([((bits>>np.uint64(G-g))&np.uint64(1)).astype(np.float64) for g in range(G)],axis=1)
thi=[int(round(r/2*(1<<64)))%(1<<64) for r in rot]; th=np.array(thi,dtype=np.uint64)
ph=(F<<np.uint64(61))
for g in range(G): ph=ph+((bits>>np.uint64(G-g))&np.uint64(1))*th[g]
err=(ph-target).view(np.int64).astype(np.float64); tolf=tol.astype(np.float64); slack=tolf-np.abs(err)
S=2.0**20; e=err/S; T=tolf/S; m0=slack.min()
def cost(n,m): return n*(0.56*math.log2(1/(math.pi*m/2**64/n))+5.3)/4
print('base: 33 rotations margin',m0/2**64,'rotation cost',round(cost(33,m0),3),'Toffoli-eq; firing rates',np.round(B.mean(0),2).tolist())
def solve(fixed):
    """fixed: dict g -> delta (units/S). returns achieved min margin (units)."""
    free=[g for g in range(G) if g not in fixed]; shift=sum(B[:,g]*v for g,v in fixed.items()); e2=e+shift
    act=set(np.argsort(T-np.abs(e2))[:6000].tolist())
    for it in range(12):
        idx=np.fromiter(act,dtype=np.int64); Bi=B[idx][:,free]; ei=e2[idx]; Ti=T[idx]; o=np.ones((len(idx),1))
        r=linprog(np.r_[np.zeros(len(free)),-1.0],A_ub=np.vstack([np.hstack([Bi,o]),np.hstack([-Bi,o])]),b_ub=np.concatenate([Ti-ei,Ti+ei]),bounds=[(-1e12,1e12)]*len(free)+[(None,None)],method='highs')
        if r.status!=0: return None
        dl=r.x[:-1]; t=r.x[-1]; full=T-np.abs(e2+B[:,free]@dl); viol=np.where(full<t-1e-7)[0]
        if len(viol)==0: return full.min()*S
        act.update(viol[np.argsort(full[viol])[:8000]].tolist())
        if len(act)>400000: return full.min()*S
    return full.min()*S
Q=1<<61
dist=[abs(((round(thi[g]/Q)*Q-thi[g]+(1<<63))%(1<<64))-(1<<63)) for g in range(G)]
order=sorted(range(G),key=lambda g:dist[g])[:6]
print('smallest rotations (turns):',[(g,dist[g]/2**64) for g in order],flush=True)
for g in order:
    tgt=round(thi[g]/Q)*Q; dv=((tgt-thi[g]+(1<<63))%(1<<64)-(1<<63))/S
    m=solve({g:dv}); kind='clifford' if (tgt//Q)%2==0 else 'T'
    if m is None or m<=0: print(f'drop g={g:2d} angle={float(rot[g])%2:.3e} half-turns -> infeasible (margin {None if m is None else m/2**64:.2e})',flush=True)
    else:
        c=cost(32,m)+(0.25 if kind=='T' else 0); print(f'drop g={g:2d} -> {kind}; margin {m/2**64:.3e} turns; rotation cost {c:.3f} vs {cost(33,m0):.3f} (delta {c-cost(33,m0):+.3f})',flush=True)
