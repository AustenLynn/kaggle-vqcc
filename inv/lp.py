import sys, numpy as np, math, time
from fractions import Fraction
from scipy.optimize import linprog
sys.path.insert(0,'/home/maik/QuantumAI/data/comp/verifiers')
import invsqrt.verify_submission_invsqrt as V
d=np.load('/home/maik/QuantumAI/inv/tags.npz'); G=int(d['G']); rot=[Fraction(s) for s in d['rot']]
bits=d['bits_1']; F=d['F_1'].astype(np.uint64); N=len(bits)
spec=V.ProblemSpecInvSqrt(width=22,max_x=N,beta=Fraction(1),precision_bits=24,shots_per_x=1,system_qubits=6540)
target,tol=V.reference_values(spec,np.arange(1,N+1,dtype=np.uint64))
B=np.stack([((bits>>np.uint64(G-g))&np.uint64(1)).astype(np.float64) for g in range(G)],axis=1)   # N x G
th=np.array([int(round(r/2*(1<<64)))%(1<<64) for r in rot],dtype=np.uint64)
ph=(F<<np.uint64(61))
for g in range(G): ph=ph+((bits>>np.uint64(G-g))&np.uint64(1))*th[g]
err=(ph-target).view(np.int64).astype(np.float64); tolf=tol.astype(np.float64)
slack=tolf-np.abs(err); i=int(np.argmin(slack))
print('rotations',G,'| current min margin (2^-64 turn units):',slack.min(),'=',slack.min()/2**64,'turns at x=',i+1,'| worst ratio',(np.abs(err)/tolf).max(),'at x=',int(np.argmax(np.abs(err)/tolf))+1)
print('max possible margin (tightest tol):',tolf.min()/2**64,'turns')
# LP: maximise t s.t. |err + B d| <= tol - t ; scale units by S
S=2.0**20; e=err/S; T=tolf/S
act=np.argsort(slack)[:4000]; act=set(act.tolist()); delta=np.zeros(G); t=slack.min()/S
for it in range(40):
    idx=np.fromiter(act,dtype=np.int64); Bi=B[idx]; ei=e[idx]; Ti=T[idx]
    # vars: d (G), t ; minimise -t
    A=np.vstack([np.hstack([Bi,np.ones((len(idx),1))]),np.hstack([-Bi,np.ones((len(idx),1))])]); b=np.concatenate([Ti-ei,Ti+ei])
    r=linprog(np.r_[np.zeros(G),-1.0],A_ub=A,b_ub=b,bounds=[(-1e9,1e9)]*G+[(None,None)],method='highs')
    delta=r.x[:G]; t=r.x[G]
    full=T-np.abs(e+B@delta); viol=np.where(full<t-1e-7)[0]
    print(f'iter {it}: active {len(idx)} t={t*S/2**64:.4e} turns  true min={full.min()*S/2**64:.4e}  violators {len(viol)}',flush=True)
    if len(viol)==0: break
    add=viol[np.argsort(full[viol])[:6000]]; act.update(add.tolist())
gain=math.log2(max(full.min()*S,1)/slack.min())
print(f'margin ratio new/old = {full.min()*S/slack.min():.4f}  -> rotation cost change {-G*0.56*gain/4:+.3f} Toffoli-equivalents')
np.save('/home/maik/QuantumAI/inv/delta_units.npy',delta*S)
