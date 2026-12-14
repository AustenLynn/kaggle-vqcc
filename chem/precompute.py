"""Precompute Gram data for weight refits at fixed angle words."""
import sys, time, numpy as np
V='/home/maik/QuantumAI/data/comp/verifiers'; sys.path.insert(0,V); sys.path.insert(0,V+'/../kickmix')
from dfthcsos.verify import load_inputs, evaluate_words
from dfthcsos.scoreinfra import dfthc_math as M
src=sys.argv[1]; out=sys.argv[2]
d=np.load(src); words=d['angle_words']; tree=d['tree_edges']; brot=int(sys.argv[3]) if len(sys.argv)>3 else 7
inp=load_inputs(src); ref=inp.ref
N=76; oei=np.asarray(ref['oei'],float); tei=np.asarray(ref['tei'],float); S=np.asarray(inp.S,float)
uall=M.reconstruct_u_vectors(words/(1<<(brot-1)),tree); v1=uall[:N]; u=uall[N:]
h1=oei-0.5*np.einsum('prrq->pq',tei)
Tt=tei.copy(); dg=np.arange(N)
Tt[:,:,dg,dg]+=0.5*S[:,:,None]; Tt[dg,dg,:,:]+=0.5*S[None,:,:]
Tt=Tt.reshape(N*N,N*N); c0=float((Tt*Tt).sum())
P=np.einsum('ap,aq->apq',u,u).reshape(len(u),N*N)
t=time.time(); K=(P@Tt)@P.T; print('K',time.time()-t)
G=(u@u.T)**2
np.savez(out,u=u,v1=v1,K=K,G=G,c0=c0,h1=h1,S=S,beta1=float(inp.beta_1),eta=int(ref['electrons']),ecore=float(ref['ecore']),Eup=float(inp.energy_upper),w=np.asarray(inp.w,float),W=np.asarray(inp.W,float),words=words,tree=tree)
print(evaluate_words(inp,words,tree,brot))
