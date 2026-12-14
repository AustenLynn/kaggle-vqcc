"""Tag each non-Clifford/T rotation with a distinct power of two, simulate every x once per seed, and
recover which rotations fire (b_g) plus the fixed phase part F(x)."""
import sys, numpy as np, kickmix as km, time
from fractions import Fraction
sys.path.insert(0,'/home/maik/QuantumAI/data/comp/verifiers')
import invsqrt.verify_submission_invsqrt as V
src=sys.argv[1]; seeds=[int(s) for s in sys.argv[2:]]
lines=open(src).read().split('\n'); rot=[]; out=[]
for l in lines:
    if l.startswith('Z_POW'):
        p=l.split(); 
        if V.z_pow_class(Fraction(p[2]))=='rotation':
            g=len(rot); rot.append(p[2]); p[2]=format(Fraction(1,2**(3+g)),'f') if False else str(Fraction(1,2**(3+g)).numerator/Fraction(1,2**(3+g)).denominator) 
            p[2]=('%.40f'%(2.0**-(3+g))).rstrip('0'); l=' '.join(p)
    out.append(l)
open('/home/maik/QuantumAI/inv/tagged.kmx','w').write('\n'.join(out))
G=len(rot); print('rotations',G)
c=km.Circuit.from_file('/home/maik/QuantumAI/inv/tagged.kmx')
spec=V.ProblemSpecInvSqrt(width=22,max_x=3133452,beta=Fraction(1),precision_bits=24,shots_per_x=1,system_qubits=3*218*10)
x_reg,scratch=V.validate_registers(c,spec); W=spec.width; MAXX=spec.max_x; BS=4096
res={}
for seed in seeds:
    t=time.time(); sim=km.Simulator(batch_size=BS,debug_print=False,counting_operations=False,seed=seed)
    bits=np.zeros(MAXX,dtype=np.uint64); F=np.zeros(MAXX,dtype=np.uint8)
    for start in range(0,MAXX,BS):
        xs=(np.arange(start,start+BS,dtype=np.uint64)%np.uint64(MAXX))+np.uint64(1)
        sim.clear_for_shot(); sim.write_across_shots(x_reg,V.to_bits(xs,W)); sim.do(c)
        for i in range(BS):
            k=start+i
            if k>=MAXX: break
            ph=Fraction(sim.read_shot_phase(i))%2          # half turns
            u=int(ph*(1<<(3+G)))                            # exact integer
            assert Fraction(u,1<<(3+G))==ph
            bits[k]=u&((1<<(G+1))-1) ; F[k]=u>>(G+1)       # low G+1 bits: tags (bit G-g for gate g, bit G spare); F in quarter half-turns
    res[seed]=(bits,F); print('seed',seed,round(time.time()-t),'s',flush=True)
np.savez('/home/maik/QuantumAI/inv/tags.npz',rot=np.array(rot),G=G,**{f'bits_{s}':v[0] for s,v in res.items()},**{f'F_{s}':v[1] for s,v in res.items()})
s0=seeds[0]
for s in seeds[1:]: print('seed',s,'differs from',s0,'in bits:',int((res[s][0]!=res[s0][0]).sum()),'F:',int((res[s][1]!=res[s0][1]).sum()))
