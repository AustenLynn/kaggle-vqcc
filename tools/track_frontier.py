#!/usr/bin/env python3
"""Track the public frontier: pull top public notebook outputs, verify each new circuit with the
official verifiers, assemble the cheapest verified circuit per task, and optionally submit it.

Usage: .venv/bin/python tools/track_frontier.py [--top N] [--submit]
State (verified costs by sha256, last submitted portfolio) lives in data/frontier/state.json.
"""
import argparse, csv, hashlib, io, json, os, shutil, subprocess, sys, zipfile
from pathlib import Path
ROOT=Path('/home/maik/QuantumAI'); KG=str(ROOT/'.venv/bin/kaggle'); PY=str(ROOT/'.venv/bin/python')
COMP='google-verifiable-quantum-circuit-compilation'; FR=ROOT/'data/frontier'; VER=ROOT/'data/comp/verifiers'
STATE=FR/'state.json'; STORE=FR/'store'
REF={'invsqrt':2076774.233715282,'dfthcsos':3355599588.3155365}
def sh(cmd,**kw): return subprocess.run(cmd,capture_output=True,text=True,**kw)
def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<22),b''): h.update(b)
    return h.hexdigest()
def chem_sha(d):
    h=hashlib.sha256()
    for p in sorted(Path(d).iterdir(),key=lambda p:p.name): h.update(p.name.encode()); h.update(bytes.fromhex(sha(p)))
    return h.hexdigest()
def verify(task,path):
    env=dict(os.environ,PYTHONPATH=str(VER/'../kickmix'))
    script={'invsqrt':'invsqrt/verify_submission_invsqrt.py','dqi':'dqi/verify_submission_dqi.py','dfthcsos':'dfthcsos/verify.py'}[task]
    r=sh([PY,script,str(path)],cwd=VER,env=env); out=r.stdout
    try: j=json.loads(out[out.index('{'):out.rindex('}')+1])
    except Exception: return {'status':'ERROR','detail':(out+r.stderr)[-300:]}
    keep=('status','score','num_qubits','worst_error_over_tolerance','value_errors','phase_errors','repetition_factor','toffoli_count','lambda_eff')
    return {k:j[k] for k in keep if k in j}
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--top',type=int,default=6); ap.add_argument('--submit',action='store_true'); ap.add_argument('--skip-dqi',action='store_true',help='do not verify unseen dqi circuits (needs ~9.3 GB RAM)'); a=ap.parse_args()
    st=json.loads(STATE.read_text()) if STATE.exists() else {'parts':{},'kernels':{},'submitted':None}
    STORE.mkdir(parents=True,exist_ok=True)
    r=sh([KG,'kernels','list','--competition',COMP,'--sort-by','scoreDescending','--page-size',str(a.top),'--csv'])
    rows=list(csv.DictReader(io.StringIO(r.stdout)))
    for row in rows:
        ref=row['ref']; run=row.get('lastRunTime','')
        if st['kernels'].get(ref)==run: continue
        d=FR/'dl'/ref.replace('/','__'); shutil.rmtree(d,ignore_errors=True); d.mkdir(parents=True)
        sh([KG,'kernels','output',ref,'-p',str(d)])
        zips=[p for p in d.rglob('*.zip')]
        got=False
        for z in zips:
            try:
                with zipfile.ZipFile(z) as zf:
                    names=zf.namelist()
                    if not any(n.startswith('invsqrt.') for n in names): continue
                    ex=d/'x'; shutil.rmtree(ex,ignore_errors=True)
                    for n in names:
                        if n.startswith('/') or '..' in n: raise ValueError('unsafe path in zip')
                    zf.extractall(ex)
            except Exception as e: print('skip',ref,z.name,e); continue
            for task in ('invsqrt','dqi'):
                f=next((p for p in ex.glob(task+'.km*')),None)
                if not f: continue
                h=sha(f)
                if task=='dqi' and a.skip_dqi and h not in st['parts']:
                    print('unseen dqi',h[:8],'from',ref,'- not verified (skip-dqi)'); continue
                if h not in st['parts']:
                    dst=STORE/f'{task}_{h[:16]}{f.suffix}'; shutil.copy2(f,dst)
                    print('verify',task,h[:8],'from',ref,flush=True); res=verify(task,dst)
                    st['parts'][h]={'task':task,'path':str(dst),'src':ref,**res}; STATE.write_text(json.dumps(st,indent=1))
            cd=ex/'dfthcsos'
            if cd.is_dir():
                h=chem_sha(cd)
                if h not in st['parts']:
                    dst=STORE/f'dfthcsos_{h[:16]}'; shutil.rmtree(dst,ignore_errors=True); shutil.copytree(cd,dst)
                    print('verify dfthcsos',h[:8],'from',ref,flush=True); res=verify('dfthcsos',dst)
                    st['parts'][h]={'task':'dfthcsos','path':str(dst),'src':ref,**res}; STATE.write_text(json.dumps(st,indent=1))
            got=True; break
        shutil.rmtree(d,ignore_errors=True)
        st['kernels'][ref]=run; STATE.write_text(json.dumps(st,indent=1))
        if not got: print('no submission zip in',ref)
    best={}
    for h,p in st['parts'].items():
        if p.get('status')!='PASS': continue
        if p['task'] not in best or p['score']<st['parts'][best[p['task']]]['score']: best[p['task']]=h
    if len(best)<3: print('incomplete portfolio',best); return
    for t,h in best.items(): p=st['parts'][h]; print(f"best {t:9s} {h[:8]} cost={p['score']:.6f} src={p['src']}")
    combo=[best[t] for t in ('invsqrt','dqi','dfthcsos')]
    if st.get('submitted')==combo: print('portfolio unchanged since last submission'); return
    prod=lambda c: 1.0
    cost=1.0
    for h in combo: cost*=st['parts'][h]['score']
    prev=st.get('submitted_cost')
    print('new portfolio cost product',cost,'previous',prev)
    if prev and cost>=prev*(1-1e-11): print('not better than last submitted'); return
    z=FR/'submission.zip'
    with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as zf:
        for t,h in zip(('invsqrt','dqi'),combo[:2]):
            p=Path(st['parts'][h]['path']); zf.write(p,f'{t}{p.suffix}')
        for p in sorted(Path(st['parts'][combo[2]]['path']).iterdir()): zf.write(p,f'dfthcsos/{p.name}')
    print('wrote',z)
    if a.submit:
        msg='Best verified public circuits per task: '+', '.join(f"{t} {h[:8]} ({st['parts'][h]['src']})" for t,h in zip(('invsqrt','dqi','chem'),combo))
        r=sh([KG,'competitions','submit',COMP,'-f',str(z),'-m',msg[:480]]); print((r.stdout+r.stderr).strip().splitlines()[-1])
        if 'Successfully' in r.stdout: st['submitted']=combo; st['submitted_cost']=cost; STATE.write_text(json.dumps(st,indent=1))
    else: print('dry run: not submitted (use --submit)')
if __name__=='__main__': main()
