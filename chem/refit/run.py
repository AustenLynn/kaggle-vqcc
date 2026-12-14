"""Standalone driver for the refit cell published in goodpjw2008's notebook (Apache-2.0; original builder Syed Asad Ali).
usage: run.py SUBMISSION_DIR OUT_DIR [SCHEDULE] [OWL_ITERS]"""
import sys, os, shutil, time, numpy as np
ROOT = '/home/maik/QuantumAI'
sys.path.insert(0, f'{ROOT}/data/comp/verifiers'); sys.path.insert(0, f'{ROOT}/data/comp/kickmix')
os.chdir(f'{ROOT}/data/comp/verifiers')
SUB = sys.argv[1]; OUT = sys.argv[2]; WORK = '/nonexistent'; T0 = time.time()


def log(s): print(f'[{time.time() - T0:7.0f}s] {s}', flush=True)


src = open(f'{ROOT}/chem/refit/cell11.py').read().split('# Check: our model')[0]
if len(sys.argv) > 3: src = src.replace('SCHEDULE = [(1e-6, 300), (3e-7, 300), (1e-7, 600), (3e-8, 300)]', 'SCHEDULE = ' + sys.argv[3])
if len(sys.argv) > 4: src = src.replace('OWL_ITERS = 1000', 'OWL_ITERS = ' + sys.argv[4])
if os.environ.get('NOHOLD'): src = src.replace('HOLD_ZERO_EIGENVALUE = True', 'HOLD_ZERO_EIGENVALUE = False')
exec(src)


def save(xb, tag):
    mdl = Model(START); w_b, h_b = mdl.unpack(xb); out = dict(mdl.z); out['W'] = w_b.numpy().copy(); out['H2_I'] = h_b.numpy().copy()
    RD = f'{OUT}/{tag}/dfthcsos'; os.makedirs(RD, exist_ok=True)
    for k in range(15): shutil.copy(f'{SUB}/dfthcsos/angle_k_{k}.kmb', f'{RD}/angle_k_{k}.kmb')
    np.savez(f'{RD}/submission.npz', **out); log(f'saved {RD}')


MODEL = Model(START); f0 = MODEL.exact(MODEL.pack()); log(f'start exact lambda_eff {f0[0]:.12f} feas {f0[1]:.2e}')
(lam, xb), TR = refit(MODEL, SCHEDULE); log(f'after continuation best {lam:.12f}'); save(xb, 'cont')
if OWL_ITERS:
    (lam, xb), T2 = owl(MODEL, xb, OWL_ITERS); log(f'after OWL best {lam:.12f}'); save(xb, 'owl')
