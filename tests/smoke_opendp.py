"""Tiny fresh OpenDP 0.16 selection, using the same mechanism as production."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from reproduce import noisy_indices,score
v=np.array([[0.,20.,80.],[30.,0.,70.]])
t=np.array([[5.,80.,70.],[90.,7.,99.]])
ids=noisy_indices(v,0.01,16)
vals,indices,_=score(v,t,ids,1.)
assert ids.shape==(2,16) and np.array_equal(indices,[0,1])
# This is a smoke of the real random mechanism, not a specific expected draw.
assert vals['mean']==np.mean(t[np.arange(2)[:,None],ids])
print('PASS: 32 fresh OpenDP calls on two distinct validation vectors; indices read on matching test runs.')
