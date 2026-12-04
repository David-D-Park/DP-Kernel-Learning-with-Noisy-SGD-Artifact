"""Test the actual work-copy evaluator with a case in which clipping flips the class."""
import ast, sys
from pathlib import Path
import numpy as np
import torch

source=Path(sys.argv[1]).read_text()
nodes=[n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name in {'physical_h_indices','testing'}]
scope=dict(torch=torch,np=np,DEVICE=torch.device('cpu'),EPS=1,TEST_SIZE=1,SAMPLE_SIZE=1,Y_LOWER_BOUND=0.,Y_UPPER_BOUND=1.)
exec(compile(ast.Module(body=nodes,type_ignores=[]),sys.argv[1],'exec'),scope)
for cls in (True,False):
    scope['IS_CLASSIFICATION']=cls
    # With clipping [2,3] would become [1,1] and predict class zero.
    weights=torch.tensor([2.,3.] if cls else [3.]).reshape(1,1,1,1,1,-1)
    labels=torch.tensor([[[0.,1.],[1.,0.]]] if cls else [[[1.],[0.]]])
    v,t=scope['testing'](weights,np.ones((3,1,1)),labels,{'H_flat_dims':(1,1,1,1),'offsets':[0,1]},'RFF')
    np.testing.assert_array_equal(v.item(),0.);np.testing.assert_array_equal(t.item(),1.)
print('PASS: raw argmax for classification, clamped regression, validation first/test last.')
