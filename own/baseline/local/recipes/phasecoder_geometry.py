"""Execute the release's actual geometry broadcast on labeled tokens before projection."""
import ast
import inspect
import json
import textwrap

import numpy as np
from phasecoder_jax import phasecoder_model

fn=ast.parse(textwrap.dedent(inspect.getsource(phasecoder_model.PhasecoderModel.__call__))).body[0]
assignments=[stmt for stmt in fn.body if isinstance(stmt,ast.Assign) and
             any(isinstance(t,ast.Name) and t.id=='mic_positional_embedding' for t in stmt.targets)]
assert len(assignments)==2
state=dict(jnp=np,mic_positional_embedding=np.arange(3)[None,:,None],num_mics=3,num_frames=2)
exec(compile(ast.Module(body=assignments,type_ignores=[]),'<official geometry broadcast>','exec'),state)
actual=state['mic_positional_embedding'].ravel()
expected=np.indices((2,3))[1].flatten()
print(json.dumps(dict(expected=expected.tolist(),actual=actual.tolist())))
np.testing.assert_array_equal(actual,expected)
