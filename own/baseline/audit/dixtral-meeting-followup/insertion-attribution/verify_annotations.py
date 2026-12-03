from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
import zipfile
out=Path(__file__).resolve().parent
spec=spec_from_file_location('uma_held_scores',out/'uma/score.py')
analysis=module_from_spec(spec)
spec.loader.exec_module(analysis)
root=out.parents[2].parents[1]/'ICSI/annotations'
with zipfile.ZipFile(root/'ICSI_core_NXT.zip') as z:
    ref,notes,keys=analysis.annotation(z,'ICSI',180,196,'midpoint')
    for key,start,end in [('contained',180,196),('intersects',180,196),('midpoint',196,212)]:
        analysis.annotation(z,'ICSI',start,end,key)
with zipfile.ZipFile(root/'ICSI_plus_NXT.zip') as z:
    assert keys==analysis.annotation(z,'ICSIplus',180,196,'midpoint')[2]
print('Annotation mapping verified on two releases, selected words',len(keys))
