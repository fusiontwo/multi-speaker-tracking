"""Do not call a mixed-source output leakage merely because its leading source matches the primary."""
import pandas as pd
from auxlib import *
def certification(d):
    d=d.copy();d['leading_owner_label']=d.label
    leak=(d.label=='LEAKAGE')&(d.plausible_reference_sources>1)
    auxiliary_runner=(d.aux_unique-d.aux_margin).clip(lower=0)
    ambiguous=leak&((d.aux_source_share<.85)|(auxiliary_runner>.08))
    d.loc[ambiguous,'label']='UNVERIFIABLE'
    d.loc[ambiguous,'reason']='same leading source with non-negligible competing reference evidence'
    return d

def main():
    p=OUT/'labels.csv';d=pd.read_csv(p)
    if 'leading_owner_label' in d:
        # Regenerate from the fresh extraction stage, or retain an already certified table.
        return
    d=certification(d)
    im=pd.read_csv(OUT/'image_witness.csv').set_index('id')
    d['image_witness']=d.id.map(im.image_label).fillna('UNVERIFIABLE')
    disagree=(d.image_witness!='UNVERIFIABLE')&d.label.isin(['DISTINCT','LEAKAGE'])&(d.image_witness!=d.label)
    d.loc[disagree,'label']='UNVERIFIABLE';d.loc[disagree,'reason']='independent room-image reconstruction contradicts ownership'
    d.to_csv(p,index=False)
if __name__=='__main__':main()
