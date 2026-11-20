"""Export available NXT word times without fabricating missing timestamps."""
import json,re,xml.etree.ElementTree as ET,zipfile
from pathlib import Path
R=Path(__file__).resolve().parents[1];B=R.parents[1];D=B/'datasets/longform_10speaker'
meta=json.loads((D/'conversation_metadata.json').read_text());start,end=meta['source_start'],meta['source_end'];mid=meta['meeting'];out=[]
with zipfile.ZipFile(B.parent/'ICSI/annotations/ICSI_core_NXT.zip') as z:
    for name in z.namelist():
        if not name.startswith(f'ICSI/Segments/{mid}.') or not name.endswith('.xml'):continue
        segroot=ET.fromstring(z.read(name));wordname=name.replace('/Segments/','/Words/').replace('.segs.xml','.words.xml')
        nodes=list(ET.fromstring(z.read(wordname)));ids={n.get('{http://nite.sourceforge.net/}id'):i for i,n in enumerate(nodes)}
        assigned={}
        for seg in segroot:
            for child in seg:
                refs=re.findall(r'id\(([^)]+)\)',child.get('href',''))
                if not refs:continue
                for i in range(ids[refs[0]],ids[refs[-1]]+1):assigned[i]=seg
        for i,node in enumerate(nodes):
            if node.tag!='w' or not re.search('[A-Za-z0-9]',node.text or ''):continue
            seg=assigned.get(i)
            if seg is None:continue
            sa=float(seg.get('starttime'));sb=float(seg.get('endtime'))
            if sb<=start or sa>=end:continue
            a=float(node.get('starttime')) if node.get('starttime') else None
            b=float(node.get('endtime')) if node.get('endtime') else None
            if a is not None and b is not None and (b<=start or a>=end):continue
            out.append(dict(speaker=seg.get('participant'),word=node.text,source_word_id=node.get('{http://nite.sourceforge.net/}id'),
                start=None if a is None else a-start,end=None if b is None else b-start,segment_start=sa-start,segment_end=sb-start,
                timing_complete=a is not None and b is not None,source_file=wordname,timing_provenance=seg.get('timing-provenance')))
(D/'word_reference.json').write_text(json.dumps(out,indent=2))
meta['word_reference_file']='word_reference.json';meta['word_reference_count']=len(out);meta['word_reference_complete_times']=sum(x['timing_complete'] for x in out)
meta['reference_type']='human MRT segment transcripts plus NXT words with explicit missing timestamps; MRT remains primary scorer reference'
(D/'conversation_metadata.json').write_text(json.dumps(meta,indent=2))
mapping={m['speaker_id']:m for m in json.loads((D/'speaker_mapping.json').read_text())}
for name in ['utterance_timeline.json','conversation_transcript.json']:
    refs=json.loads((D/name).read_text())
    for u in refs:u['original_audio_path']=mapping[u['speaker']]['original_audio_path'];u['clean_isolated_reference']=False
    (D/name).write_text(json.dumps(refs,indent=2))
print('WORDS',len(out),'timed',meta['word_reference_complete_times'])
