"""Validate changed presentation artifacts without rerunning unchanged audio studies.

The previous deep data validation stays separate and unmodified. This is a
format/hash/bounds check, never a certificate of human/agent visual inspection.
"""
import json
from pathlib import Path

from PIL import Image
import pymupdf

from evaluation.io import digest


def main():
    captions=json.loads(Path('results/figures/captions.json').read_text())
    figures=[]
    for png in sorted(Path('results/figures').glob('*.png')):
        name=png.stem
        with Image.open(png) as image:
            dpi=image.info.get('dpi',(0,0));pixels=image.size
        assert min(dpi)>=300,(name,dpi)
        pdf=png.with_suffix('.pdf');svg=png.with_suffix('.svg')
        with pymupdf.open(pdf) as doc:
            assert len(doc)==1 and not any(page.get_images() for page in doc),name
        assert '<image ' not in svg.read_text(),name
        caption=png.with_suffix('.caption.txt');table=Path('results/tables')/(name+'.csv')
        assert caption.read_text().strip()==captions[name] and table.stat().st_size>0,name
        figures.append(dict(name=name,pixels=pixels,dpi=dpi,
            hashes={str(p):digest(p) for p in [png,pdf,svg,caption,table]}))
    assert set(captions)=={row['name'] for row in figures}
    reports=[]
    for name in ['evaluation_report','research_observation_report']:
        path=Path('results/observations')/(name+'.pdf')
        with pymupdf.open(path) as doc:
            vector_pages=0
            for page in doc:
                if page.get_xobjects():vector_pages+=1
                assert not page.get_images(),(name,page.number+1,'raster figure in report')
                for block in page.get_text('dict')['blocks']:
                    if block['type']!=0:continue
                    for line in block['lines']:
                        for span in line['spans']:
                            assert page.rect.contains(pymupdf.Rect(span['bbox'])),(name,page.number+1)
            assert vector_pages>0,(name,'no embedded vector figures')
            reports.append(dict(name=name,pages=len(doc),pages_with_vector_artwork=vector_pages,sha256=digest(path)))
    result=dict(status='latest_presentation_format_hash_and_bounds_verified',figures=figures,reports=reports,
        earlier_deep_data_validation='results/logs/artifact_validation.json',
        earlier_deep_data_validation_sha256=digest('results/logs/artifact_validation.json'),
        scope='Latest figures/reports only. Earlier unchanged audio-study validation retained separately. New execution evidence requires completion_followup_validation.json. Visual inspection is separate.',
        validator_sha256=digest(__file__))
    Path('results/logs/presentation_validation.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(figures=len(figures),report_pages=sum(row['pages'] for row in reports),status=result['status'])))


if __name__=='__main__':main()
