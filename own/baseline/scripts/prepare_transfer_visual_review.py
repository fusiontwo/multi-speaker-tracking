"""Render changed report bodies; reuse only byte-identical previously reviewed bodies.

This prepares evidence but never certifies a visual inspection automatically.
"""
from pathlib import Path
import hashlib
import json
import argparse
import pymupdf
from PIL import Image, ImageDraw
from evaluation.io import digest


def render(page,body=False):
    clip=pymupdf.Rect(0,0,page.rect.width,page.rect.height-30) if body else None
    return page.get_pixmap(matrix=pymupdf.Matrix(1.2,1.2),clip=clip,alpha=False)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--previous',default='results/logs/before_transfer_and_nsd')
    parser.add_argument('--output',default='results/logs/transfer_report_visual_review')
    args=parser.parse_args()
    old=Path(args.previous)
    prior=json.loads((old/'latest_visual_review.json').read_text())
    out=Path(args.output);out.mkdir(exist_ok=True)
    result=[]
    for entry in prior['reports']:
        name=Path(entry['report']).name
        previous=old/name
        assert digest(previous)==entry['sha256']
        pdoc=pymupdf.open(previous);lookup={}
        for i,p in enumerate(pdoc):
            assert i+1 in entry['reviewed_pages']
            h=hashlib.sha256(render(p,True).samples).hexdigest()
            lookup.setdefault(h,[]).append(i+1)
        path=Path(entry['report']);doc=pymupdf.open(path)
        matches=[];changed=[];tiles=[];bounds=[];page_hashes=[];body_hashes=[]
        for i,page in enumerate(doc):
            for block in page.get_text('dict')['blocks']:
                if block['type']!=0:continue
                for line in block['lines']:
                    for span in line['spans']:
                        if not page.rect.contains(pymupdf.Rect(span['bbox'])):
                            bounds.append(dict(page=i+1,text=span['text'],bbox=span['bbox']))
            pix=render(page);page_hashes.append(hashlib.sha256(pix.samples).hexdigest())
            h=hashlib.sha256(render(page,True).samples).hexdigest();body_hashes.append(h)
            if h in lookup:matches.append(dict(page=i+1,previous_pages=lookup[h],body_sha256=h));continue
            changed.append(i+1)
            im=Image.frombytes('RGB',[pix.width,pix.height],pix.samples);im.thumbnail((670,960))
            tile=Image.new('RGB',(690,990),'#edf1f4');tile.paste(im,((690-im.width)//2,24))
            ImageDraw.Draw(tile).text((14,7),f'{path.stem} / page {i+1}',fill='#172b3a');tiles.append(tile)
        sheets=[]
        for offset in range(0,len(tiles),4):
            im=Image.new('RGB',(1380,1980),'white')
            for j,tile in enumerate(tiles[offset:offset+4]):im.paste(tile,((j%2)*690,(j//2)*990))
            target=out/f'{path.stem}_{offset//4:02d}.png';im.save(target);sheets.append(str(target))
        result.append(dict(report=str(path),sha256=digest(path),pages=len(doc),previous_report=str(previous),
            previous_sha256=digest(previous),newly_reviewed_pages=[],pending_pages=changed,
            pixel_identical_previously_reviewed_pages=[r['page'] for r in matches],body_matches=matches,
            reviewed_pages=[r['page'] for r in matches],visual_review_status='pending_explicit_inspection',
            contact_sheets=sheets,contact_sheet_sha256={p:digest(p) for p in sheets},out_of_page_text=bounds,
            page_render_sha256=page_hashes,body_render_sha256=body_hashes,
            comparison_scope='Exact 1.2x RGB render bytes; only final 30pt footer margin excluded. Changed page numbers are verified separately from body reuse.'))
    target=out/'comparison.json';target.write_text(json.dumps(result,indent=2))
    print(json.dumps([dict(report=r['report'],pages=r['pages'],pending=r['pending_pages'],reused=len(r['body_matches']),sheets=r['contact_sheets'],bounds=r['out_of_page_text']) for r in result],indent=2))
    assert all(not r['out_of_page_text'] for r in result)


if __name__=='__main__':main()
