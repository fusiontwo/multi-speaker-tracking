"""Render every delivered report page for an explicit human/model visual review.

Rendering and bounds checks alone are not recorded as a completed visual review.
"""
from pathlib import Path
import hashlib
import json
import pymupdf
from PIL import Image, ImageDraw


def main():
    out=Path('results/logs/report_preview_extension');out.mkdir(exist_ok=True)
    inventory=[]
    for name in ('evaluation_report','research_observation_report'):
        path=Path('results/observations')/(name+'.pdf')
        doc=pymupdf.open(path);tiles=[];bounds=[]
        for i,page in enumerate(doc):
            for block in page.get_text('dict')['blocks']:
                if block['type']!=0:continue
                for line in block['lines']:
                    for span in line['spans']:
                        box=pymupdf.Rect(span['bbox'])
                        if not page.rect.contains(box):bounds.append(dict(page=i+1,text=span['text'],bbox=list(box)))
            pix=page.get_pixmap(matrix=pymupdf.Matrix(1.2,1.2),alpha=False)
            im=Image.frombytes('RGB',[pix.width,pix.height],pix.samples)
            im.thumbnail((550,780))
            tile=Image.new('RGB',(570,815),'#e8edf1');tile.paste(im,((570-im.width)//2,25))
            ImageDraw.Draw(tile).text((15,7),f'{name} / page {i+1}',fill='#172b3a');tiles.append(tile)
        sheets=[]
        for offset in range(0,len(tiles),4):
            sheet=Image.new('RGB',(1140,1630),'white')
            for j,tile in enumerate(tiles[offset:offset+4]):sheet.paste(tile,((j%2)*570,(j//2)*815))
            target=out/f'{name}_{offset//4:02d}.png';sheet.save(target);sheets.append(str(target))
        inventory.append(dict(report=str(path),pages=len(doc),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            contact_sheets=sheets,out_of_page_text=bounds,visual_review_status='pending_explicit_inspection'))
    (out/'inventory.json').write_text(json.dumps(inventory,indent=2))
    print(json.dumps(inventory,indent=2))
    assert all(not r['out_of_page_text'] for r in inventory)


if __name__=='__main__':main()
