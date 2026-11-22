"""Compare prior reviewed pages and render every changed page for inspection."""
import hashlib
import json
import argparse
from pathlib import Path
import pymupdf
from PIL import Image, ImageDraw
from evaluation.io import digest


def page_image(page, scale=1.3):
    pix=page.get_pixmap(matrix=pymupdf.Matrix(scale,scale),clip=pymupdf.Rect(0,0,595,805),alpha=False)
    return Image.frombytes('RGB',[pix.width,pix.height],pix.samples)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',default='results/logs/original_asr_visual_review')
    parser.add_argument('--previous',default='results/logs/before_original_asr_followup')
    args=parser.parse_args()
    out=Path(args.output);out.mkdir(exist_ok=False)
    previous=Path(args.previous)
    ledger=json.loads((previous/'latest_visual_review.json').read_text())
    previous_format_path=previous/'presentation_validation.json'
    old_final=json.loads((previous/'final_delivery_verification.json').read_text())
    assert old_final['latest_presentation_validation_sha256']==digest(previous_format_path)
    old_format={r['name']:r for r in json.loads(previous_format_path.read_text())['figures']}
    reports=[]
    for name in ['evaluation_report','research_observation_report']:
        old_path=previous/(name+'.pdf');new_path=Path('results/observations')/(name+'.pdf')
        old=pymupdf.open(old_path);new=pymupdf.open(new_path)
        prior=next(r for r in ledger['reports'] if Path(r['report']).stem==name)
        assert digest(old_path)==prior['sha256']
        old_hashes={hashlib.sha256(page_image(p).tobytes()).hexdigest():i+1 for i,p in enumerate(old)}
        same=[];changed=[];sheets=[]
        for i,page in enumerate(new):
            im=page_image(page);h=hashlib.sha256(im.tobytes()).hexdigest()
            footer=page.get_text(clip=pymupdf.Rect(0,805,595,842)).strip()
            assert footer.splitlines()[-1]==str(i+1),(name,i+1,footer)
            if h in old_hashes:
                assert old_hashes[h] in prior['reviewed_pages']
                same.append(dict(page=i+1,previous_page=old_hashes[h],body_pixels_sha256=h))
            else:
                path=out/f'{name}_page_{i+1:03d}.png'
                # Full page retained, including checked footer.
                pix=page.get_pixmap(matrix=pymupdf.Matrix(1.3,1.3),alpha=False)
                full=Image.frombytes('RGB',[pix.width,pix.height],pix.samples);full.save(path)
                changed.append(dict(page=i+1,image=str(path),sha256=digest(path)))
        for offset in range(0,len(changed),2):
            pair=changed[offset:offset+2];sheet=Image.new('RGB',(1588,1125),'#e8edf1')
            draw=ImageDraw.Draw(sheet)
            for j,item in enumerate(pair):
                im=Image.open(item['image']);im.thumbnail((774,1095))
                sheet.paste(im,(j*794+10,25));draw.text((j*794+12,7),f'{name} / page {item["page"]}',fill='#172b3a')
            path=out/f'{name}_sheet_{offset//2:02d}.png';sheet.save(path);sheets.append(str(path))
        reports.append(dict(report=str(new_path),sha256=digest(new_path),pages=len(new),
            previous_report=str(old_path),previous_sha256=digest(old_path),
            pixel_identical_previously_reviewed_pages=same,pending_pages=[r['page'] for r in changed],
            changed_pages=changed,contact_sheet_sha256={p:digest(p) for p in sheets},
            visual_review_status='pending_explicit_inspection'))
    previous_figures={r['name']:r for r in ledger['figures']};figures=[]
    for png in sorted(Path('results/figures').glob('*.png')):
        pdf=png.with_suffix('.pdf');prior=previous_figures.get(png.stem)
        if prior and 'png_sha256' not in prior:
            prior=dict(prior,png_sha256=old_format[png.stem]['hashes'][str(png)],
                PNG_hash_authority='Previously verified archived presentation manifest; historical visual ledger records PDF hash')
        if prior and digest(pdf)==prior['pdf_sha256'] and digest(png)==prior['png_sha256']:
            figures.append(prior)
        else:
            figures.append(dict(name=png.stem,pdf_sha256=digest(pdf),png_sha256=digest(png),
                actual_visual_inspection=False,notes='New figure pending actual inspection'))
    plan=dict(reports=reports,figures=figures,previous_ledger_sha256=digest(previous/'latest_visual_review.json'),
        generator_sha256=digest(__file__))
    (out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    print(json.dumps(dict(report_changed_pages={Path(r['report']).stem:r['pending_pages'] for r in reports},
        new_figures=[r['name'] for r in figures if not r.get('actual_visual_inspection',r.get('reviewed',False))]),indent=2))


if __name__=='__main__':main()
