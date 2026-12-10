"""Recover physical labels from the two original RSL scatter plots and compare them to the raw corpus."""
import argparse
import ast
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import tarfile

import numpy as np
from pypdf import PdfReader
import requests


base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
pmlr_url='https://raw.githubusercontent.com/mlresearch/v306/acc326bcb01ce154c084938f42db80259d168431/assets/dementyev26a/dementyev26a.pdf'
palette_commit='5cd38c3edcdf0792d0e6aded280a9b7a7de6146f'
palette_url=f'https://raw.githubusercontent.com/matplotlib/matplotlib/{palette_commit}/lib/matplotlib/_cm_listed.py'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def scatter(data):
    doc=PdfReader(io.BytesIO(data))
    assert doc.metadata.creator.startswith('Matplotlib v3.10.6') and len(doc.pages)==1
    page=doc.pages[0]
    ops=page.get_contents().operations
    points=[]
    colors=[]
    position=np.zeros(2)
    color=None
    for index,(args,op) in enumerate(ops):
        if op==b'rg':
            color=list(map(float,args))
        if op==b'Do' and args==['/P0']:
            translation,operator=ops[index-1]
            assert operator==b'cm' and list(map(float,translation[:4]))==[1.,0.,0.,1.]
            position+=np.asarray(translation[4:],dtype=float)
            points.append(position.copy())
            colors.append(color)
    assert len(points)==256 and page['/Resources']['/XObject']['/P0']['/Subtype']=='/Form'
    return page,ops,np.array(points),np.array(colors)


def colorbar(page,ops):
    index,=[i for i,(args,op) in enumerate(ops) if op==b'Do' and args==['/I1']]
    image=page['/Resources']['/XObject']['/I1']
    assert image['/ColorSpace']=='/DeviceRGB' and image['/BitsPerComponent']==8
    pixels=np.frombuffer(image.get_data(),dtype='uint8').reshape(image['/Height'],image['/Width'],3)
    transform,op=ops[index-1]
    assert op==b'cm'
    rows=float(transform[5])+float(transform[3])*(1-(np.arange(len(pixels))+.5)/len(pixels))
    ticks={}
    for args,op in ops[index+1:]:
        if op==b'm':
            tick_y=float(args[1])
        if op==b'TJ' and str(args[0][0]).isdigit():
            ticks[int(args[0][0])]=tick_y
    assert sorted(ticks)==list(range(0,351,50))
    scale=(ticks[350]-ticks[0])/350
    assert all(abs(ticks[0]+k*scale-y)<1e-5 for k,y in ticks.items())
    return pixels[:,image['/Width']//2,:],(rows-ticks[0])/scale,ticks


def main(acquire):
    palette=root/'docs/matplotlib-3.10.6-listed-colors.py'
    if not palette.exists() and acquire:
        response=requests.get(palette_url,timeout=(10,60))
        response.raise_for_status()
        pending=palette.with_suffix('.pending')
        pending.write_bytes(response.content)
        pending.replace(palette)
    source=palette.read_bytes()
    assert sha(source)=='ddad3698f5129ceb1792a445371286c08bc9080298e657b3054aea19c9659ef9'
    nodes=ast.parse(source).body
    listed,=[n.value for n in nodes if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name)
             and n.targets[0].id=='_twilight_data']
    lut=np.array(ast.literal_eval(listed))
    assert lut.shape==(510,3)
    archive=root/'docs/phasecoder-v2-source.tar.gz'
    with tarfile.open(archive) as tar:
        az_pdf=tar.extractfile('rsl_umap_azimuth.pdf').read()
        dist_pdf=tar.extractfile('rsl_umap_distance.pdf').read()
        tex=tar.extractfile('example_paper.tex').read()
    assert all(key.encode() in tex for key in ('rsl_umap_azimuth.pdf','rsl_umap_distance.pdf'))
    final=root/'docs/phasecoder-pmlr.pdf'
    if not final.is_file() and acquire:
        response=requests.get(pmlr_url,timeout=(10,90))
        response.raise_for_status()
        assert sha(response.content)=='8b40fc3dad005d053f78f32031bcbfe9c3d8e6b475c1ec9658b55e96db27084f'
        final.write_bytes(response.content)
    final_data=final.read_bytes()
    assert sha(final_data)=='8b40fc3dad005d053f78f32031bcbfe9c3d8e6b475c1ec9658b55e96db27084f'
    proceedings=PdfReader(io.BytesIO(final_data))
    drawing_hashes={}
    for page_number,name,source_pdf in ((22,'/Im5',az_pdf),(23,'/Im6',dist_pdf)):
        publisher=proceedings.pages[page_number-1]['/Resources']['/XObject'][name]
        author=PdfReader(io.BytesIO(source_pdf)).pages[0]
        assert publisher.get_data()==author.get_contents().get_data()
        a=author['/Resources']['/XObject']
        b=publisher['/Resources']['/XObject']
        assert a.keys()==b.keys() and all(a[key].get_data()==b[key].get_data() for key in a)
        drawing_hashes[str(page_number)]=dict(graphics_sha256=sha(publisher.get_data()),
                                              xobject_sha256={key:sha(b[key].get_data()) for key in b})
    page,ops,xy,colors=scatter(az_pdf)
    raster,raster_angles,ticks=colorbar(page,ops)
    support=np.arange(0,360,5)
    palette_colors=lut[np.minimum(len(lut)-1,(support/355*len(lut)).astype(int))]
    distance=np.abs(colors[:,None,:]-palette_colors[None,:,:]).max(2)
    assert ((distance<1e-9).sum(1)==1).all()
    directions=support[distance.argmin(1)]
    # Independently check the decoded angle at the matching row of the plotted colorbar.
    for angle,rgb in zip(directions,colors,strict=True):
        near=np.abs(raster_angles-angle)<2
        assert near.any() and np.abs(raster[near]-255*rgb).max(axis=1).min()<1
    _,ops2,dist_xy,dist_colors=scatter(dist_pdf)
    scale=(dist_xy[:,0].max()-dist_xy[:,0].min())/(xy[:,0].max()-xy[:,0].min())
    x_offset=(dist_xy[:,0]-scale*xy[:,0]).mean()
    residual=np.abs(dist_xy-np.column_stack((xy[:,0]*scale+x_offset,xy[:,1])))
    assert residual.max()<1e-4
    # Read the two swatches and the adjacent text inside the distance legend.
    legend={}
    for args,operator in ops2:
        if operator==b'rg':
            rgb=tuple(map(float,args))
        if operator==b'TJ' and str(args[0][0]) in ('100 cm','150 cm'):
            legend[rgb]=int(str(args[0][0]).split()[0])
    assert set(legend.values())=={100,150}
    ranges=[legend[tuple(rgb)] for rgb in dist_colors]
    labels=list(zip(ranges,map(int,directions),strict=True))
    raw_receipt=base/'evidence/inputs/phase-rsl-roster.json'
    coverage=json.loads(raw_receipt.read_bytes())
    test={(r['distance_cm'],r['angle_deg']) for r in coverage['recordings']}
    assert len(coverage['recordings'])==80 and len(test)==20
    db_path=root/'outputs/phase-rsl-dev-fractional/probabilities.sqlite3'
    n=coverage['dev_prefix']['checked_raw_members']
    with sqlite3.connect(db_path.as_uri()+'?mode=ro',uri=True) as db:
        members=db.execute('select member,azimuth,raw_sha from recordings order by rowid limit ?', (n,)).fetchall()
    assert len(members)==n and n==22749
    official_order_digest=sha(json.dumps([(name,digest,angle) for name,angle,digest in members],separators=(',',':')).encode())
    assert official_order_digest==coverage['dev_prefix']['ordered_member_hashes_sha256']
    raw_digest=hashlib.sha256()
    dev=set()
    for member,angle,digest in members:
        stem=Path(member).stem.split('_')
        assert int(stem[2])==angle
        raw_digest.update((member+' '+digest+'\n').encode())
        dev.add((int(stem[1]),angle))
    assert labels and set(labels)<=dev
    out=dict(paper=coverage['paper'],proceedings_pdf_url=pmlr_url,proceedings_pdf_sha256=sha(final_data),
             final_and_preprint_drawings=drawing_hashes,source_archive_sha256=sha(archive.read_bytes()),
             latex_sha256=sha(tex),azimuth_pdf_sha256=sha(az_pdf),distance_pdf_sha256=sha(dist_pdf),
             palette_source=palette_url,palette_sha256=sha(source),colorbar_ticks_y=ticks,
             maximum_rgb_residual=float(distance.min(1).max()),maximum_position_residual_points=float(residual.max()),
             same_2d_points=len(labels),figure_angles=sorted(set(map(int,directions))),
             five_degree_midpoints=int(np.sum(directions%10==5)),distance_counts=dict(Counter(ranges)),
             distance_azimuth_cells=len(set(labels)),official_test_cells=len(test),
             figure_points_outside_test_cells=sum(v not in test for v in labels),
             audited_dev_recordings=n,ordered_dev_receipt_sha256=official_order_digest,dev_member_hashes_sha256=raw_digest.hexdigest(),raw_roster_sha256=sha(raw_receipt.read_bytes()),
             figure_rows=[dict(distance_cm=d,azimuth_deg=a) for d,a in labels],
             scope='Appendix Figures 5 and 6 have physical labels and projected embeddings. No source filenames, speech mask, or Table 1 predictions are supplied by the plots.')
    output=base/'evidence/inputs/phase-rsl-published-embeddings.json'
    pending=output.with_suffix('.pending')
    pending.write_text(json.dumps(out,indent=2)+'\n')
    pending.replace(output)
    print(len(labels),len(out['figure_angles']),out['five_degree_midpoints'],out['distance_counts'],
          out['distance_azimuth_cells'],out['figure_points_outside_test_cells'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--acquire',action='store_true')
    main(parser.parse_args().acquire)
