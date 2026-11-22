"""Refresh bounded public release checks and local hard requirements.

Search absence is not proof of nonexistence. This audit never downloads guessed
weights, changes a model, reads a secret value, or changes completion statuses.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import argparse
import json
import os
from pathlib import Path
import shutil
import urllib.parse
import urllib.request

from evaluation.io import digest


URLS = {
    'phasecoder_commits':'https://api.github.com/repos/google-deepmind/phasecoder/commits?per_page=10',
    'phasecoder_issues':'https://api.github.com/repos/google-deepmind/phasecoder/issues?state=all&per_page=100',
    'nbss_releases':'https://api.github.com/repos/Audio-WestlakeU/NBSS/releases',
    'nbss_weight_issue':'https://api.github.com/repos/Audio-WestlakeU/NBSS/issues/43/comments',
    'dcf_releases':'https://api.github.com/repos/rywang99/DCF-DS/releases',
    'dcf_public_weights':'https://huggingface.co/api/models/ruoyu/DCF-DS/tree/main',
    'patse_demo_tree':'https://api.github.com/repos/exp-demos/PATSE-audio-demo/git/trees/main?recursive=1',
    'beyond_der_search':'https://api.github.com/search/repositories?q='+urllib.parse.quote('"Beyond DER"'),
    'mca_search':'https://api.github.com/search/repositories?q='+urllib.parse.quote('"MCA-DCF-DS"'),
    'patse_search':'https://huggingface.co/api/models?search=PATSE&limit=30',
    'spatialnet_search':'https://huggingface.co/api/models?search=SpatialNet&limit=30',
    'raise_author':'https://www.yueqianlin.com/',
    'arraydps_readme':'https://raw.githubusercontent.com/ArrayDPS/ArrayDPS/main/README.md',
    'sms_wsj_readme':'https://raw.githubusercontent.com/fgnt/sms_wsj/master/README.md',
}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);a=parser.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    def fetch(item):
        name,url=item
        try:
            request=urllib.request.Request(url,headers={'User-Agent':'multi-speaker-reproduction-audit','Accept':'application/json,text/plain,*/*'})
            with urllib.request.urlopen(request,timeout=30) as response:
                data=response.read(4*1024**2+1);status=response.status
            if len(data)>4*1024**2:raise ValueError('Audit response exceeds bounded metadata size')
            path=out/(name+'.response');path.write_bytes(data)
            return dict(name=name,url=url,status=status,bytes=len(data),path=str(path),sha256=digest(path))
        except Exception as error:
            return dict(name=name,url=url,status=getattr(error,'code',None),error_type=type(error).__name__,
                        conclusion='Unresolved retrieval; not evidence that no release exists')
    with ThreadPoolExecutor(max_workers=4) as pool:
        checks=list(pool.map(fetch,URLS.items()))
    asset_config=json.loads(Path('baselines/spatialnet/assets.required.json').read_text())
    from scripts.configure_openai import KEY_PATH
    resource=dict(free_disk_bytes=shutil.disk_usage('.').free,
        free_tmpfs_bytes=shutil.disk_usage('/dev/shm').free,
        router_env_credential_present=bool(os.environ.get('OPENAI_API_KEY')),
        router_private_credential_file_present=KEY_PATH.is_file(),
        spatialnet_asset_paths=asset_config,
        spatialnet_assets_verified={k:bool(v and Path(v).exists()) for k,v in asset_config.items()})
    result=dict(created_utc=datetime.now(timezone.utc).isoformat(),checks=checks,local_requirements=resource,
        scope='Bounded current public-source and local-path audit; does not establish exhaustive nonexistence or completed reproduction',
        full_seven_baseline_completion=False,script_sha256=digest(__file__),
        paper_text_hashes={str(p):digest(p) for p in Path('docs/papers').glob('*.txt')
            if p.stem in ['patse','mca_dcf_ds','beyond_der','phasecoder','raise','arraydps','spatialnet']})
    (out/'audit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
