"""Render the verified source and checkpoint catalog for the ten requested systems."""
import hashlib
import json
from pathlib import Path

base=Path(__file__).resolve().parents[1]
sources=json.loads((base/'locks/sources.json').read_text())
hub=json.loads((base/'locks/hub.json').read_text())
releases=json.loads((base/'evidence/releases.json').read_text())
papers={'community':None,'diarizen':'2506.18623v3','dicow':'2601.19194v1','nemotron':'2611.12246v1',
        'lseend':'2410.06670v2','moss':'2601.01554v7','spatex':'2611.03119v1','dixtral':'2606.18134v1',
        'phasecoder':'2601.21124v2','arraydps':'2505.05657v3'}
names=['pyannote Community-1','DiariZen','DiCoW v3.3 Turbo','NVIDIA Nemotron 3 Diarization','LS-EEND',
       'MOSS-Transcribe-Diarize 0.9B','SPATEX','Dixtral (QA)','PhaseCoder v1','ArrayDPS']
lines=['# 공식 구현과 가중치','',
       'Git 링크는 실제 실행에 사용한 커밋입니다. 논문이 학습 당시의 커밋을 기재하지 않은 경우 실행 커밋과 학습 커밋의 동일성은 미확인입니다. 전체 40자리 커밋은 [소스 목록](../locks/sources.json)에 있습니다.','',
       '| 모델 | 논문 또는 배포 근거 | 실행 코드 | 체크포인트 |','|---|---|---|---|']
for (key,paper),name in zip(papers.items(),names):
    e=sources[key];url=e['url'].removesuffix('.git')+'/tree/'+e['commit']
    source=f"[{e['commit'][:12]}]({url})"
    citation=f'[{paper}](https://arxiv.org/abs/{paper})' if paper else '[공식 성능표](https://huggingface.co/pyannote/speaker-diarization-community-1#benchmark)'
    if key in hub:
        item=hub[key];weight=f"[{item['id']} @ {item['revision'][:12]}](https://huggingface.co/{item['id']}/tree/{item['revision']})"
        if key=='diarizen':
            v2=hub['diarizen-v2']
            weight+=f" · [{v2['id']} @ {v2['revision'][:12]}](https://huggingface.co/{v2['id']}/tree/{v2['revision']})"
    elif key in ['phasecoder','spatex']:
        weight=f"[저장소에 포함된 가중치]({url}/checkpoints)"
    else:
        weight='[저자 배포 파일 및 검증값](../locks/direct.json)'
    lines.append(f'| {name} | {citation} | {source} | {weight} |')
lines+=['','Community-1 배포 카드는 구성 요소별 논문을 인용합니다. 2025년 9월 배포 성능표가 직접 비교 출처입니다. DiariZen은 WavLM-Large 80%, 16초 모델을 사용했고 화자 임베딩에는 검증한 WeSpeaker ResNet34-LM을 사용했습니다.','',
        '저자 저장소와 arXiv의 9개 논문 버전을 시각 기준으로 대조했습니다. [논문 제출 시각과 당시 공개 커밋](paper-versions.json) · [실제 추론 관련 소스의 Git blob 비교](inputs/paper-release-numerical-sources.json)','',
        'Hugging Face의 모델·보조 모델 배포본 8개에서 논문 제출 시점 또는 Community-1 성능표 발표 월의 리비전과 실행 리비전을 비교했습니다. 체크포인트, PLDA, 대용량 토크나이저 파일 18개의 SHA-256이 모두 일치했습니다. MOSS 모델 코드의 차이는 FlashAttention 지원을 나타내는 클래스 속성 한 줄입니다. 원음 실행에서는 공식 예제의 SDPA 설정을 지정했습니다. [리비전·파일 해시·코드 차이](inputs/hub-publication-weights.json)','',
        '## 체크포인트 SHA-256','','다중 파일 모델은 각 바이너리를 따로 검증했습니다. PhaseCoder는 OCDBT 디렉터리이므로 모든 조각의 해시는 [파일별 검증표](releases.json)에 보존했습니다. Google Drive와 Box 파일은 저자 URL에서 독립적으로 두 번 전송받아 SHA-256을 대조했습니다. 해당 배포처의 별도 SHA-256 공표값은 확인되지 않았습니다.','',
        '| 모델 | 파일 | SHA-256 |','|---|---|---|']
for x in releases:
    n=x['file']
    if n.endswith(('.bin','.safetensors','.nemo','.ckpt','.pt','.npz')) or (x['model']=='phasecoder' and n.startswith('checkpoints/')):
        lines.append('| '+x['model']+' | '+n+' | `'+x['sha256']+'` |')
(base/'evidence/CATALOG.md').write_text('\n'.join(lines)+'\n')
