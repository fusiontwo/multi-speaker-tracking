from collections import defaultdict
import csv as csvlib,subprocess
from study import *
dst=out(0)
def reader(path):
    with path.open() as f:return list(csvlib.DictReader(f))
profiles=defaultdict(lambda:defaultdict(list))
for r in reader(ROOT/'manifests/L/enrollment.csv'): profiles[r['meeting_id']][r['speaker']].append(r['text'])
system=json.loads((ROOT/'llm-only/configs/model.json').read_text())['system'];a_raw=[json.loads(s) for s in (SOURCES['Astra']/'details.jsonl').read_text().splitlines()]
q_raw=[json.loads(s) for s in (SOURCES['Qwen']/'details.jsonl').read_text().splitlines()]
threads=set();turns=set()
for item,a,q in zip(reader(ROOT/'manifests/L/evaluation.csv'),a_raw,q_raw,strict=True):
    m=item['meeting_id']; profile=dict(sorted(profiles[m].items()));body=json.dumps(dict(enrollment=profile,previous_utterances=json.loads(item['history']),current_utterance=item['text']),ensure_ascii=False)
    h=lambda x:hashlib.sha256(x.encode()).hexdigest()
    prompt='<|im_start|>system\n'+system+'<|im_end|>\n<|im_start|>user\n'+body+'<|im_end|>\n<|im_start|>assistant\n'
    assert a['content_sha256']==h(body) and a['reference_prompt_sha256']==q['prompt_sha256']==h(prompt)
    assert a['model']=='gpt-6.2-astra' and a['effort']=='max' and set(a['item_types'])<={'reasoning','agentMessage','userMessage'}
    assert a['response'].strip()==a['predicted_speaker'] and (a['predicted_speaker'] in profile)==(a['inference_status']=='ok')
    threads.add(a['thread_id']);turns.add(a['turn_id'])
assert len(threads)==len(turns)==len(a_raw)
check=subprocess.run([str(ROOT/'llm-only/.venv/bin/python'),str(ROOT/'llm-only/scripts/verify_prompts.py')],capture_output=True,text=True,check=True)
configs={m:json.loads((SOURCES[m]/'receipt.json').read_text()) for m in SOURCES}
configs['Qwen_GGUF']=json.loads((ROOT/'llm-only/comparison-30b/config.json').read_text())
configs['Astra_settings']=json.loads((SOURCES['Astra']/'settings.json').read_text())
dump(configs,dst/'provenance.json')
tot=pd.read_csv(dst/'independent_metrics.csv')
guides=tot[tot.group=='All'][['model','n','errors','SAE','DER','fixed_ID_time','cpWER']]
def table(df):
    s=['| '+' | '.join(df.columns)+' |','|'+'|'.join(['---']*len(df.columns))+'|']
    s+=['| '+' | '.join(f'{v:.2f}' if isinstance(v,float) else str(v) for v in r)+' |' for r in df.itertuples(index=False,name=None)];return '\n'.join(s)
report=f'''# 기존 baseline 독립 검증

{table(guides)}

47개 회의의 902개 키와 시작·종료·길이를 모델별 원본 CSV에서 대조했다. 원본 체크섬, 등록 및 평가 ID 분리, 각 회의의 마지막 등록 종료 시각, 모든 평가 발화의 직전 완료 발화 최대 10개를 검증했다. 해당 규칙은 동시 진행 중인 발화를 문맥에서 제외한다. 유효하지 않은 ID와 실행 실패는 고정 ID 오류로 집계한다. 다섯 모델의 상태별 수는 provenance.json의 원본 영수증에서 확인할 수 있다.

## 입력과 체크포인트

- Qwen 4B는 Qwen3-4B-Instruct-2507의 BF16 가중치, greedy 1 beam, 최대 8토큰이다. 원 실행은 CUDA에 층을 나누어 올리는 streaming 방식이다. 등록·문맥 전사에서 4B 토크나이저의 채팅 템플릿과 생성 토큰을 다시 구성했다. 902개 원 프롬프트 해시 및 생성 응답을 대조했다.
- Qwen 30B는 Qwen3-30B-A3B-Instruct-2507의 Q4_K_M GGUF, llama.cpp b12939, CPU greedy이다. 두 언어 입력의 원본은 등록 레이블별 예문, 최대 10개 무라벨 과거 전사, 현재 전사다. 모든 30B prompt SHA-256과 Astra 사용자 입력 SHA-256을 독립 재계산했다.
- Astra는 Codex app-server의 임시 독립 세션 902개, 모델 ID gpt-6.2-astra, max reasoning, 표준 속도로 실행됐다. 각 원응답과 turn/thread ID를 확인했다. 서버 가중치 스냅샷과 logprob는 제공되지 않는다. 별도 E03 재호출은 실제 사용 가능성을 확인하며 동일한 문자열 출력을 보장하지 않는다.
- Spatial은 16 kHz의 7채널에서 512표본 Hann, 256 hop, 300–3500 Hz PHAT, 21개 마이크 쌍, 1° azimuth grid를 사용한다. 등록 발화 방향의 원형 평균에 가장 가까운 등록 화자를 선택한다.
- Acoustic은 speechbrain/spkrec-ecapa-voxceleb revision 0f99f2d0ebe89ac095bcc5903c4dd8f72b367286에서 채널 0의 192차원 임베딩을 구한다. 각 등록 벡터를 정규화한 뒤 평균·재정규화하고 cosine이 가장 큰 등록 화자를 선택한다. 체크포인트의 원경로, revision, 실행 인자 및 SHA-256은 provenance.json과 runs/{RID}/environment에 기록했다.

## 지표 해석

Qwen의 언어 모호 그룹 547개와 전체 902개를 비교했다. 그룹별 화자 순열로 계산한 DER 변화는 −4.41%p [−8.39, −1.21], 회의 전체의 순열을 고정하면 +0.81%p [−2.76, 4.09]였다. 고정 등록 ID의 발화별 오류는 모호 그룹 69.29%, 나머지 60.85%로 차이가 +8.44%p [1.16, 14.69]였다. 95% 구간은 동일한 회의 재표집에서 계산했다. mapping_condition_decomposition.csv와 random_subset_remapping.csv에 정의별 차이와 표본 크기·길이를 맞춘 순열 재추정 민감도를 기록했다.

SAE는 회의 안에서 고정한 등록 문자 ID를 직접 채점한다. 익명 문자 배정은 등록과 평가 공통이며 추론 시 재매핑하지 않는다. 원래 DER 계산은 선택된 비중첩 정답 발화들의 합집합을 UEM으로 취급하고 collar를 적용하지 않는다. 모델은 발화마다 한 ID를 출력한다. 네 모델의 유효 출력이 모두 존재하여 Miss와 False Alarm은 0이다. 발화 없는 시간과 중첩 검출 성능은 이 설정에서 측정할 수 없다. DER은 회의와 subset별 화자 순열을 별도로 최적화한 뒤 시간 분자·분모를 합산한다. 전체 회의에서 고정한 최적 매핑을 각 subset에 적용한 결과를 fixed_map_DER로, 등록 ID를 고정한 시간 오류를 fixed_ID_time으로 함께 제공한다.

cpWER은 정답 단어 스트림을 예측 화자에 재배정한 뒤 독립 단어 최소편집비용 행렬과 전역 최소 화자 순열을 계산한다. ASR이 생성한 전사의 오류는 E12에서 별도 측정한다. 원 그림은 47개 회의를 복원추출한 10,000개 비율의 2.5·97.5 백분위수를 사용한다. 새 조건 차이는 동일한 회의 표본으로 양쪽을 동시에 계산했다. 시드 20261203을 사용했다.

## 누출과 범위

원 L 프롬프트는 발화·회의 ID와 경로를 포함하지 않는다. S와 V는 해당 회의의 공통 장치 경로와 구간을 읽는다. 장치 경로는 화자별 파일이 아니며 평가 레이블을 포함하지 않는다. 정답 이름을 포함할 수도 있는 자연 대화 내용은 원래의 언어 입력이다. 등록 화자별 예시는 시스템의 전제다. 공간 취약 그룹의 참 화자와 대표 방향 간격은 사후 진단용이며 E10 입력에서 제외했다. 녹음 간 동일 인물과 사전학습 중 데이터 노출은 이 검증만으로 배제할 수 없다.

모델별 subset 수치와 두 매핑의 차이는 independent_metrics.csv, 단위 기여량은 per_meeting.csv, 여섯 오류 쌍은 E07 pairwise.csv에 있다. 각 표의 원본 902개 항목은 보존했다.
'''
(dst/'baseline_audit_report.md').write_text(report)
dump(dict(status='COMPLETED',expected_samples=902,processed_samples=len(a_raw),failed_samples=0,verification_status='All three language prompts/receipts checked; scoring map, time support, model inputs and outputs documented',blocker='',next_action='Final immutable-file audit'),dst/'provenance_status.json')
