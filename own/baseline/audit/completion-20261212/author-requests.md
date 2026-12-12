## Ivan에게 보낼 후속 문의 초안

Thank you for confirming the NeMo revision and sending the two manifests. The outstanding public-input question is the headset mix for AliMeeting Near and NOTSOFAR-1 MHM. Could you share the per-meeting input track list and the preprocessing script or command, including the output audio format? If that script is unavailable, SHA-256 hashes of the prepared mono files keyed by meeting ID would let us check our existing inputs directly.

## PhaseCoder 저자에게 보낼 후속 문의 초안

We inventoried every WAV in Zenodo record 4925958. Its two distance directories contain 25,920 spoken recordings, including one stereo file, alongside 288 noise and pulse recordings. Could you share the Table 1 evaluation file list and frame scorer, including the selected LOCATA Task 2 IDs and the handling of speech-active frames with a no-source output? If available, a link to the original Small Orbax checkpoint would let us evaluate it with the same scorer.

## 기관 데이터 담당자에게 요청할 작업

LDC 기관 계정의 이용 가능 corpus 목록에서 LDC2022S14와 LDC2001S97를 조회하고, 권한이 있으면 승인된 접근 제어 저장소에 설치한 뒤 읽기 경로를 제공한다. DIHARD III Eval은 원음과 원본 RTTM, 배포 UEM을 포함한 배포 루트가 필요하다. CALLHOME은 Disc 8 중 저자 manifest의 250개 ID가 필요하다. 기관 계약이나 저장 경로는 이 저장소에서 확인할 수 없다. 접근권이 없으면 기관 관리자가 카탈로그에서 견적과 협약을 확인한 뒤 내부 구매 승인을 받는다. 조회 당시 두 제품 페이지는 유지보수 안내를 반환했다. [기관 계정 안내](https://catalog.ldc.upenn.edu/signup) · [DIHARD](https://catalog.ldc.upenn.edu/LDC2022S14) · [SRE2000](https://catalog.ldc.upenn.edu/LDC2001S97)

두 JSONL의 각 줄에 전체 요청 파일의 이름, 녹음 길이, 화자 수, 대응 RTTM이 있다. DIHARD는 259개 중 음원·RTTM 각각 258개가 더 필요하다. CALLHOME은 250개 원음이 필요하다. 두 저자 manifest에는 UEM 항목이 없어 저자 manifest 재생 시 offset과 duration으로 채점한다. 배포 UEM을 선택한 실험은 따로 표시해야 한다. CALLHOME iaab·iatf는 reference 끝점과 manifest 길이가 달라 원본 mono와 시간축 확인이 필요하다. [DIHARD 전체 명단](../ivan-20261212/manifests/dihard3_eval.json) · [CALLHOME 전체 명단](../ivan-20261212/manifests/callhome_part2_eval.json) · [누락 목록](../ivan-20261212/licensed/)

다음 명령은 own/baseline에서 실행한다. LDC_ROOT와 PRIVATE_RESULTS는 기관이 승인한 저장소를 가리키며 PRIVATE_RESULTS는 이미 존재하는 상위 디렉터리다. 실행기는 전체 ID·길이·참조를 검사한 뒤 네 latency와 등록된 화자 수·그룹별 지표를 채점한다. 제한 음원 평가의 실행 검증은 원본 입고 후에 가능하다.

```bash
rev=ca3f93a516ff172e32951928aea6f96a977a7600
src="$PWD/.artifacts/src/nemo-eval-$rev"
git -C .artifacts/src/nemotron worktree add --detach "$src" "$rev"  # 최초 1회
.artifacts/env/nemotron-official-cu13/bin/python local/by_model/nemotron/nemo_revision_deps.py "$src" "$rev"
local/by_model/nemotron/run_licensed_split.sh dihard3 "$LDC_ROOT/LDC2022S14" "$src" "$PRIVATE_RESULTS/dihard-full"
local/by_model/nemotron/run_licensed_split.sh callhome2 "$LDC_ROOT/LDC2001S97/disc8" "$src" "$PRIVATE_RESULTS/callhome-full"
```
