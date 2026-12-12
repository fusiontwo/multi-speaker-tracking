# 실행 및 검증 기록

현재 그림은 30B 언어 모델로 채점한다. 비교 실행별 프롬프트 해시, 원시 출력 상태와 파일 해시는 [30B 실험 검증 기록](../llm-only/comparison-30b/results/verification.json)에 있다. [그림 및 채점 독립 검산](../llm-only/comparison-30b/logs/verify-scores.log)은 원시 예측 3종에서 조건별 SAE, 오류 중복, DER·Miss 시간과 cpWER 단어 편집 수를 대조한다.

- 원본 파일은 지정 revision의 Git blob/LFS 해시와 비교했다. 237개 전사와 47개 회의의 대상 장치가 검증되었다. 원본 배열의 각 좌표, 메타데이터의 채널 순서, 실녹음 지연 잔차는 [배열 검증 기록](array_validation.md)에 있다.
- 등록 603개와 평가 902개는 서로 겹치지 않는다. 각 회의에서 모든 화자가 세 번씩 등록한 뒤에 평가가 시작된다. 검증기가 각 ID의 발화 시각·전사·화자를 원본 JSON에서 다시 읽고 이전 문맥과 익명 ID 매핑을 대조했다. [매니페스트 검증 로그](../evaluation/logs/validate.log)
- 세 모델은 시스템 패키지를 상속하지 않는 독립 가상환경을 사용한다. 각 모델에서 의존성 검사, 고정된 설치 패키지 조건, 단위 테스트, 실제 음성·텍스트 스모크 실행과 전체 추론을 검사했다. L은 패딩과 KV 캐시를 포함한 GPU 토큰 생성, S는 원형 각도와 평면파 부호·채널, V는 발화 경계와 cosine 분류를 테스트했다. [L 테스트](../llm-only/logs/tests.log) · [S 테스트](../spatial-only/logs/tests.log) · [V 테스트](../acoustic-only/logs/tests.log)
- S의 subset 산출용 등록과 전체 추론용 등록 결과가 일치하는지 검사한다. L의 모든 정상 생성에 대해 등록 전사·과거 텍스트·현재 텍스트만으로 프롬프트 해시와 토큰 디코딩을 다시 계산한다. 발화마다 V의 192차원 임베딩과 후보별 점수, S의 DOA 범위와 모든 후보 거리를 확인한다.
- 통합 평가 테스트는 누락·중복·시간 불일치가 있는 비교를 거부하고, 정답 ID와 출력이 같아도 실패 상태이면 오류로 집계하는지 확인한다. 발화 수가 다른 두 회의의 손계산 예시로 회의 bootstrap과 미측정 처리도 확인한다. [통계 및 실패 주입 테스트](../evaluation/logs/tests.log)
- 세 독립 채점 결과와 통합 SAE, 원본 예측 행·진단 행과 매니페스트의 순서·개수, 18개 그림 파일의 포맷 및 해시는 [최종 검증 JSON](verification.json)에 기록한다. L의 처리량 점검 기록은 별도 logs/engineering에 있으며 최종 그래프의 입력은 각 모델에서 전체 추론을 끝낸 predictions.csv다.
- 네 조건과 세 모델의 DER 구성 시간은 RTTM과 평가 구간(UEM)을 입력한 NIST md-eval-22 결과와 대조했다. cpWER는 420개 회의·조건·모델 조합에서 별도의 단어 편집 거리 구현과 화자 순열 전수 비교로 분자·분모를 확인했다. [대조 기록](../evaluation/logs/oracle_metrics_crosscheck.log)
