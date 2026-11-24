# 원 자료와 사용 조건

재실행에는 코드·가중치·데이터의 배포처가 각각 필요하다. 녹음이나 가중치를 다시 받을 때에는 원 배포처의 라이선스, 고지, 인용 및 접근 조건을 적용한다. 아래 조건은 이번에 사용한 자산에 한정한다. 전체 코드 버전과 개별 파일의 검증 값은 [소스 목록](source_pins.json), [논문·모델 카드](papers.json), [가중치 원장](checkpoint_files.json)에 있다.

| 자료 | 확보와 적용 범위 |
|---|---|
| AMI Meeting Corpus | Edinburgh 원 SDM Array1-01 및 Mix-Headset, 기본 주석은 CC BY 4.0. 별도로 가공한 pyannote only_words, DiariZen RTTM, DiCoW EMMA, 저자 Lhotse 레이블은 행렬에 지정된 버전을 확보한다. [AMI 라이선스](https://groups.inf.ed.ac.uk/ami/corpus/license.shtml) · [원 오디오](https://groups.inf.ed.ac.uk/ami/download/) |
| Microsoft NOTSOFAR, NSF-QA | Microsoft 원음과 GT, Cornell/BUT-FIT NSF-QA 릴리스의 LICENSE.txt는 각각 CC BY 4.0이다. QA 참조 생성 이력과 2개 SDM 장치 대응은 NSF-QA 카드와 입력 명세를 따른다. [Microsoft LICENSE](https://huggingface.co/datasets/microsoft/NOTSOFAR/blob/main/LICENSE.txt) · [NSF-QA 고정 릴리스](https://huggingface.co/datasets/popcornell/NSF-QA/blob/3118bfb7f5e731a4a0131dc4a5db0b5814d19399/LICENSE.txt) |
| LibriCSS, LibriSpeech | LibriCSS는 Chen 외 저자들의 평가 저장소에서 원 replay를 받는다. LibriSpeech의 음원은 CC BY 4.0이다. 저장소 코드와 재녹음 데이터의 사용 범위는 별도로 본다. [LibriCSS 배포와 인용](https://github.com/chenzhuo1011/libri_css) · [LibriSpeech SLR12](https://www.openslr.org/12/) |
| AISHELL-4 | Beijing Shell Shell 배포 공식 test.tar.gz 및 TextGrid, SLR111 CC BY-SA 4.0. [OpenSLR 배포·인용](https://www.openslr.org/111/) |
| LOCATA | IEEE-AASP LOCATA release의 원음, array pose와 source position을 사용했다. Zenodo record의 database 라이선스는 ODC-By다. [Zenodo record](https://zenodo.org/records/3630471) |
| SMS-WSJ | SMS-WSJ 저자 generator, RIR와 metadata는 원 배포에서 받는다. 전체 train/dev/test 생성에는 LDC WSJ0 및 WSJ1 접근이 필요하다. 시험 전용으로는 WSJ0의 1992년 20k 평가 세트 SI_ET_20의 333개 원 발화와 시험 RIR가 필요하다. 공개 WSJ0-2mix ZIP을 실제 색인까지 읽었으나 포함된 SI_ET_05는 다른 세트다. [ZIP 검사](../../results/audit_16/web/community_wsj_zip.json) · [원 RIR](https://zenodo.org/records/3517889) · [SMS-WSJ](https://github.com/fgnt/sms_wsj) · [WSJ0 LDC93S6A](https://catalog.ldc.upenn.edu/LDC93S6A) · [WSJ1 LDC94S13A](https://catalog.ldc.upenn.edu/LDC94S13A) |
| 모델 자산 | Community-1 카드의 CC BY 4.0과 gated 접근 절차, DiariZen v1의 CC BY-NC 4.0, DiCoW turbo의 CC BY 4.0 등 해당 릴리스의 조건을 적용한다. 로컬 체크포인트 4개는 감사 워크스테이션의 학습 산출물이다. 별도 보관 파일과 출처·해시를 실행 설명서에 기재했다. [Community-1](https://huggingface.co/pyannote/speaker-diarization-community-1) · [DiariZen v1](../rebuild/dicow_diarizen_v1_weights.json) · [DiCoW](../rebuild/dicow_turbo_weights.json) · [로컬 네 가중치](../rebuild/preserved_models.json) |
| UMA-16 | 기존 물리 재생은 연구자의 로컬 녹음이다. 배포된 증거에는 집계, 자산의 검증 값 및 실행 정보가 있다. 실제 참가자 원 음성과 시간 정렬 전사는 데이터 제공자의 접근 조건에 따라 별도로 확보한다. [UMA-16 연구 조건](model_contracts.md) |
