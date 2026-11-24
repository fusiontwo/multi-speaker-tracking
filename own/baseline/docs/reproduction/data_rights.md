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

LibriReplay-DOA의 배포 카드는 용도를 peer review로 명시한다. 받은 파일 1,315개의 무결성 기록과 고정 리비전을 남겼다. TEIDAN 논문은 동의 범위가 제한적이며 공개 방식을 향후 정하겠다고 밝힌다. PATSE는 영어 그룹 01–05를 사용했다. TEIDAN 표 2에서 이 그룹에 속하는 파일은 3개 주제씩 15개로, 합계 2시간 44분 22초다. 현재 공개 데모 한 구간에는 이 배열 원음과 대응하는 전체 전사·화자 주석이 없다. [후보 15개와 발화 단위 수](../../results/audit_16/confirm_20261125/patse_teidan_roster.json) [LibriReplay 카드](https://huggingface.co/datasets/real-recordings/LibriReplay-DOA/blob/3dbff9bef0a6b5466c050e79d661334c1a112ca7/README.md) · [TEIDAN 논문](https://arxiv.org/abs/2609.00802) · [저자 공개물 조사](../../results/audit_16/web/final_release_search.json)

ArrayDPS의 공식 SMS-WSJ 용 시험셋에는 1992년 WSJ0 `si_et_20`의 333개 Sennheiser 발화가 들어간다. LDC의 Sennheiser 판도 이 시험 자료를 제공하며, 원 문서는 시험용 CD 11-13.1, 11-14.1, 11-15.1을 지정한다. LDC의 다운로드에는 사용계약과 접근 권한이 필요하다. 공개 데모에서는 패딩된 무향 10개만 복원했다. [LDC 1992 평가 문서](https://catalog.ldc.upenn.edu/docs/LDC93S6B/csrnov92.html) · [LDC Sennheiser 배포](https://catalog.ldc.upenn.edu/LDC93S6B) · [저자 데모에서 직접 받은 파일](../../results/audit_16/web/array_anechoic.json)

MCA 공식 NOTSOFAR 1,000시간 팩에서는 서로 다른 split의 첫 원본 샤드를 받았다. train은 5,191,710,720바이트, 57개 녹음, 0.822시간이며 val은 4,425,123,840바이트, 46개 녹음, 0.694시간이다. 해당 팩만으로는 논문이 추가로 합성한 약 700시간의 근접 마이크 학습 음원을 확보할 수 없다. 평가에서는 Microsoft의 `240629.1_eval_small_with_GT` 원 목록과 실제 1,120채널, 80개 정답 전사를 대조했다. [학습 원본](../../results/audit_16/web/mca_training_shard.json) · [검증 원본](../../results/audit_16/web/mca_validation_shard.json) · [평가 원본](../../results/audit_16/mca_roster/roster_complete.json)

Beyond DER의 VoxConverse는 저자 배포처에서 dev 216개와 test 232개를 다시 받아 공개 MD5를 검증했다. v0.3 원 RTTM의 고정 리비전과 마이크별 해시, 학습·검증·시험 분할도 보존했다. AliMeeting은 OpenSLR 119가 배포한 CC BY-SA 4.0 자료로, `Eval_Ali`의 8개 회의와 `Test_Ali`의 20개 회의가 구분된다. [VoxConverse 원 배포](https://mm.kaist.ac.kr/datasets/voxconverse/) · [실제 받은 파일](../../results/audit_16/web/beyond_voxconverse.json) · [AliMeeting 원 배포](https://www.openslr.org/119/)

MagicData-RAMC의 원 배포는 OpenSLR 123의 15,470,673,657바이트 압축 파일이며 CC BY-NC-ND 4.0을 명시한다. 두 공식 미러에서 같은 크기, ETag와 gzip 헤더를 확인했다. 취득기는 각 구간의 SHA-256을 확인해 중단한 다운로드를 재개하고, 완료 시 gzip CRC와 압축 파일 전체 SHA-256을 기록한다. NVIDIA 모델 카드는 AliMeeting Near를 같은 회의의 헤드셋 마이크를 섞은 조건으로 명시한다. 20개 회의 전체를 60개 원 트랙에서 동일 이득으로 섞고 짧은 끝을 0으로 채웠다. 공개 문서에서 이득과 끝 처리의 저자 구현은 확인되지 않았다. [MagicData 원본](https://www.openslr.org/123/) · [NVIDIA 모델 카드](https://huggingface.co/nvidia/Nemotron-3-Diarization/blob/ecafaca4af16315355cf664e6d913b775e919963/README.md)

OpenSLR의 ELDA 미러에서 MagicData-RAMC 전체를 다시 받았다. 15,470,673,657바이트의 SHA-256은 `65d2ff24cc3cd1312d70a008387abea81fd24aa82ac52b18cd1f8630107dc3e5`이고 gzip CRC를 끝까지 확인했다. 원 아카이브에 함께 들어 있는 DataPartition 명단 세 개와 KeywordList 세 개도 보존했다. [전체 파일 목록과 검증 결과](../../results/audit_16/confirm_20261125/ramc_original_archive.json) · [배포처](https://www.openslr.org/123/)

MSDWild의 저자 Git 저장소와 공개 데이터 허브에서 `few.train`, `many.val`, `few.val` 주석의 동일성과 서로 다른 녹음 ID를 확인했다. 논문 시험에 쓰는 `few.val` 490개만 다운로드했다. 원음별 SHA-256과 출처 리비전은 로컬 영수증에 기록했다. [저자 저장소](https://github.com/X-LANCE/MSDWILD) · [데이터 배포](https://huggingface.co/datasets/taocode/MSDWild) · [파일 검증 결과](../../results/audit_16/confirm_20261125/diarizen_table_viii/msdwild_source.json)

DIHARD III 평가 원본 LDC2022S14는 약 33시간이다. 대회 주최측의 예전 평가 라이선스 배포는 종료됐으며, 이 워크스테이션에서 검증한 LDC 공개 샘플의 길이는 49.319초다. [LDC 평가 원본](https://catalog.ldc.upenn.edu/LDC2022S14) · [대회 FAQ](https://dihardchallenge.github.io/dihard3/faq.html) · [원 샘플 추론](../../results/audit_16/confirm_20261125/ls_2025_domains/score.json)

RAMC의 351개 원 녹음 중 시험 43개는 원 WAV, 학습·개발 308개는 원 int16 표본 해시가 같은 FLAC으로 보관했다. 360개 배포 메타데이터와 주석도 원 배포 바이트에 대조했다. 전송 압축본의 SHA-256을 다시 읽고 검증한 뒤 로컬 사본 15,470,673,657바이트를 정리했다. 원 압축본이 필요한 재추출용 명령을 보존했다. [보관된 711개 파일 해시](../../results/audit_16/confirm_20261125/ramc_retained_members.json) · [복원 명령](../../results/audit_16/confirm_20261125/ramc_transport_space.json)
