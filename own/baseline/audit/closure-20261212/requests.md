## Ivan에게 보낼 기존 문의의 보완본

Thank you for the manifests and the headset-mix recollection. For AliMeeting Near and NOTSOFAR-1 MHM, could you share the track IDs per meeting and the command that produced the mono files, including channel order, gains, resampling and output PCM format? A preparation script or one worked example plus the per-meeting track list would help. If you already have them, prepared-file hashes would also work for direct comparisons.

We reproduced the public DERs. For AliMeeting Near at 30.4 s and NOTSOFAR MHM at 0.64 s and SC at 30.4/1.04/0.32 s, would you have the reference and predicted speaker counts by recording, or the corresponding saved RTTMs? Our counts match the pinned NeMo logs. The reference/prediction pairs would identify which recordings differ from yours.

## PhaseCoder 저자에게 보낼 기존 요청의 보완본

Could you point us to the recording lists and scorer used for the encoder tables? For RSL, we need the Dev list in relation to the 26,199 training entries and the public release, including the rule for the stereo item. For Test, the 250 ms speech mask, treatment of no-source and averaging rule would resolve the denominator.

For LOCATA, the Task 1/2/3 recording IDs, channel selection, dominant-source/overlap rule and split weights would help. For Task 3, could you include the tracker sample time or interpolation rule, array pose transform, and activity mask? A scorer and its input manifests would cover these questions.

Following up on our Small and Gemma request, the original Small Orbax state and Small-specific batch, stage lengths, scheduler horizons and data sampler would enable independent evaluation and training. For Gemma, a release link containing the backbone revision, changed weights, token alignment, SFT recipe and Table 3 evaluation set, parser and generation config would cover our remaining dependencies.

## 기관 담당자

두 제품의 기관 계약상 사용 가능 여부와 승인된 저장 위치를 확인해 주십시오. DIHARD III Eval은 LDC2022S14의 259개 녹음 전체에 대응하는 원음·reference·UEM, CALLHOME은 LDC2001S97에서 첨부 manifest의 250개 ID에 대응하는 원음이 필요합니다. 이미 확보한 DIHARD 1건을 제외하면 추가로 필요한 원음은 각각 258개와 250개입니다. CALLHOME의 disc 위치는 배포 목록과 ID로 확인해 주십시오. 기관 보유분이 없으면 견적·라이선스 승인 담당자를 알려 주십시오. [DIHARD 명단](../ivan-20261212/manifests/dihard3_eval.json) · [CALLHOME 명단](../ivan-20261212/manifests/callhome_part2_eval.json)

위 문안은 발송 전 초안이다. 자료가 도착하면 [실행 명령](commands.md)을 사용한다.
