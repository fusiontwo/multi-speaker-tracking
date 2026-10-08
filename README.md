# Experiment records

실험별 목적·설정·명령·평가 조건은 manifest.json, 해석은 notes.md에 있습니다.
체크포인트·로그·추론 결과는 artifacts.dvc가 가리키는 DVC 저장소에 보관됩니다.

서로 다른 data_version / metric_version의 점수는 직접 비교하지 마세요. 실패·중단 실험도 표시합니다.

| Run | Status | Artifacts | Data | Metric version | Seed | Metrics |
| --- | --- | --- | --- | --- | --- | --- |
| [20261008T065751Z-storage-check-1b199c52](runs/20261008T065751Z-storage-check-1b199c52/manifest.json) · [notes](runs/20261008T065751Z-storage-check-1b199c52/notes.md) | succeeded | uploaded | synthetic-no-dataset | archive-check-v1 | None | archive_check=1 |

## 복원

원래 코드 작업 폴더에서 다음을 실행합니다:

```bash
bash auto_infra/scripts/exp restore RUN_ID
```

다른 장비에서는 같은 프로젝트 코드와 DVC를 설치하고, 실제 파일이 있는 저장소 경로/SSH 주소를 설정하세요.
로컬 저장소는 해당 디스크에만 존재합니다. GitHub에는 대용량 파일 자체가 업로드되지 않습니다.

원본 코드 커밋은 `experiment-source/<commit>` 태그로 함께 보존합니다.
