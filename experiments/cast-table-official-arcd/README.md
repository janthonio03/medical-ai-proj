# 공식 ARCD CLI 재실행

공식 ARCD 저장소 커밋 `ddd220db3950fa6283c2a0ee4e4d0ae52d618138`의 평가 코드를 수정 없이 Phi-3.5V-Med로 다시 실행했다. 대상은 SLAKE 영어 시험 1,061문항(B)과 공개 표본 254문항(D)이다. 실행 일자는 2026-12-02 KST이고 Ariel `debug_ugrad`에서 GPU를 최대 4개 사용했다.

## 결과

| 코호트 | 채점 | CLOSED | OPEN | Overall | n (CLOSED/OPEN) |
|---|---|---:|---:|---:|---:|
| B Full 1,061 | CAST 채점 | 72.12 | 42.08 | 53.85 | 416 / 645 |
| B Full 1,061 | ARCD 공개 문자열 | 72.12 | 33.64 | 48.73 | 416 / 645 |
| D 공개 표본 254 | CAST 채점 | 71.43 | 49.15 | 59.59 | 119 / 135 |
| D 공개 표본 254 | ARCD 공개 문자열 | 71.43 | 42.22 | 55.91 | 119 / 135 |

- 공식 평가기의 `acc` 필드를 그대로 평균한 값은 Full 48.35, 표본 55.91이다. 이 값은 공식 입력 JSON에 담긴 정답을 사용한다.
- CAST 채점은 CLOSED 문자열 포함, OPEN 정답 토큰 집합 recall이다. ARCD 공개 문자열 채점은 정답 전체 문자열 포함 여부다.
- 기존 ARCD FA2 실행(Job `507884`)과 같은 문항을 짝지으면 1,061건 중 957건의 예측이 같다. CPU에서 강조 조건이 같다고 확인한 928건은 928건 모두 같다. Full CAST 채점 차이는 CLOSED −0.48, OPEN +0.44, Overall +0.08%p다.
- 표본 254건 중 237건은 smoke에서 Full과 입력·토큰이 같다고 확인돼 Full 예측을 재사용했고, 17건만 직접 생성했다.
- 집계와 Job 기록은 [summary.json](../../evidence/cast-table-official-arcd/summary.json)에 있다. 문항별 출력과 Slurm 로그는 NAS 원본과 결과 압축(SHA-256 `901affe1e7e9fb760bb2c505c6ef8cff9b5a9449d9b892e04464a6ac040c4d3e`)에 보관하고 공개하지 않았다.

## Slurm 실행 기록

| 단계 | Job | 결과 |
|---|---|---|
| smoke 1차 | `509687` | 두 배열 작업 `FAILED 1:0`. 외부 관찰기가 훅 호출 수를 강조 적용 수로 검사한 오류 |
| smoke 재시도 | `509692` | Full 8·표본 10 검증, 중복 제거 witness 통과 |
| 전체 1회 제출 | 없음 | 배열 69개가 `QOSMaxSubmitJobPerUserLimit`로 거절 |
| 전체 분할 제출 | `509725`~`509812` (18개) | 배열 작업 69개 모두 `COMPLETED 0:0`, 누락 0, accounting 미확인 0 |

전체 Job ID: `509725, 509730, 509735, 509740, 509745, 509750, 509755, 509761, 509766, 509771, 509776, 509782, 509787, 509792, 509797, 509802, 509807, 509812`.

## 파일과 실행 버전

| 파일 | 역할 | SHA-256 |
|---|---|---|
| [ariel.py](ariel.py) | 설치 검증, 청크 계획, 워커, 상태·ETA, 완료 검증 | `3ee00e30…4a98bd` |
| [audit.py](audit.py) | 해시·채점·집계 공용 함수 | `5bd3e991…5f6542` |
| [prepare.py](prepare.py) | 공식 소스 식별과 입력 준비 | `e4d2d1ba…f4489a` |
| [smoke.py](smoke.py) | smoke 외부 관찰기(FA2·훅·CFG·토큰) | `43889950…757c0e` |
| [inspect_failed_smoke.py](inspect_failed_smoke.py) | 1차 smoke 실패 원인 대조 | `6b82c183…15c2b3` |
| [job.sh](job.sh) | Slurm 배열 워커 | `fddcb483…cc85e8` |
| [submit_arcd_full_waves.py](submit_arcd_full_waves.py) | QoS 제출 수 한도 안에서 최대 4개 shard씩 제출·검증 | `b50a2cb1…eb1f4f` |
| [check_waves.py](check_waves.py) | 분할 제출기 모의 회귀 검사 | `2408d935…f349ce` |
| [official_recheck.py](official_recheck.py) | 결과 압축의 원 출력으로 점수 재계산, summary.json 생성 | `241f4849…be4052` |

- 위 표의 분할 제출기와 회귀 검사는 수정본이다. 실제 실행 버전은 `submit_arcd_full_waves.py` `01a53498…2f66af`, `check_waves.py` `2d973c5d…cbbe83`이고 커밋 `a697cf4`에 있다. 나머지 소스는 실제 실행에 사용한 버전이다. 앞의 여섯 파일은 실행 패키지 `cast-table-sensitivity-v2-observer-r1.tar.gz`(SHA-256 `1b2ee86653529eb94bb705608a90397590459f9cf236fb278734da916db06aa3`)의 [매니페스트](package-SHA256SUMS)와 일치한다.
- 공식 ARCD 소스, 모델·LoRA, SLAKE 영상은 저장소에 넣지 않았다. 패키지는 공식 저장소 bundle과 해시로 커밋을 복원하고 Ariel NAS의 모델 파일 해시를 대조한다.
- 실행 중 분할 제출기는 두 번 멈췄다. Wave `509802` 직후에는 NAS 결과가 로그인 노드에 늦게 보였고, `509812`에서는 결과 폴더가 아직 없었다. 두 경우 모두 Slurm 작업은 정상 종료했고 재시작과 `verify`로 결과를 확인했다. 첫 문제는 실행 중에 고쳤다(위 해시). 두 번째 문제는 결과 폴더가 없을 때도 유예 시간 동안 기다리도록 수정했다. 수정본은 Mac 회귀 검사만 통과했고 Ariel에서는 아직 실행하지 않았다.

## 결과 재계산

결과 압축을 푼 폴더와 실행 패키지 폴더를 지정한다.

```bash
python3 -I -B official_recheck.py <결과 압축 해제 폴더> <실행 패키지 폴더>
```

`OFFICIAL_RECHECK_PASS raw outputs reproduce verified.json`이 나오면 원 출력의 재채점이 서버의 `verified.json`과 일치한다.
