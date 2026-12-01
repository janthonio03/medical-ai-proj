# CAST Table 1 재현 · 최종 실행본

[공개 SLAKE 표본의 CPU 민감도 검증](evidence/cast-table-reproduction/sensitivity-cpu.json)에서 기존 예측의 문항 집합 및 채점 방식 변화 효과를 확인할 수 있다.

Phi-3.5V-Med와 SLAKE 영어 시험 1,061문항으로 VCD·DoLA·OPERA·ARCD·CAST를 비교했다. 최종 ARCD FA2는 CLOSED 72.60, OPEN 41.64, Overall 53.78이며 CAST `visual` · Temporal ON은 72.12, 42.48, 54.10이다. Job 506729·506838·507884의 원본으로 전체 비교 점수를 검증했다.

- [최종 점수·실험 설정·Slurm 실행 및 공식 코드 대비 차이](experiments/cast-table-reproduction/README.md)
- [검증 기록과 원본 해시](evidence/cast-table-reproduction/summary.json)
- [실험 진행 기록](docs/EXPERIMENT_LOG.md)
- [공식 ARCD CLI 재실행](experiments/cast-table-official-arcd/README.md): 공식 커밋 `ddd220d`로 Full 1,061은 CLOSED 72.12, OPEN 42.08, Overall 53.85다. 공개 표본 254는 71.43, 49.15, 59.59다.

아래 내용은 이 브랜치의 기반이 된 이전 CAST 공개 코드 검증 이력이다.

## CURRENT — STEP84 독립 검토 완료, 공식 SLAKE 비교 종료 (2026-11-22 KST)

Job 498175의 1,061문항·2,122출력과 4 worker 정상 종료를 검증했다. B2 Temporal ON−OFF는 CLOSED +4.33점 [1.46,7.41], OPEN −1.90점 [−4.32,0.61]이다. B2−B1 대비의 각 95% 구간이 0을 포함한다. STEP82 문자열 감사와 STEP83 실제 RoPE 검증을 포함해 기존 비교의 해석을 갱신했다. 현재 범위의 추가 GPU 실행은 필요 없다. 아래 과거 CURRENT는 해당 시점 기록이다. [최종 비교 및 STEP84 검증](docs/STEP84_FINAL_COMPARISON.md)

## CURRENT — STEP83 실행 완료, 원본 결과 검토 대기 (2026-11-22 KST)

사용자 제공 Ariel 출력에서 Job 497838이 8문항·88출력 및 4개 worker의 `GPU_PASS`를 보고했다. B1 8/8, actual bias 32/32, 기존 N/T 16/16 토큰을 재현했다. B1과 N의 conditional prefill 위치는 같았지만 첫 디코더 층의 실제 `inv_freq`와 cosine 해시는 8문항 모두 달랐다. 공통 위치 B2와 순차 N/T의 전체 토큰 일치는 14/32로, 전체 B2 결과를 기존 N/T로 대체할 근거가 부족하다. 이 32건에는 Draft/GT 반복이 포함된다.

9조건의 본 비교와 STEP82 감사, STEP83 GPU 실행은 완료했다. 전체 과제는 STEP83 결과 ZIP 검토와 그에 따른 비교 해석 확정까지 남아 있다. [STEP83 결과와 다음 작업](docs/STEP83_RESULTS.md)

## CURRENT — STEP82 ZIP 독립 검토 통과; STEP83 위치/RoPE GPU 대조 후보 준비 (2026-11-22 KST)

STEP82 audit-1795277275848846760.zip SHA04b7c63e4e498a5ebd159c2f08e2fb9b0125501f2fc0395b9e4ff62d88936a5c,1,706,728bytes를 수신했다. CRC/manifest/member9SHA/collectorSHA 통과. CLOSED3744 raw prediction 재채점·예측SHA·원본 STEP80 결과SHA index 일치, 집계재현,5305 compact 위치summary·2122 conditional입력identity·2122 historical token/stop을 확인했다. [독립검토범위](evidence/step82/independent_zip_review.json). 원본 모든 per-step trace와 STEP71전체 result JSON/전체 private label 파일은 export에 없으므로 그 원본을 여기서 모두 재검증했다고 주장하지 않는다. 이전 “원본ZIP미수신” 상태는 종료했다.

다음 **STEP83: 원래8canary×11조건=88출력,4GPU** diagnostic 후보를 작성했다. N/T·B1 hook·공통위치B2·actual-bias replay, 실제 첫decoder Su inv_freq/cosine 측정 및 원본 fulltoken parity를 포함한다. 로컬 native source FP32/BF16/position/rotary 테스트·합성question/receipt·scheduler/resume/변조거부 검사 통과. **Ariel CPU/자원검사 및 GPU실행은 미실행**. [계약·전체실행/ETA/완료명령](docs/STEP83_POSITION_CONTROL.md), [후보SHA](evidence/step83/candidate_package.json). 새GPUsource는 실검증전 검증코드로 게시하지 않는다.

전체과제 **미완료**. 기존9조건수치비교완료 유지; 다음GPU대조결과로 control재사용/필요fullcohort추가범위를결정하고 최종비교해석으로복귀한다. CPU감사나8문항기술PASS를전체과제완료로대체하지않는다. 이번턴GPU제출없음.

## 저장소 사용과 연구 재개

CAST 논문과 공개 구현을 대조하고, Phi-3.5-vision-instruct 및 Phi-3.5V-Med LoRA로 SLAKE 평가 조건을 통제해 비교한다. ROI Selection, Attention Suppression, Temporal Contrast의 명세와 변경 근거는 [비교 계획](docs/MASTER_PLAN.md)과 [공개 소스 검증](docs/STEP77_SOURCE_CONTRACT.md)에 있다. [MICCAI 2026 논문](https://papers.miccai.org/miccai-2026/0209-Paper4832.html) · [비교에 사용한 공식 코드](https://github.com/csyifan/CAST/tree/9f709e4dce7aa1812a1dc292ed527766b609199f)

- Mac에서 저장소 루트를 Claude Code 또는 Codex의 작업 폴더로 열고 [공통 지침](AGENTS.md), [연구 재개 문서](docs/CONTINUATION.md), [실험 기록](docs/EXPERIMENT_LOG.md)을 확인한다.
- 실행 근거가 확보된 소스는 `experiments/`, 공개 가능한 검증 자료는 `evidence/`, 진행·비교 문서는 `docs/`, 점검 도구는 `tools/`에 있다. `scripts/`에는 이전 KSC 연구 코드가 있다.
- 모델 실험은 Ariel의 CAST 작업 디렉터리와 Python 환경에서 수행한다. [Ariel 실행 및 기록 절차](docs/agent-rules/ariel.md)를 읽고 [연구 재개 문서](docs/CONTINUATION.md)가 가리키는 단계 문서에서 사전 검사, 제출, 진행, 완료 검증 명령을 확인한다.

## CURRENT — STEP82 전체 CPU 감사 서버 검증 완료; 결과 ZIP 독립 검토 대기 (2026-11-22 KST)

수신한 실제 Ariel 출력:1061/1061, CPU_AUDIT_COMPLETE 및 STEP82_EXPORT_VERIFY_PASS. Raw11213파일 SHA 검사, 현재 CLOSED3744답변 재채점 일치, Public5305위치 기록, 과거 Neutral/Temporal2122출력 export. GT/Draft core conditional 입력은 각각1061/1061 STEP71과 일치. Source SHA와 console 집계/증감 회계는 여기서 확인했다. 실제 실행한 감사 source를 experiments/step82에 보존했다. **원본 감사 ZIP은 아직 미수신/독립 검토 전**이므로 “모든 원본 증거를 독립 검증했다”는 주장은 하지 않는다.

주요 발견: endpoint 공식 passes284→307(+5.528846점,35gain/12loss). 그 순증가23중14는 substring-only 범주의 순증가(lexical accounting이며 의미적 오답/인과 기여가 아님). Whole-word267→258. Public 통제4조건4244출력 모두에서 recorded positions+pinned source로 normal-short/public-joint-long RoPE가 도출되고, source-default는356/1061이다. 실제 factor tensor hook 결과는 아니다.

[STEP82 결과·해석·다음 작업](docs/STEP82_RESULTS.md), [수신 console 근거](evidence/step82/user_reported_cpu_audit.json). 이전 “Ariel CPU 감사 미실행/collect 대기”는 종료했다. STEP82를 반복 실행하지 않는다. 다음은 결과 ZIP 수신/독립 검토→STEP83 작은 common-position/text-scope GPU control→근거에 따른 기존 control 재사용/필요 셀 추가→최종 비교 해석 갱신이다. **전체 과제 미완료**, 이번 턴 새 GPU 제출 없음.

## CURRENT — STEP82 실행 ZIP 제공 완료, Ariel CPU 감사 대기 (2026-11-22 KST)

작업공간 재연결 후 준비 source를 확인하고 기본 검사·기존 STEP79 실제72출력 replay·합성 filesystem 통합 검사를 모두 다시 통과했다. `CAST_STEP82_CPU_Audit.zip` **15037bytes / SHA256 c91dfd994d739a62a69da4c93c165074d780d430b6a4c4d4e547b3fcf963c160**, Python3파일+README4개, CRC검사 통과. 사용자의 Mac 프로젝트 폴더에 생성하고 다운로드 가능한 파일로 저장했다. 이전 3파일 ZIP(cd4e30d18d84ee81c0aeec3bae433af53eac5215ae07ae78c51227ecf8b907b6)은 이전 버전으로 보존했다. 새 버전은 초기 progress 표시와 README를 추가했으며 감사/평가 계산 방식은 유지한다.

**아래 과거 “환경 unavailable/ZIP 제공 미완료/직접3파일 패키징” 안내는 종료됐다.** 새 ZIP을 전송한 뒤 [STEP82 실행·완료 검증 명령](docs/STEP82_CPU_AUDIT.md)을 따른다. 기존 `step82-audit/`가 있으면 새 ZIP의 네 파일만 `unzip -o`로 갱신한다. 원본 STEP71/80 실험 소스·산출물은 수정하지 않는다. [후보 패키지 식별자](evidence/step82/candidate_package.json)는 후보 상태이며 미검증 전체 CPU 실행 완료나 검증 소스 게시를 뜻하지 않는다.

전체 완료 판정: **미완료**. STEP80/81 수치 비교 완료는 유지한다. 다음은 실제 Ariel CPU 감사→반환 ZIP 독립 검토→작은 common-position GPU control→재사용/추가 범위 결정→최종 해석 갱신이다. 이번 턴 GPU 제출 없음. 매 분석 후 운영 규칙9의 완료 범위·남은 목표·전체 완료 여부·다음 행동을 계속 기록한다.

## CURRENT — STEP82 CPU 감사 후보 준비, 실제 전체 실행 대기 (2026-11-21 KST)

사용자 신규 지시: **매 결과 분석 후 완료 범위·남은 목표/실험·전체 완료 여부·다음 행동을 반드시 확인하고 기록한다.** [운영 규칙9](docs/OPERATING_RULES.md)를 추가했다.

STEP82 코드는 순수 기본 검사, 기존 STEP79 실제72출력 replay, 합성 filesystem collect/archive/변조거부 검사를 통과했다. 실제 Ariel 전체 CPU 감사는 아직 실행하지 않았다. 준비 source는 사용자 Mac `cast-comparison-pending/step82/`의 세 Python 파일이며, 검증 후 로컬 실행 환경 연결이 unavailable로 바뀌어 이 턴에서 ZIP 생성/지속 파일 제공은 미완료다. **새 ZIP이 이미 전달됐다고 가정하지 않는다.** [STEP82 재개 명령·검사 범위](docs/STEP82_CPU_AUDIT.md)의 Mac 패키징/전송과 Ariel collect/verify 명령을 따른다. 파일이 없으면 작업공간을 재연결/복구한다.

전체 완료 판정: **미완료**. 기존1061×9 공식 수치 비교는 유지한다. 다음은 현재 CLOSED 원문 재채점/위치와 대조군 입력 감사 → 작은 common-position GPU control → 근거에 따른 control 재사용/필요 셀 추가 → 최종 해석 확정이다. 새 GPU 제출 없음. 이전 “전체 완료/추가 실험 없음” 표현은 최신 재감사 판단으로 대체된다.

## CURRENT — 완료 판정 재검토: 수치 비교 완료, 추가 해석 검증 필요

2026-11-21 KST 사용자 재확인 요청에 따라 앞선 “제출 정리만 남았다”는 안내를 수정한다. **STEP80/81의 9조건 공식 점수와 통계 분석은 유효하게 완료됐지만, 전체 연구의 추가 검증이 없다고 단정할 수 없다.**

[완료 판정 재검토와 최소 추가 계획](docs/COMPLETION_REAUDIT.md), [실제 위치 기록 근거](evidence/completion_reaudit/evidence.json)를 우선 읽는다. 기존 STEP79의 Public B1 통제32출력 모두에서 기록된 weighted 위치와 실제 모델 source를 대입하면 conditional-alone short와 public batch long RoPE 구간 차이가 도출된다(실제 factor tensor를 새로 hook한 결과는 아님). 따라서 attention-bias 효과와 위치/RoPE/branch 효과의 세부 원인 분리는 아직 미완료다.

또한 현재 STEP80 CLOSED endpoint gain35/loss12의 실제 답변을 새로 lexical 감사하지 않았다. 과거 STEP73은 현재 출력과 다른 cohort이며 summary에 raw prediction/GT가 없다. 공식 지표 비교는 성립하지만 그 상승을 답변 의미 개선으로 해석하려면 최신 답변 검증이 필요하다.

다음: STEP82 CPU 산출물 감사 → 공통 위치/text-scope의 작은 GPU control → 동일성 확인 시 기존 Neutral/Temporal 재사용, 불일치 시 필요한 control만 추가 → M4/M5 해석 확정. 기존9조건의 전체 실험은 재실행하지 않는다. M3 완료는 유지하며 M4 표적 검증과 M5 최종 귀인은 보류한다. 아래 “M3–M5 모두 완료/필수 작업 없음”은 이전 수치 비교 범위의 기록이며 이번 항목으로 전체 완료 해석을 정정한다. 이번에는 새 GPU 제출 없음.


## CURRENT — STEP81 분석·최종 9조건 비교 보고 완료 (2026-11-21 KST)

**현재 합의한 세 요소·9조건의 공식 지표 비교(M3–M5)를 완료했다.** 이는 수리된 공개 기준선과 작성한 논문 지향 후보의 고정 SLAKE test 비교이며, 수정 없는 저자 구현/논문 숫자 재현이나 의미적·임상적 정확성 입증을 뜻하지 않는다. 아래에 남은 “M4 진입/분석 대기/ZIP 미수신”은 과거 기록이다. STEP79/80을 기본 다음 작업으로 재실행하지 않는다.

[최종 비교 보고서](docs/COMPARISON_FINAL_REPORT.md)부터 읽는다. STEP80 요약 ZIP SHA62c23c5438955c7146fb97a549dd58ce6d74786db549e6509d17ab36a9cdd86a를 수신했고 CRC/계획/paired metrics/6실행 source SHA/4worker 기록을 독립 확인했다. 저장된1061문항×9셀 점수에서18개 집계 평균을 재현하고,96이미지 cluster10,000회 bootstrap(seed20261121)으로 단순 효과/주효과/상호작용/endpoint 대비를 계산했다. Raw9549예측·private GT·전체 sample receipt는 요약 ZIP에 없으므로 그 원본을 여기서 독립 재채점/검증했다고 주장하지 않는다.

주요 결론:
- 관측 최고: CLOSED Draft/bias/ON73.7981, OPEN Draft/public_B1/OFF45.1401.
- Temporal 평균 효과: CLOSED+5.108점 CI[3.289,6.990], OPEN−3.590점 CI[−5.706,−1.418].
- GT target 평균 효과와 actual-bias 평균 효과는 각각의 CLOSED/OPEN CI가0을 포함한다. 일괄 우월성은 확인되지 않았다.
- 논문 지향−공개 기본 endpoint: CLOSED+5.529점 CI[2.457,8.736], OPEN−2.957점 CI[−5.589,−0.176]. Pointwise CI이며 OPEN은54대비 근사 동시 band에서0을 포함한다. 두 지표 혼합 차이+0.370점 CI[−1.836,2.647]도0을 포함하며 accuracy가 아니다.
- GT/Draft 최종 ROI가 다른566문항; 동일 ROI495문항에서는 네 대응 조건의 예측 해시 모두 일치. Temporal ON 길이/256cap 증가는 별도 기록. 점수 변화의 의미적 원인·환각 감소로 일반화하지 않는다.

[전체 분석 JSON](evidence/step81/analysis.json), [대비 CSV](evidence/step81/contrasts.csv), [문항별 점수/길이 CSV](evidence/step81/case_scores_lengths.csv), [독립 검토 범위](evidence/step81/independent_summary_review.json). 검증 실행6소스는 experiments/step80/, 재현 분석은 experiments/step81/에 게시했다. 보고서/표/그림/재현 source 묶음 CAST_STEP81_Comparison_Analysis.zip SHA6d8cfe13783ac5cbc41a323e4f8816039161afb5fcfff9df0af44bcb94091b8d.

남은 필수 GPU 작업은 없다. 사용자 검토 또는 별도로 요청하는 확장(의미적 평가/다른 데이터·모델/가중치 탐색 등)은 새 범위로 기록한다. 최종 목표·운영 규칙/4GPU/ETA 규칙은 유지한다.


## CURRENT — STEP80 全1061문항 서버 검증 완료, M4 비교 분석 진입 (2026-11-21 KST)

최신 사용자 Ariel verify 출력: Job497286,1061/1061문항, 누락0,9549/9549결과,4worker GPU_PASS, Slurm 전부 COMPLETED0:0, FULL_COMPARISON_VERIFIED. 계획 SHA e73250456c8de9cd37dba05ce67ff3e70ea8761d706de23344bf950c773b6818.

**STEP80 실행 대기는 종료됐다.** 현재는 M3 전체 실행/서버 verify 완료 → M4 요소별·endpoint 분석 단계다. 아래에 남은 STEP80 미실행/제출 대기 표기는 당시 과거 기록이며 이 항목으로 갱신한다. 완료한 STEP79/STEP80을 재제출하지 않는다. 과제 전체와 M4/M5는 아직 완료하지 않았다.

현재 증거는 사용자 제공 서버 stdout이다. [전체 집계·분석 계획](docs/STEP80_RESULTS_STATUS.md)과 [출력 근거 receipt](evidence/step80/user_reported_full_verification.json)에 정확한 수치/경로/SHA를 기록했다. summary ZIP results/step80-comparison-summary-497286.zip (SHA62c23c5438955c7146fb97a549dd58ce6d74786db549e6509d17ab36a9cdd86a)은 아직 로컬 수신/독립 검토 전이다. 다음은 ZIP을 받아 paired_case_metrics와 실행 source를 검증하고, 짝지은 대비/영상 cluster 불확실성을 분석하는 것이다. 새 실행 소스는 그 검토 후 게시한다.

제공된 공식 집계상 CLOSED 최고는 Draft/bias/ON73.7981, OPEN 최고는 Draft/public_B1/OFF45.1401이다. 공개 기본 채널 endpoint 대비 Draft/bias/ON은 CLOSED+5.5288점, OPEN−2.9572점이다. 이 값만으로 통계적 유의성, 의미적 정답성/환각 감소 또는 전반적인 논문 우월을 주장하지 않는다.


# Current CAST paper/source comparison status

## CURRENT — STEP79 ZIP independently verified; STEP80 1,061-case candidate prepared (2026-11-21 KST)

The user-provided `step79-comparison-pilot-497276(1).zip` was opened and independently checked: SHA256 `1c7e8f4c79d2ee1b0758396d60338eefdb82c468dc560af7cbd640f9f7040cd9`, ZIP CRC PASS, exact frozen plan SHA `49417e9fdff5f5dac520b406cf98d703bb24faa3db391e725d1566593ab83a4e`, source bytes equal plan source hashes, all 72 report evidence hashes and 8 complete receipts/member hashes PASS. Four worker reports `GPU_PASS` (two questions each), four stdout GPU_PASS markers; Slurm `COMPLETED 0:0` was user reported, raw sacct result not independently archived in the ZIP. Independently reviewed summary: `evidence/step79/independent_zip_review.json`.

Actual selection: GT vs Draft selected different ROI in exactly two of eight cases (`slake-en-test-0031`, `0038`). Public raw B0: 24/24 intentional right-padding-guard failures, no performance scores. Repaired B1 native/binary 32-token controls match in 8/8 cases. Historical STEP71 token parity matches in all 28 eligible bias cells (four ineligible due changed processed input identity); real FA2 path recorded and public positive mask drops before FA2, with weighted positions retained. Temporal first-token OFF/ON pairing verified; six Temporal-ON outputs reached 256 tokens. All nine cell types scored 100 on just four CLOSED and four OPEN examples; no generalization, relative performance or semantic correctness claim. **M2 small GPU pilot is verified; M3 full experiment is not yet executed.**

A **STEP80** full 1,061-question / nine-cell / 9,549-result execution **candidate ZIP** was produced in the current conversation (filename `CAST_STEP80_Full_Comparison_Candidate.zip`, SHA256 `c84e3328526323840a5d8f13fc508dcb00e931b7316780eb6c756c40fa25d7ab`). It preserves frozen STEP79 generation/selection runtime, adds CPU full-cohort fixture preparation, four-worker Slurm execution/resume, verified completed-case reuse, paired scores, read-only `HH:MM:SS` and KST ETA. Local `py_compile`, fixture selftest and ETA pure tests passed; **no Ariel full fixture/model CPU selftest, sbatch resource check, STEP80 GPU run or 1,061-case scores have occurred**. Per operating rules, this unverified runner is **not promoted as verified code in GitHub**. Source package is a user-visible downloadable artifact in the originating chat, not a GitHub file. After actual Ariel CPU/GPU verification, archive exact source bytes/SHA and job/Slurm/receipt evidence here. Do not rerun STEP79; advance STEP80 CPU fixture → native source selftest/prepare → resource check → explicit 4GPU submit → status/verify → M4 paired comparisons → M5 report.

# CAST: Paper vs Open Source — Fidelity Audit & Controlled Ablation

## CURRENT — 최종 목표 고정, M1 비교 기준선·ROI 선택 연결 진행

사용자2026-11-21 지시: **최종 목표를 기억하고 세부 계획대로 진행하되, 실제 이상/추가 확인/실험 필요 시 근거를 남겨 유동적으로 수정한다.** 중간 분석 완료를 과제 종료로 바꾸지 않는다. 최상위 [실행 계획](docs/MASTER_PLAN.md)의 M0–M5와 완료 기준을 따른다.

과제는 아직 미완료다. 현재 M1: 실행 가능한 공개 기준선(원형/호환 수정/수리된 기준선 구분)과 동일 후보 GT/Draft ROI 선택을 연결한다. 다음은 실제 서버 source snapshot 확보→입력/수리 계약 확정→새 조합 paired GPU pilot이다. 추가 채점 감사나 최종 보고서 작성이 기본 다음 단계가 아니다. 현재 파일럿/전체 셀/endpoint 성능 결과는 추가로 필요하며, 신규 GPU는 아직 제출하지 않았다.


## CURRENT SCOPE CORRECTION — original paper-vs-open-source assignment is NOT COMPLETE

User clarified the original objective remains: determine how the planned paper/source settings affect performance and compare the official-source-style pipeline against the paper-aligned candidate. **Do not treat STEP71–76 candidate analysis or scoring diagnostics as completion of that assignment.** The assistant prematurely proposed a final report; final-report work is paused. This corrects any earlier overall-completion implication while preserving verified experiments.

Completed:1061×4 matched **within-candidate** Neutral/Spatial/Temporal/ST under fixed stored strict ROI, plus technical, metric, lineage and exploratory AI review. **Neutral is not an executed original public-source baseline.** Spatial OFF conditional-only selection is not automatically equivalent to running the original public2D-mask/CFG/position-generation path. No fair final “paper beats source” or “source beats paper” conclusion is established.

Still required: paired GT-answer vs Draft-answer ROI selection on identical cached proposals; controlled public2D-mask handling vs validated actual score-bias candidate; OFF/ON Temporal across those settings where meaningful; combined source-style and paper-aligned endpoint comparison with documented common compatibility changes. Original public generation can fail in the installed FA2/nonbinary-mask path: first establish runnable behavior and distinguish raw failure from any explicitly repaired source baseline. A repaired baseline must never be called unmodified author code.

See [comparison scope and remaining matrix](docs/COMPARISON_PLAN_STATUS.md). Primary next implementation gate is a source-baseline/ROI-selector integration and paired small GPU pilot before full expansion, retaining checkpoint/BF16/actual FA2/processor/proposals/question/split/EOS/cap/metrics and up to4 concurrent GPUs. No new GPU submitted. Existing results may be reused only after exact ROI/input/config equivalence; do not claim four of eight final factor cells are already complete. Scoring anomalies remain interpretation safeguards, not a substitute for the missing comparisons or a reason to terminate them.

## CURRENT VERIFIED — STEP76 frozen AI reference review aggregated

Actual user output **STEP76_INSTALL_PASS**, **STEP76_SELFTEST_PASS**, status **AI_REFERENCE_REVIEW_AGGREGATED**, final **STEP76_AI_REFERENCE_REVIEW_AGGREGATION_COMPLETE**. Report `results/step76-ai-reference-review/analysis-1795227489463032021/report.json`. human_ratings_completed=false. Frozen AI labels were fixed before key access, SHA **ddae831db28f2b764abbdadbdc999490b74c731e7ea8b1b16081877b41d1300c**, tied to fixed pack **e58f9c50faafcfba57ef3c0168d09677a1f65245044f524aa3d4aaf5814a519c**. No GPU/inference or official-metric edits.

Counts below are **AI core-reference labels (consistent / inconsistent / unclear), not clinical or benchmark accuracy**:

| Cohort | n questions | Neutral | Spatial | Temporal | ST |
|---|---:|---:|---:|---:|---:|
| All selected |73|20 /50 /3|17 /52 /4|18 /50 /5|15 /52 /6|
| Diagnostic CLOSED |53|11 /40 /2|8 /43 /2|9 /40 /4|7 /42 /4|
| Stratified random |24|10 /13 /1|9 /13 /2|9 /14 /1|8 /14 /2|

Diagnostic and random overlap4 questions; do not add as independent cohorts. Diagnostic53 selected because original literal scores change for T−N or ST−N. Random24 is balanced6 per ROI×answer-type cell, small and not population weighted. No significance, population prevalence, corrected official accuracy, or clinical truth claim.

Paired decidable-only **inconsistent→consistent / consistent→inconsistent**:
- All73: T−N **6/7** (68 decidable,5 either unclear), ST−N **6/11** (67 decidable,6 unclear), ST−S **5/6** (67 decidable,6 unclear). Total consistent-count differences −2/−5/−2 additionally reflect transitions involving unclear; do not equate them with gains−losses without accounting for those transitions.
- Diagnostic53: T−N **5/6**, ST−N **6/10**, ST−S **5/5**, each49 decidable/4 either unclear.
- Random24: T−N **1/2** (23 decidable/1 unclear), ST−N **0/2**, ST−S **0/1** (both22 decidable/2 unclear).

**Interpretation:** in these AI-screened selected outputs, increased official CLOSED literal scores are not accompanied by an increase in AI-rated core-reference agreement. The random subset likewise does not show more consistent answers with T/ST, but it is far too small and the evaluator insufficiently independent to establish a population decline or absence of real benefits. Labels are not independent human/clinical review; all73 core labels exist, while268 responses still have other dimensions unreviewed. Official STEP71/72 statistics remain unchanged and retain their metric-only interpretation.

Frozen verified aggregation source is now archived at `experiments/step76/step76_aggregate_review.py`, SHA **f6c6023ad03186203eb1cb379776f38c136437431a2b026ac731a9e361a6326d**, after actual CPU completion review. Distribution `CAST_STEP76_AI_Reference_Review.zip`, SHA **02d57d859027afe0307f755b17a54e0231f138b4a1a3c93f70a276b98413805e**, Library **libfile_a4993fd40db0819193959dcc3dba1003**, contains frozen AI JSON and script. Raw rating notes, private key, images and per-case mapping are not mirrored publicly. User supplied console has three main cohorts and three pairs; full random subtype/cell and additional pair outputs exist on Ariel but were not inspected here.

**Results synthesis:** [results synthesis](docs/RESULTS_SYNTHESIS.md) separates full matched metric results, stopping/length behavior, literal-score diagnostics, source-lineage validation and exploratory AI review. The analysis/reporting milestone is complete at these stated scopes. No further GPU generation is necessary for this synthesis. Remaining uncompleted work: independent reference-aware human adjudication if a semantic/clinical evaluation claim is desired; GT-vs-Draft selection factor and unmodified official-source benchmark parity remain outside this matched study. Do not automatically launch new arms or silently relabel/rewrite frozen outputs. Earlier STEP76 pending sections are historical and superseded.

## CURRENT VERIFIED — STEP75 full local-source lineage PASS; reference quality separated from joining

Actual user completion **STEP75_SELFTEST_PASS**, all1061 source comparisons, **LOCAL_SOURCE_LINEAGE_PASS**, final **STEP75_LOCAL_SOURCE_LINEAGE_VERIFIED**. Report `results/step75-question-lineage/audit-1795226769695226725/report.json`. Local source `/nas2/data/janthonio03/maip/cast-rebuild/data/slake/test.json`, SHA256 **6be8f7b4c5a46cdbc713a5210a25b6ed5aa1fd1574c83cefb4f998131f17c2c3**. Source2094 records,1061 English questions,96 images, checked1061, **failure_count0**.

Exact qid, English index, question/answer/type, complete copied original_annotation, image ID/name/path/bytes and preserved issue flag match local source for the full cohort. This rules out a local source-to-frozen-cohort mismatch under these checked fields. It does not authenticate an external official source revision or establish all source annotations are semantically/clinically correct.

**Known qid12130 / slake-en-test-0196 is present identically in the actual local source:** question kidney-or-spleen, answer Liver, img xmlab234/source.jpg. Already flagged original_GT_annotation_issue=true. Exactly one existing flag and one narrow explicit-option heuristic warning were reported, both this case. These counts are NOT a comprehensive dataset-error count. Treat it as a known local-source annotation limitation, not an error introduced by our loader or a newly established CAST paper/code discrepancy. Do not silently relabel, remove it from the official1061 results or call lineage PASS an annotation-quality PASS.

Frozen verified source archived at `experiments/step75/step75_lineage_audit.py`, SHA256 **42f2059116e1176727c0d728a55837f91113320f6a82dd31d027e8a62b2280cf**, following actual full CPU run review. Output report/per-case lineage/provenance remain on Ariel; received report is user console evidence. **The source-linkage gate is now closed; no further inference or repetitive lineage audit is needed absent new discrepancies.**

Qualitative continuation: AI-assisted **six-case/24-response pilot** of the fixed blinded package has been annotated (R0009,R0011,R0025,R0026,R0042,R0054), full texts examined. Reference alignment labels:7 consistent,11 inconsistent,6 unclear, **not an accuracy estimate** because cases are purposively selected and unclear includes known annotation issues/overinclusive answer sets. All other67 cases/268 responses remain unannotated in this pilot; no completed independent human or clinical evaluation claimed. Private key remains unopened/unavailable; prior recognizable texts mean model assessment is not fully independent/blind.

Notable R0042: all A–D core body-region answers agree with Abdomen, but D later emits **Northwest Airlines Flight1 and repeated numbers**; C expands into a long disease/organ/function list. Core reference agreement does not establish full-response quality. R0009-B and R0011-B repeat phrases; R0026 separates lung vs heart core answers; R0054 requires cautious treatment of overinclusive organ lists; R0025 held unclear due reference issue. No new image-grounded clinical diagnoses made.

User deliverable `step74_AI_preliminary_ratings.json`, Library **libfile_401dd44465e48191a3ceb1307199222d**, binds to package SHA **e58f9c50faafcfba57ef3c0168d09677a1f65245044f524aa3d4aaf5814a519c** and is importable in the existing HTML. Every note marks AI preliminary/reference-only status, metadata completed_human_review=false. It is a separate aide, **not independent human ratings**. Independent reviewers should start from the blank original package rather than these prefills; retain separate reviewer files and adjudication reasons. Do not upload the raw rating file/private review data to public GitHub by default.

Current research conclusion: official CLOSED T/ST literal-score increases do not establish improved core-answer correctness/hallucination mitigation; underlying Yes/No decisions on recognized320 cases remain unchanged by Temporal, while later wording/repetition and substring matching affect scores. Keep original matched benchmark/CI tables, lexical diagnostics, source annotation limitation and provisional qualitative judgments separate. Next substantive work is reference-aware qualitative adjudication/report synthesis, not another generation run. Human ratings remain incomplete; the pilot is an evidence aid only. Earlier STEP75 source-pending notes are historical and superseded.

## CURRENT VERIFIED — STEP75 schema inspection: qid12130 already flagged in frozen original annotation

User supplied **STEP75_LINEAGE_SCHEMA_INSPECTED**. R0025 maps to **slake-en-test-0196, english_index196, qid12130, img_id234, xmlab234/source.jpg**, image SHA496ff5cf0f118c63393935045d6142c137701de73f954ead61e8eb3759344766. Both frozen plan item and private label have **original_GT_annotation_issue=true**. Plan question and private label.question and private original_annotation.question agree: 'Which is bigger in this image, kidney or spleen?'. Private answer and original_annotation.answer both Liver, CLOSED, q_lang=en. Frozen original_annotation SHA recorded4e61dd4d8209891bbecbc897b87b18a68fff30d5eb9ff7b735ed22c159b10a14. Thus this question/reference issue was **already flagged**, not a newly discovered original-source annotation defect.

Inspected private_labels source only verifies file SHA and returns read(path), with lru_cache; it does not independently join or substitute answers. The inconsistent reference is present before that loader. **This resolves the loader-stage hypothesis, but not the fidelity of the earlier copied original_annotation to actual local SLAKE test.json.** Do not claim original public dataset confirmed or all upstream joins validated yet. Existing frozen file hashes prove preservation, not semantic validity or upstream origin.

Plan keys include slake_root and samples; private root is dict keyed slake-en-test-NNNN. Private records retain qid/question/answer/answer_type/img_name/image_id and complete original_annotation. These stable metadata permit direct qid-based full-cohort verification. Mini-record path is original_records/slake-en-test-0196/original.json, but it has not been separately inspected. No data/score/GT edits.

Next candidate **step75_lineage_audit.py**, source SHA256 **42f2059116e1176727c0d728a55837f91113320f6a82dd31d027e8a62b2280cf**, Library **libfile_bb430dd9c93081919a371b1ee511c64c**. Local selftests passed for valid/invalid explicit options, whitespace, multi-option tails, exact source label/question preservation, qid linkage and index drift. **Actual full source audit pending; candidate source not published as verified.**

CPU-only script reads frozen full/model plans and private labels with hashes, then exact local `slake_root/test.json`, filters q_lang=en with expected1061 entries, rejects duplicate qids, and requires full qid coverage. Compares source qid, exact question/answer/type, entire original_annotation, English index, image name/ID/path/bytes and already-known issue flag preservation for every sample. Records source-file SHA and all checked image hashes; no fuzzy fallback or positional remapping. Narrow explicit comma-separated-or option parser only flags possible reference issues, not a comprehensive annotation audit. A lineage PASS does **not** mean all annotations are correct, nor authenticate an external official dataset revision. Current original official score stays unchanged; if original local source matches, retain the known issue as an evaluation limitation rather than silently correcting it.

From Ariel cast-rebuild after transfer:
```bash
(
set -euo pipefail
.envs/cast-phi/bin/python -B -u step75_lineage_audit.py selftest
mkdir -p results/step75-question-lineage
.envs/cast-phi/bin/python -B -u step75_lineage_audit.py audit \
  2>&1 | tee "results/step75-question-lineage/console-$(date +%Y%m%d-%H%M%S).log"
)
```
Output new timestamped `results/step75-question-lineage/audit-<ns>/{report.json,per_case_lineage.json,provenance.json}`; progress every100, marker **STEP75_LOCAL_SOURCE_LINEAGE_VERIFIED** only if all pairings pass. Failures preserve report where per-case comparisons are reached; malformed/missing source prerequisites stop early without silent substitution. No imports of model/processor/GPU libraries, no inference, no relabeling. Next human semantic assessment remains pending; previous preliminary screening findings and blind key separation stay in force.

## CURRENT — STEP74 reviewer package received; preliminary blinded screening, reference-quality gate

Received `pack-1795225918749887736-reviewer.zip` (Library `libfile_d5066c001cd88191b4a0e6efb46d2ff5`,8340859 bytes). Verified ZIP SHA256 **f46e203fe1967d832b22fc84b4004df858c9efa654d81a880e6f6d4628e8d446**, CRC and exact three-file inventory (HTML/JSON/README), no private key; blinded payload SHA256 **e58f9c50faafcfba57ef3c0168d09677a1f65245044f524aa3d4aaf5814a519c**,73 cases/54 images. No raw images/labels/reviewer pack uploaded to public GitHub.

Scope actually examined: all73 question/reference pairs and A–D answer openings screened; full response text inspected for R0002,R0009,R0021,R0025,R0032,R0054,R0066,R0067; original embedded images I022,I009,I019,I024 viewed. This is **AI-assisted preliminary screening**, not independent blinded human/clinical evaluation and not completed ratings of all292 responses. Condition key remains unavailable/unopened; previous conversation already exposed some recognizable texts, so model review cannot be advertised as fully independent blinded assessment. No condition-wise manual score computed.

**New high-priority reference inconsistency candidate:** R0025 asks **'Which is bigger in this image, kidney or spleen?'**, but reference answer is **'Liver'**. All four responses primarily answer spleen. B/D later mention liver diseases in an explanatory disease list; this is the same contextual-score issue as the earlier selected0196 example, but the newly available question additionally shows GT is outside the two named options. Mark this reference/question pair **unclear / lineage audit required**, not automatically all four clinically wrong or the source dataset definitively erroneous. Cannot yet distinguish original annotation problem from an internal question/label join/export problem. Original file hashes/input receipts validate consistency of frozen project artifacts, not correctness of their original pairing. **Hold aggregate semantic/human-accuracy conclusions until source linkage is checked.** Do not alter original official scores.

Other observed text-level diagnostics:
- R0032 asks abnormal organ heart or lung; reference Lung. All four responses' core answer is heart. Incidental lung mentions/normal descriptions cannot establish a corrected core answer.
- R0009-B asserts supportive care for2 weeks and detailed clinical improvements not supplied by its question/reference, then repeats fine-tactile fingerprints. This is an unsupported-by-provided-context narrative; no clinical outcome is independently verified.
- R0054-A includes spinal cord alongside a long list of organs/tissues and repeats terms, while B directly answers spinal cord. Reference-token inclusion does not discriminate response quality. No numerical human-quality score assigned.
- R0002-D starts with No but then calls heart the organ that senses light: leading-polarity agreement alone does not ensure coherent explanation.
- R0021 reference Top vs answers upper left/left,top is ambiguous under the question's explicit alternatives; do not declare equivalence solely by word inclusion.
- R0066 reference Transverse Plane vs axial answers is a potential synonym-sensitivity case requiring an explicit adjudication rule; no secondary score changed.
- R0067-D combines brain-coronal wording and pancreatic/MRCP narrative; additional-claim consistency requires separate review.

**Next CPU read-only gate:** identify R0025's original sample ID internally (read only that field from private_key, do not reveal A–D condition mapping), inspect frozen plan sample metadata, private-label loader/source and the relevant private raw record schema. Then compare question/answer/image and stable source question ID against original evaluation annotation, avoiding positional joins. Inspect all1061 pairings once source metadata is resolved, including explicit-choice questions with out-of-choice answers. No GPU inference, no relabeling, no rescore as “corrected accuracy” yet. Human ratings remain incomplete. Keep current package fixed; do not rebuild mappings.

## CURRENT VERIFIED — STEP74 paired openings and review pack prepared

Actual user CPU completion: **STEP74_SELFTEST_PASS**, all1061 parent evidence checks, export73/73, **REVIEW_PACK_PREPARED**, final **STEP74_CPU_REVIEW_PACK_PREPARED**. No inference/GPU submitted. Review package covers **73 questions /292 responses /54 images**, diagnostic53 and independently stratified-random24, overlap4. Random selection is6 per empty/nonempty ROI × CLOSED/OPEN cell, seed74; diagnostic group is all CLOSED T−N or ST−N literal score changes. Union is not representative and must not be treated as a random73-question population sample.

| Pair, second condition vs first | Common recognized questions | Changed leading Yes/No | Incorrect→correct | Correct→incorrect |
|---|---:|---:|---:|---:|
| Spatial vs Neutral |320|10|5|5|
| Temporal vs Neutral |320|0|0|0|
| ST vs Neutral |320|10|5|5|
| ST vs Spatial |320|0|0|0|
| ST vs Temporal |320|10|5|5|

All pair-specific recognized subsets also contain320. Across each pair:320 recognized→recognized,35 unrecognized→unrecognized of355 Yes/No GT questions. N→T:165 No→No and155 Yes→Yes; S→ST:167 No→No and153 Yes→Yes. Spatial-related comparisons have161 No→No,149 Yes→Yes,6 Yes→No,4 No→Yes. Thus equal190 recognized-opening-correct totals are **not merely cancelling T-induced flips**: T leaves the observed recognized opening unchanged case-wise; Spatial changes10 with balanced correctness gains/losses. Applies to320 recognized-opening cases only, not all416 CLOSED questions or complete semantic answer correctness.

Mechanistic boundary: the authored candidate's t0 rule uses the current base only (no previous base), and original GPU controls already require N/T and S/ST identical first token. When Yes/No occupies the first token(s), unchanged opening is therefore expected under this initialization; this observation is not a new implementation failure or proof that the paper's undisclosed original Temporal implementation behaves the same. Later tokens, corrections, other CLOSED labels and OPEN answers can still change. State any claim about lack of first-answer correction in the scope of this candidate and this cohort.

Combined with STEP73: official CLOSED T/ST scores rise while recognized opening decisions do not improve, lexical diagnostic flags account for net literal gain, and later verbose/repetitive text changes. Do not infer semantic/clinical improvement or hallucination mitigation from the official score increase; do not infer all Temporal effects are absent.

Exact output directory `results/step74-review-pack/pack-1795225918749887736/`; pack content SHA256 **e58f9c50faafcfba57ef3c0168d09677a1f65245044f524aa3d4aaf5814a519c**. Files: `summary.json`, `opening_transitions.json`, `review.html`, `cases_for_review.json`, `README.txt`, `provenance.json`, private `private_key.json`. Reviewer-only ZIP `results/step74-review-pack/pack-1795225918749887736-reviewer.zip`, SHA256 **f46e203fe1967d832b22fc84b4004df858c9efa654d81a880e6f6d4628e8d446**. ZIP excludes condition mapping/scores/selection tags and includes only offline HTML, blinded JSON and README. Private key stays on Ariel.

Frozen source now archived at `experiments/step74/step74_review_pack.py`, SHA256 **25f4fd610e36f5cf20299815166193ecc14564285f57141c3dbf74f771e9a6a1**, following full CPU execution/results review. No raw private labels/images/review package committed. The assistant has received the console summary/transitions, not yet the actual73-question review package. **human_ratings_completed=false**; no actual completed human/clinical assessment claimed. Actual browser visual rendering remains to be observed; earlier mock UI tests are not a rendering certificate.

Next: transfer exact reviewer ZIP to Mac and verify its SHA before review/attachment. Open extracted review.html for blind rating or attach the reviewer ZIP for assisted question/reference/image inspection. Do not transfer/open private_key.json for blinded review. Preserve package/ratings hash binding. Review core reference consistency separately from relevance, repetition and additional claims needing verification. Text styles may reveal conditions; disclose imperfect blinding. Analyze random and diagnostic cohorts separately; ideally independent reviewers adjudicate ambiguous cases. No new GPU generation needed. Earlier STEP74 pending notes are historical and superseded.

## CURRENT VERIFIED — STEP73 full CLOSED literal audit complete (two consistent runs)

User supplied selftest PASS, all1061 parent evidence checks,416 CLOSED progress, status **FULL_CLOSED_LITERAL_AUDIT_COMPLETE**, **1664 outputs**, final **STEP73_FULL_CLOSED_LITERAL_AUDIT_COMPLETE**. Latest report `results/step73-score-semantics/audit-1795224508269666951/report.json`; earlier `audit-1795222542059092877/report.json` has the same displayed aggregates. This is repeat analysis of the same frozen outputs, not independent replication. Parent plan **01ab8ca1011ed39fd2c728ea0039f3e3925a3244c7c2b6c3e11103920fef5975**. Original official scores remain unchanged. No new GPU allocation.

| Diagnostic count | Neutral | Spatial | Temporal | ST |
|---|---:|---:|---:|---:|
| Official literal passes /416 |285|285|304|306|
| Whole-word GT matches /416 |266|269|263|262|
| Whole-word GT in first sentence /416 |231|230|233|233|
| Literal pass with no whole-word GT |19|16|41|44|
| Literal pass despite opposite recognized opening (Yes/No GT) |25|24|42|39|
| Recognized opening equals GT, common320-question subset |190|190|190|190|

355 of416 CLOSED labels are Yes/No (180 No,175 Yes);61 are other answer labels.320 questions have recognized leading Yes/No in all four conditions. **Equal correct-opening counts do not establish identical case-wise predictions**; swaps can cancel, and35 Yes/No questions have no recognized opening. Whole-word/first-sentence/leading diagnostics are not corrected clinical accuracy.

Literal paired gain/loss accounting vs Neutral:
- Temporal:27 gains /8 losses /381 ties = **+19 passes (+4.567308 points)**. Mutually exclusive diagnostic categories at the passing endpoint contribute net **+14 substring-only**, **+4 whole-word with opposite opening**, **+1 whole-word only after first sentence**, **0 other**.
- ST:32 gains /11 losses /373 ties = **+21 passes (+5.048077 points)**. Net **+11 substring-only**, **+7 whole-word with opposite opening**, **+3 whole-word only after first sentence**, **0 other**.
- Spatial:9 gains/9 losses, net0; substring-only +1 and other −1.
- ST−Spatial:30/9, net21; substring-only +7, opposite-opening +8, later-sentence +2, other +4.
- ST−Temporal:15/13, net2; substring-only +4, opposite-opening0, later-sentence+1, other−3.

**Interpretation:** the entire net literal-score increase of T/ST over N is accounted for by these flagged lexical/context categories in this transition decomposition. This is accounting under diagnostic rules, **not proof that every flagged response is wrong or that100% of the gain is causally due to a metric artifact**. Substring-only can reflect genuine negation (not); later words can be legitimate explanations/corrections. Moreover substring-only totals rise19→41/44 whereas gain/loss net components are14/11: tied official-pass cases can move categories, so do not confuse marginal counts with transition decomposition.

Whole-word match totals move **266→263/262**, opposite to official passes **285→304/306**. First-sentence matches change only231→233/233; recognized leading-correct counts remain190. Together with confirmed selected substring artifacts (normal/innominate/etc) and repetition, **the positive official CLOSED Temporal-score CIs cannot establish semantic answer improvement or hallucination reduction**. Do not replace original metric results with heuristic “corrected accuracy”; do not assert Temporal has no genuine benefits anywhere.

Frozen audit source now published at `experiments/step73/step73_full_audit.py`, source SHA256 **97112360d3502ff5b928902e29417368695c1d3a60a9372166d372b88594e73d**, after full CPU execution/review. It depends on local unchanged `step72_analyze.py` (published under experiments/step72) and existing frozen STEP71 source/artifacts/private labels/tokenizer. Full raw per_case and provenance remain on Ariel; received evidence is aggregate console, not independent assistant reinspection of every response.

**Next gate:** read-only paired opening transition tables to distinguish equal totals from unchanged answers; question/GT-context manual adjudication with a defined rubric and blinded condition order, distinguishing answer correction, irrelevant GT mention, repeated/unsupported detail and legitimate negation. Representative/random or stratified sampling is needed for prevalence, unlike prior18 selected extremes. Keep official source-comparable metrics separate from secondary diagnostic/manual outcomes. Existing text can be reviewed without new GPU generation. Do not change EOS/cap/decoder or launch another benchmark merely to improve metrics. Earlier full-audit-pending notes are superseded.

## CURRENT VERIFIED — STEP73 selected literal-match audit confirms score artifacts

User supplied **STEP73_SELECTED_LITERAL_MATCH_AUDIT_COMPLETE** and independently recomputed stored scores for six selected CLOSED questions ×4 conditions with GT labels and literal-match contexts. The loading deprecation warning was nonfatal.

- **0006 GT No**: N/S score0; Temporal score1 from **innominate** (first displayed match at char483); ST score1 from **normal** (char310). All begin Yes and have no whole-word No.
- **0179 GT No**: N/S/T0; ST1 from **normal** char214, while still Yes; no whole-word No.
- **0290 GT No**: N/S/T1 from normal/abnormalities; ST0 with no substring. All begin Yes. This is a lexical-score loss without an opening-polarity correction.
- **0044 GT No**: N1 from normal; S0; T/ST1 from normal (T also diagnosing); all begin Yes, no whole-word No.
- **0196 GT Liver**: N/S0; T/ST1 because **liver diseases** appears in a later list of possible splenomegaly causes. Opening answer still says spleen is larger. This demonstrates that word boundaries alone cannot eliminate contextual answer mismatches. Actual question/image not supplied, so do not claim a complete clinical adjudication.
- **0628 GT No**: N/T start No and score1. S starts Yes but score1 from another/not; ST starts Yes and scores0. Bare substring counts not/another/nodes as containing no. A word-boundary exclusion is diagnostic and does not mean all such cases are semantically wrong (not can genuinely negate the queried proposition).

**Conclusion at verified scope:** selected literal-score gains/losses can be caused by unrelated wording and repetition, without correcting the initial answer. This is a failure of using literal scores as semantic accuracy, not a failure to reproduce the official scorer. Original STEP71/72 numerical results remain valid as reported official-metric statistics; **the positive CLOSED Temporal-score CI must not be represented as established semantic/clinical answer improvement**. No full-cohort artifact count or proportion is known yet; do not extrapolate six selected cases. No GPU rerun required.

Next candidate CPU audit `step73_full_audit.py`, source SHA256 **97112360d3502ff5b928902e29417368695c1d3a60a9372166d372b88594e73d**, Library `libfile_2ce7c7ac6f188191b5f927682c1610bf`. Local tests passed for normal/innominate substrings, genuine negation caveat, opposite opening with later standalone GT, background Liver mention, explicit No, symmetric polarity, punctuation and mutually exclusive signed gain/loss accounting. **Actual416-question/1664-output audit pending; new source is not published as verified.**

Candidate depends on unchanged local `step72_analyze.py` SHA e2761e... and uses its full1061 input/sample/log/receipt validation. Recomputes every CLOSED score against stored values using frozen tokenizer/scorer/private labels. Reports GT-answer distribution, per-condition literal/whole-word/first-sentence/leading-polarity diagnostics, and five paired contrast decompositions. Category hierarchy for a literal pass: substring-only; else whole-word with opposite recognized opening; else whole-word only after first sentence; else other. Gain and loss categories sum exactly to raw paired score difference, **lexical accounting rather than causal attribution**. Leading-polarity shared subset is post-output selected and not corrected benchmark accuracy. No alternate diagnostic replaces official metrics. No statistical CIs added for these diagnostics at this stage.

Run from cast-rebuild after transfer:
```bash
(
set -euo pipefail
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.envs/cast-phi/bin/python -B -u step73_full_audit.py selftest
mkdir -p results/step73-score-semantics
.envs/cast-phi/bin/python -B -u step73_full_audit.py analyze \
  2>&1 | tee "results/step73-score-semantics/console-$(date +%Y%m%d-%H%M%S).log"
)
```
Progress every100 CLOSED cases, after full parent evidence checks. New timestamped `results/step73-score-semantics/audit-<ns>/{report.json,per_case.json,provenance.json}`. CPU only, hidden CUDA, no model inference, existing files read-only. Expected marker **STEP73_FULL_CLOSED_LITERAL_AUDIT_COMPLETE**. Raw per_case contains private GT and full generated text and remains on Ariel; GitHub should retain aggregate diagnostic records and reviewed source after actual execution, not indiscriminately mirror private raw labels.

## CURRENT VERIFIED — STEP72 CPU image-cluster analysis complete

User supplied **STEP72_SELFTEST_PASS**, evidence progress through1061, bootstrap10000/10000, status **CPU_ANALYSIS_COMPLETE**, and final **STEP72_CPU_ANALYSIS_COMPLETE**. Actual output `results/step72-output-analysis/analysis-1795221923614346845/report.json`; review cases alongside it. **96 unique image-SHA clusters**,1061 questions; all displayed group contrasts have10000 valid replicates. Seed721; resample entire image clusters, preserving all questions and using question-weighted ratio-of-sums. No new GPU inference.

| Contrast | CLOSED delta [95% CI] points | OPEN delta [95% CI] points |
|---|---:|---:|
| Spatial−Neutral |0.000 [−2.211,2.113]|1.643 [0.162,3.164]|
| Temporal−Neutral |4.567 [1.882,7.426]|−0.926 [−3.593,1.769]|
| ST−Neutral |5.048 [2.342,7.901]|−0.893 [−3.531,1.690]|
| ST−Spatial |5.048 [2.683,7.561]|−2.536 [−5.111,0.042]|
| ST−Temporal |0.481 [−2.118,2.949]|0.033 [−1.715,1.730]|
| Interaction ST−S−T+N |0.481 [−2.427,3.318]|−1.610 [−3.855,0.603]|

Exploratory **marginal percentile95% intervals, no multiplicity adjustment**. CLOSED Temporal improvement and OPEN Spatial improvement have intervals above zero under this procedure. No demonstrated added CLOSED improvement of Spatial beyond Temporal. OPEN ST−S is negative descriptively but its interval **includes zero**; do not claim an established decrease. Neither interaction interval excludes zero; no established synergistic/antagonistic score interaction. OPEN is reference-token recall and CLOSED is substring success, not clinical correctness/hallucination measurement. Intervals do not establish population/external validity or account for method-selection uncertainty.

| Mode | Mean / median tokens | p90 / p95 | cap count |
|---|---:|---:|---:|
| Neutral |64.321 /59|102 /115|0|
| Spatial |64.587 /60|102 /115|0|
| Temporal |123.173 /100|256 /256|162 of1061 (15.27%)|
| ST |121.468 /102|256 /256|142 of1061 (13.38%)|

Paired T−N length mean+58.852, median+39; ST−S mean+56.881, median+38. Thus increased length is not only a mean affected by a few long cases. Cap means no EOS32000 by256, not proof of endless loops or hallucination. Temporal did terminate correctly on899 questions and ST on919. Do not change stop rules/token caps, rerun, or rescore the original benchmark before inspecting actual text/trajectory evidence.

Frozen analysis source now published at `experiments/step72/step72_analyze.py`, SHA256 **e2761ebe44ed77e821e34622362e911c819baa2562470f79465a66084076e5ce**. This follows real CPU execution/result review. The assistant received console-level CLOSED/OPEN effects and overall length summaries, **not the complete report.json, ROI-specific CIs, token-change counts, cap-conditioned results or review_cases.json**. Do not imply those have been inspected. Full files/provenance and original raw STEP71 outputs remain on Ariel.

**Next: CPU/read-only qualitative inspection** of `results/step72-output-analysis/analysis-1795221923614346845/review_cases.json`, especially Temporal/ST cap cases and score-extreme ST−S cases. Inspect repetition, irrelevant continuation, answer changes and EOS behavior; selected examples are diagnostic extremes, not prevalence evidence. Join question/GT context from the private evaluation source before clinical correctness assessment. Preserve original scoring and receipts. No new GPU allocation or inference is needed. Earlier STEP72 pending notes are historical and superseded.


## CURRENT VERIFIED — STEP71 full matched factorial, Job496921

Actual user-supplied completion output was read in full from `붙여넣은 텍스트(1)(20261121-003557).txt` (Library `libfile_ff685961bf948191acb9a749a80c68d4`). Four array workers **COMPLETED 0:0**, elapsed **05:39:50 /05:39:43 /05:39:50 /05:39:43**, nodes **v8/v6/v8/v6**. All four log tails end **STEP71_WORKER_STATUS=GPU_PASS**. Final report **FULL_GPU_VERIFIED**, marker **STEP71_FULL_FACTORIAL_GPU_VERIFIED**, **1061 samples /4244 condition outputs**. Plan SHA256 **01ab8ca1011ed39fd2c728ea0039f3e3925a3244c7c2b6c3e11103920fef5975**. Model-loading FA2 warnings occurred, but no traceback in the supplied completion output; actual final checks passed. No further GPU job submitted.

| Condition | CLOSED n416 | OPEN n645 | Mixed n1061 | Mean tokens | EOS / cap |
|---|---:|---:|---:|---:|---:|
| Neutral |68.509615|42.425467|52.652617|64.321395|1061 /0|
| Spatial |68.509615|44.068878|53.651674|64.587182|1061 /0|
| Temporal |73.076923|41.499346|53.880375|123.173421|899 /162|
| Spatial+Temporal |73.557692|41.532820|54.089226|121.468426|919 /142|

Scores are multiplied by100. CLOSED is GT substring inclusion; OPEN is unique reference-token recall, **not F1**. Mixed combines unlike scores and is **not accuracy**. No clinical correctness/hallucination claim follows.

Descriptive paired effects (points): Spatial−Neutral **CLOSED0, OPEN+1.643411**; Temporal−Neutral **CLOSED+4.567308, OPEN−0.926122**; ST−Spatial **CLOSED+5.048077, OPEN−2.536058**; ST−Temporal **CLOSED+0.480769, OPEN+0.033474**. ST−Neutral **CLOSED+5.048077, OPEN−0.892647, mixed+1.436609**. CLOSED S−N has9 gains/9 losses (398 ties), so zero aggregate difference does not mean identical outputs. CLOSED T−N27/381/8, ST−S30/377/9, ST−T15/388/13. OPEN S−N38/583/24, T−N76/479/90, ST−S77/470/98, ST−T40/568/37 (positive/tie/negative). No uncertainty or significance analysis has yet been performed.

ROI strata remain important: nonempty369 CLOSED N67.479675/S68.292683/T72.357724/ST73.170732; nonempty585 OPEN N43.360843/S44.973378/T41.621786/ST41.573223. Empty47 CLOSED N76.595745/S70.212766/T78.723404/ST76.595745; empty60 OPEN N33.305556/S35.25/T40.305556/ST41.138889. Empty ROI still has a nontrivial intervention because frozen Spatial applies beta3 to remaining visual tokens; do not call this localized ROI suppression. Temporal nearly doubles mean length and introduces162/142 token caps; inspect trajectories/termination before interpreting score changes mechanistically.

The frozen new runner is now archived at `experiments/step71/`; driver SHA256 **67eb04b8ac37609d953bb9b9e26e797c619d818a45f1108ca771a72fbcddc733**; distribution ZIP SHA256 **ea5c005f8c6ac714c9cf4f52cca1c3f0e01555afc89701b73dde298dc9c6a411**. Publication follows actual completed GPU/result review. Raw per-sample outputs, checkpoint data, private GT labels and receipts remain on Ariel; this branch does not contain a full raw evidence mirror. Source dependencies/restoration and evidence scope: `experiments/step71/README.md`.

**Next is CPU-only analysis of existing outputs**, not a new GPU rerun: paired uncertainty with image-level clustering (multiple questions share images), CLOSED/OPEN and ROI strata reported separately; inspect Temporal token caps/response lengths and representative changed answers without treating generic recall as hallucination scoring. Preserve original metrics/receipts and label derived analyses separately. Historical FP32/Eager STEP68 is a different cohort implementation; never pool it with this matched BF16/FA2 experiment. Fixed ROI selection means this isolates spatial/temporal interventions under that selection, not GT-vs-Draft selection or unmodified official CAST reproduction. Earlier STEP71 GPU-pending launch instructions below are historical and superseded.


## CURRENT — STEP70 CPU input audit PASS; STEP71 full matched run prepared, GPU PENDING

User supplied **STEP70_INPUT_AUDIT_STATUS=CPU_PASS** from `results/step70-input-audit/audit-1795184682346197747.json`: **1061 inputs, empty107/nonempty954, failure_count0**, first_10_failures empty. This completes the full input gate following verified STEP69v3 Job496912. It does not establish a full-cohort GPU result.

Next candidate: **STEP71**, 1061 questions × Neutral/Spatial/Temporal/Spatial+Temporal = **4244 condition outputs**, using four one-GPU workers and fixed BF16/actual FA2, existing strict Draft/empty ROI artifacts, max256, tokenizer EOS32000. The first8 questions are the frozen v3 pilot; all32 exact token comparisons and four worker gates must pass before the remaining1053 are processed. Every question also retains native greedy, paired t0, temporal/cache/attention/input identity checks. Non-canary questions have reference_parity.measured=false.

Artifact `CAST_STEP71_Full_Factorial.zip`, ZIP SHA256 **ea5c005f8c6ac714c9cf4f52cca1c3f0e01555afc89701b73dde298dc9c6a411**; `full.py` SHA256 **67eb04b8ac37609d953bb9b9e26e797c619d818a45f1108ca771a72fbcddc733**. Install `CAST-step71-factorial-full/`; output `results/step71-factorial-full/`. Library file ID `libfile_91496c1c87f881918e05911c44691007`. Local stdlib/concurrent-claim/audit-contract/failure-preservation/dispatch tests and Python/Bash syntax passed. **Ariel prepare, new GPU canary and full results remain unobserved; new STEP71 source is not published as verified.** Original STEP69v3 source and evidence remain unchanged.

Atomic question claims, dynamic stealing, one-case CPU tensor cache, immutable per-condition receipts and sample commitments; valid partial conditions can be reused with explicit --resume. Normal four-condition pairs share an allocation; interrupted/resumed pairs can span allocations and record this per condition. First failure/partial evidence is retained. No automatic retry, overwrite, ROI fallback or regenerated proposals. Submission checks original cluster_policy(4), all user jobs inactive, and sbatch --test-only before a four-element array. Final CPU verification rechecks all4244 outputs,1061 paired commitments, four successful latest workers, canary equality, checkpoint bytes, inputs/logs and stop/control evidence before scoring.

**Next commands and completion evidence:** see [STEP71 runbook](docs/STEP71_RUNBOOK.md). Read the current section before historical pending instructions below. Scores retain CLOSED substring/OPEN reference-token recall; this study isolates spatial/temporal effects conditional on fixed ROI selection, not GT-vs-Draft selection, official unmodified CAST reproduction, or hallucination reduction.


## CURRENT verified — STEP69 v3 Job496912 EOS fix and exact-prefix GPU PASS

User supplied all4 Slurm workers **COMPLETED 0:0**, elapsed **4m48s / 2m31s / 4m03s / 1m51s**, nodes v8/v7/v8/v7. Each worker completed8 conditions; **32/32, errors0**, both markers **STEP69_FACTORIAL_PILOT_GPU_VERIFIED** and **STEP69_V3_TOKENIZER_EOS_AND_PREFIX_VERIFIED**. Selection SHA256 **46f01174097fcde28dec52da441bc36ff215f2cdcd414e427436cb2b61d4b020**.

All32 generated sequences matched their preserved v2 reference exactly through the first tokenizer EOS32000 (inclusive), or through the256-token cap when absent. Actual stops **28 EOS /4 cap**, as predicted. Runtime EOS override/restoration, native greedy control, paired first-token/temporal alignment, FA2/cache/receipt and checkpoint-byte checks passed within the frozen pilot's scope. No32007 stop was added. **The stop-only correction is now GPU verified.**

| Condition | n | Mean generated tokens | EOS stops | Token caps | Mean current score ×100 |
|---|---:|---:|---:|---:|---:|
| Neutral |8|62.875|8|0|100|
| Spatial |8|60.375|8|0|100|
| Temporal |8|139.250|6|2|100|
| Spatial+Temporal |8|132.125|6|2|100|

Temporal-only adds76.375 tokens vs Neutral in this pilot; Temporal with Spatial adds71.75 vs Spatial-only. Four cap cases are0004/0025 × Temporal/Spatial+Temporal. These are descriptive paired observations on8 purposively selected technical cases, not population effects or proof of hallucination. All scores remain1 under substring/reference-token-recall metrics; equal scores do not mean equal outputs or no intervention.

**Frozen reviewed source is now published** at [experiments/step69/v3](experiments/step69/v3), driver SHA256 **a266802b42a3339a325be52a3ebb0e25c3354923f1b6d5431482f16ac089cec2**, distribution ZIP SHA256 **9f1340b07c899c5f382361c37fee6e33a2c4d8ace360f00e325f4844df7e539d**. The exact older v2 adapter/job are archived only as immutable reference dependencies, not as recommended current execution code. See release notes for restoration layout and raw-evidence limits.

**Next gate before scaling:** CPU-only actual Processor/input/decoder-case validation across the full1061 existing question/ROI records, keeping at most one case's tensors in memory. Check real zero/nonzero visual-token partitions, crop/shape restrictions, mask/image/selection hashes and declared Draft/skip mapping. Record failures per sample; no automatic fallback or new GPU inference. Then prepare a separate matched full-cohort evaluator; the current v3 driver deliberately hard-codes8 cases and v2 prefix references and must not be naively pointed at1061 questions. No STEP70/full GPU job submitted.



## CURRENT — STEP69 CPU stop audit confirmed; v3 tokenizer-EOS fix prepared, GPU PENDING

User-supplied completed CPU audit **STEP69_STOP_SCORE_AUDIT_COMPLETE**:
- Local model config EOS=2; checkpoint generation-config EOS=2; tokenizer EOS=**32000 <|endoftext|>**; chat-end=**32007 <|end|>**.
- Frozen custom loop reads model.config.eos_token_id and saw no2 in32 trajectories. All32 ran256 tokens. **28/32 contain tokenizer EOS32000 and chat-end32007** before the cap; four contain neither. Raw prefixes confirm post-answer special-token repetition/extra text in examples.
- Cutting before any inspected first boundary changed **zero scores**; all32 remain1.0. Thus continuation is a real termination defect, but these data do NOT support the hypothesis that it caused the score100 ceiling. Four CLOSED items are Yes/No, four OPEN items are imaging modality (X-Ray/MRI/CT); technical purposive selection and permissive score remain interpretation limits.
- Official CAST evaluator was freshly inspected and commit-pinned: [evaluate_slake.py lines342–356](https://github.com/csyifan/CAST/blob/9f709e4dce7aa1812a1dc292ed527766b609199f/evaluate_slake.py#L342), Git blob **885ee045c3935f637e32c9a2edcb3d6b311f347f**. It explicitly supplies **eos_token_id=processor.tokenizer.eos_token_id**, and decoded prediction uses **.strip().strip('.')**. Our custom loop's reliance on model EOS2 omitted this explicit override: this is a local reproduction bug, not evidence of a CAST paper/source discrepancy.
- Public Microsoft [generation_config.json](https://huggingface.co/microsoft/Phi-3.5-vision-instruct/raw/main/generation_config.json) also declares EOS2/pad32000. Do not claim local checkpoint corruption from the config/tokenizer discrepancy. Public model config.json was not retrieved successfully in this inspection.

New candidate **CAST_STEP69_Factorial_Pilot_v3.zip**; ZIP SHA256 **9f1340b07c899c5f382361c37fee6e33a2c4d8ace360f00e325f4844df7e539d**; driver SHA256 **a266802b42a3339a325be52a3ebb0e25c3354923f1b6d5431482f16ac089cec2**. Install `CAST-step69-factorial-pilot-v3/`; output `results/step69-factorial-pilot-v3/`. **CPU local regression passed; Ariel preflight and GPU v3 are not yet observed. New driver source remains unpublished.**

V3 derives EOS from actual Processor and pins32000; **does not add chat-end32007** to the stop set. The unchanged frozen loop/native control read an in-memory model.config EOS shim; original field restored at worker exit, no checkpoint config/source file edits. All four conditions and256-token cap otherwise retained. Official dot-strip decode added. V2 source/results must remain intact for reference.

Preflight verifies preserved v2 source hash **04507ca9...** and selection **1bda5d103e45163596d6929a2dc41fa45336e5c3a01c25c537b348720cec20e7**, identical eight cases and prior processed-input identities, all32 old result receipts; freezes their file hashes and derives expected28 EOS/4 caps. Every v3 condition must **exactly match the corresponding v2 generated token prefix through the first32000 inclusive**, or all256 if absent. This is checked before accepting a new result and again in final validation. Native greedy/t0/cache/FA2 checks remain. Requiring prefix parity is a controlled stop-only test, not a general model-quality claim.

Local tests: syntax/Bash/stdlib selection suite; tokenizer EOS first occurrence including first-token/repeated-EOS cases;32007 and2 do not terminate under32000; token-cap case; invalid EOS rejection; wrong/trailing/early prefix and stop-flag rejection; changed v2 reference-file rejection; execution of actual frozen EOS-reader AST before/after runtime shim (2→32000). No local torch runtime exists, so Ariel CPU tensor/Processor preflight is still required. No v3 GPU job has been submitted here.

Next from cast-rebuild, after verified v3 extraction:
```bash
.envs/cast-phi/bin/python -B -u CAST-step69-factorial-pilot-v3/pilot.py selftest
.envs/cast-phi/bin/python -B -u CAST-step69-factorial-pilot-v3/pilot.py preflight
.envs/cast-phi/bin/python -B -u CAST-step69-factorial-pilot-v3/pilot.py submit
squeue -u "$USER" -o "%.18i %.28j %.12T %.24R"
.envs/cast-phi/bin/python -B -u CAST-step69-factorial-pilot-v3/pilot.py status
.envs/cast-phi/bin/python -B -u CAST-step69-factorial-pilot-v3/pilot.py verify
```
Preflight should emit STEP69_V2_REFERENCE_PREFIX_PASS with derived counts. Collect new Job ID and all4 accounting status/exit rows, slurm logs and final evidence. Additional final marker **STEP69_V3_TOKENIZER_EOS_AND_PREFIX_VERIFIED**. Expected efficiency gain from early termination is not measured yet. Only after GPU review/prefix verification consider publishing frozen new source and expanding the matched study. Do not rerun or rewrite earlier historical1061 metrics under a new stopping rule without a separately labeled analysis.



## Latest observed — STEP69 v2 Job496886 technical GPU PASS; stopping/scoring audit pending

User supplied the actual v2 completion output in an attachment; it has now been read. **496886_0..3 COMPLETED (0:0)**, elapsed **6m06s / 6m40s / 8m56s / 6m08s**, nodes v8/v12/v8/v8. All four workers **GPU_PASS, 8 condition completions each**, total **32/32**, errors0, no awaiting receipts. Final marker **STEP69_FACTORIAL_PILOT_GPU_VERIFIED** and selection identity **1bda5d103e45163596d6929a2dc41fa45336e5c3a01c25c537b348720cec20e7**. The prefix_length integration failure in Job496880 was overcome.

Important anomaly requiring review: **every one of the32 trajectories used256 tokens and eos_reached=false; every stored score=1.0; all paired score contrasts/interaction=0**. This is not evidence of100% clinical accuracy, equivalent trajectories, no decoding intervention, or a successful performance benchmark. Metrics are CLOSED substring and OPEN reference-token recall, potentially saturated by long responses. Supplied log tails show the token32007 predicted as conditional/unconditional argmax at one point while generation continued; this alone is not proof of an incorrect stop rule, especially for temporal output where selected token can differ. Inspect the actual generated token IDs and model/config/tokenizer/generation-config stop definitions before assigning cause.

Technical checks cover real BF16/FA2 paths, native cached shadow, independent caches, neutral-vs-unpatched greedy and temporal alignment as implemented; they do not prove the custom decoder matches the checkpoint's full intended stopping policy. **Hold new driver source promotion/full expansion until stopping/decoding semantics and score saturation are reviewed.** Keep v2 source/results unchanged; no rerun is currently necessary for the CPU audit.

Next read-only step: compare model-config, generation-config and tokenizer EOS/special token IDs; locate them in each stored generated_ids; inspect escaped raw decoded prefixes and first assistant-turn boundary without using labels. Then recompute current scorer on appropriate output boundaries only after the stop policy is justified. Preserve original outputs/scores and record any changed scoring as a separate analysis. Do not silently replace successful raw receipts or classify the current technical PASS as a general quality PASS.


## CURRENT: STEP69 v1 failed; v2 decoder-case contract fix prepared (GPU PENDING)

Actual user Slurm evidence: array **496880_0..3 all FAILED (1:0)** after **12/13/24/11 seconds**, nodes v8/v12/v8/v8. Each loaded checkpoint/model and then failed on its first Neutral condition in frozen STEP64D `run_case()` at `case['prefix_length']`. Worker first sample IDs 0004/0015/0025/0031. Final status **0/32 completions, four ERROR reports, no awaiting receipts**. `verify` correctly refused the failed pilot. The FA2 CPU-initialization warning is not the observed exception cause. No decoder forward/token generation was reached in these attempts.

**Root cause is the newly authored adapter schema:** preflight stored prefix_length in `selection.inputs`, but worker passed the smaller cohort entry from `selection.cases` to the frozen decoder. This was an adapter omission, not evidence of an upstream model/FA2 failure. Original v1 outputs/logs at `results/step69-factorial-pilot/` and original source `CAST-step69-factorial-pilot/` must be preserved.

New artifact **CAST_STEP69_Factorial_Pilot_v2.zip**, ZIP SHA256 **da3ad0e7a0d119b189dbe55d065b9d64556cab566e84b3d46ddfd5eb27e515da**, driver SHA256 **04507ca9eb20206c0cff46a07552d25ae59a52d06ac8fa99ab4ef3254985302d**. New install `CAST-step69-factorial-pilot-v2/`, new output `results/step69-factorial-pilot-v2/`, job name cast69-factorial-v2. V2 is not a resume of v1 and does not alter its source or frozen experiment manifest.

Fix: normalize decoder cases using processed input identity (id/image SHA/ROI SHA/prefix_length); preflight stores the full normalized case. Check all literal case fields used by frozen run_case/native_greedy via AST; repeat before GPU model loading and at the run_case call boundary. No frozen decoder/attention/score/ROI-method changes. Conditions, 8 distinct-image balanced questions, four workers, max256-token cap and evidence checks remain unchanged.

Local checks passed: Python/Bash syntax; original stdlib tests; literal-case contracts **d.py: id/image_sha256/prefix_length/roi_sha256**, **zero.py: id**; reproduced original KeyError using the actual frozen decoder's first guard expression, then passed it with normalized case; rejected missing prefix, mismatched prefix, invalid length and image identity. **Actual Ariel CPU Processor/tensor preflight and GPU re-execution remain pending. New driver source is NOT published as verified.**

Next commands from cast-rebuild after v2 ZIP hash-check/extraction:
```bash
.envs/cast-phi/bin/python -B -u CAST-step69-factorial-pilot-v2/pilot.py selftest
.envs/cast-phi/bin/python -B -u CAST-step69-factorial-pilot-v2/pilot.py preflight
.envs/cast-phi/bin/python -B -u CAST-step69-factorial-pilot-v2/pilot.py submit
squeue -u "$USER" -o "%.18i %.28j %.12T %.24R"
.envs/cast-phi/bin/python -B -u CAST-step69-factorial-pilot-v2/pilot.py status
.envs/cast-phi/bin/python -B -u CAST-step69-factorial-pilot-v2/pilot.py verify
```
Require `STEP69_DECODER_INPUT_CONTRACT_PASS` and `STEP69_PREFLIGHT_PASS` before submission. Collect returned Job ID, all four accounting State/ExitCode rows and job stdout/stderr before result promotion; final marker remains STEP69_FACTORIAL_PILOT_GPU_VERIFIED only after actual technical/receipt/native/t0 checks and scoring. Earlier v1 launch instructions are historical; do not retry v1 or use its --resume for this fix.


## Latest completed analysis — historical ROI-stratified paired scores

Empty ROI (107): CLOSED +6.38 points, OPEN +8.25; mixed +7.43. Nonempty ROI (954): CLOSED +5.15, OPEN -2.92; mixed +0.20. Empty-ROI questions contribute about **80.67% of the overall net mixed-score gain** (arithmetic accounting, not causal attribution).
This does not prove ROI grounding or hallucination mitigation. Do not apply the later beta-only explanation to the historical ROI-only-alpha implementation. Detailed values/limits: [paired metrics](experiments/step68/PAIRED_METRICS.md).
Historical aggregation and ROI stratification are complete. Next gate is a small controlled BF16/actual FA2 end-to-end pilot with matched Neutral / Spatial-only / Temporal-only / Spatial+Temporal; source integration and verification precede new full inference. No new job submitted. Earlier ROI-stratification-pending notes are superseded.


## Latest metrics — STEP68 paired aggregation complete

The 1061-question paired historical cohort has been scored. CLOSED substring success: **67.55 → 72.84 (+5.29 points; n=416)**. OPEN reference-token recall: **44.01 → 42.13 (-1.88 points; n=645)**. Overall mixed score: **53.24 → 54.17 (+0.93 points)**. ST-higher/tie/Neutral-higher: CLOSED 30/378/8; OPEN 66/494/85; overall 96/872/93.
**OPEN is token-set recall, not F1; CLOSED is substring inclusion, not strict semantic accuracy.** No hallucination-reduction claim follows from these scores. Historical FP32/Eager and joint spatial+temporal caveats remain.
Complete semantics, exact values, limits and next ROI-stratification step: [paired metric record](experiments/step68/PAIRED_METRICS.md). This supersedes earlier 'aggregation pending' notes; ROI-stratified metrics remain pending.


## CURRENT verified milestone — STEP68 Neutral resume, GPU Job 496821

User supplied actual Slurm accounting, all four worker logs and successful final verification. Array workers 0/1/2/3: **COMPLETED 0:0**; elapsed **00:53:42 / 00:52:52 / 00:50:27 / 00:01:24**; nodes **ariel-v8 / ariel-v8 / ariel-v12 / ariel-v8**. New Neutral completions **39 + 27 + 35 + 0 = 101**, each worker failed=0, all finished. Worker 3's zero completions are not failure; this run did not distribute useful work evenly across four workers. Do not claim fourfold speedup or four distinct GPU nodes.

Final output **STEP68_NEUTRAL_RESUME_VERIFIED** confirms selected 101/101 valid new completions, no batch failures, four successful finished worker reports, unchanged pre-existing completion receipt bytes, no unexpected new completions, full receipt validation without invalid/extra entries, and both paper cohorts complete. Valid totals: **paper-neutral 1061; paper-spatial-temporal 1061; public-auto 529; public-null 352** (3003 total). Public missing work remains 532/709, excluded from this resume.

Frozen reviewed code is now released at [experiments/step68/resume.py](experiments/step68/resume.py) and [experiments/step68/job.sh](experiments/step68/job.sh); source SHA256 **4b59af7783d281fd7a88e243d09c531302c42fbad4ef395a09f0f3f9fedfe5ff**, original distribution ZIP SHA256 **ab18e878d1dceb7a465ec4bee1556bc957e53659cc8d1b5b7297d26aba3ac861**. Evidence/protocol and source-layout caveat: [experiments/step68/README.md](experiments/step68/README.md). Release follows completed GPU/result review; no original STEP60C runner/model code was changed.

**Next: CPU-only paired score aggregation of the 1061 identical sample IDs**, first exposing the exact normalize_score implementation and score scale; report each answer_type and overall with paired deltas/win-tie-loss. Then stratify by 954 selected/nonempty ROI versus 107 empty-ROI questions using the existing audited manifest/actual input mapping, without recomputing masks or inference. Preserve full results. A complete four-condition merge is still inappropriate because public paths remain incomplete.

**Scientific boundary:** historical FP32/Eager neutral vs old ROI-only-alpha spatial+temporal candidate. Both interventions change jointly; the old candidate lacks separate non-ROI beta=3.0. This cohort is not the later BF16/FA2 candidate and not a matched official-source causal benchmark. Do not infer published CAST reproduction or hallucination reduction from completion or generic VQA scores alone. Earlier 'resume pending' sections are historical and superseded by this milestone.


> **Last documented:** 2026-11-20 (Asia/Seoul)  
> **Project:** MICCAI 2026 CAST reproduction and investigation of the differences between its paper and public implementation  
> **GitHub branch:** `paper_vs_open-source` (separate from `main`)  
> **Status:** STEP 61, 62, 63 verified at their stated scope; STEP 64A multimodal GPU audit **CONFIRMED (Job 495057)** in the stated structural scope. **New source is released only after GPU validation and final review; STEP64C Projection Shape diagnostic is now frozen and published.**

**NEW CHAT / NEW RESEARCHER: Start with [docs/CONTINUATION.md](docs/CONTINUATION.md), then [docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md).** This branch is the durable project handoff. Do **not** assume a locally existing Ariel script was uploaded simply because the path is documented. To get the current operational state, check Slurm and the reports as directed below.

**Persistent user operating rules:** [docs/OPERATING_RULES.md](docs/OPERATING_RULES.md) — mandatory completion-result commands, validated-milestone GitHub updates, complete handoff records, up to four concurrent GPUs, and no user-imposed runtime cap.

## 1. Assignment and primary research question

Professor-assigned task: **Compare CAST's paper claims with the author's published open-source implementation, identify discrepancies, implement a minimally modified paper-aligned version, and evaluate how the discrepancies affect SLAKE performance.** This is *not* a request to train a new model.

Keep three concepts strictly separate:
1. **Official-source fidelity:** What does the unmodified author source specify? If it cannot run as written with the released processor, document required compatibility patches separately.
2. **Paper-aligned candidate implementation:** Keep the official evaluation architecture wherever feasible; change only details required by the published method; distinguish an interpretation of an ambiguous paper specification from proven original author behavior.
3. **Controlled causal ablations:** Attribute differences to ROI Selection, Attention Suppression, or Temporal Contrast with the checkpoint, precision, backend, processor, input, decoding settings and metrics held constant.

Reference links:
- [CAST official GitHub](https://github.com/csyifan/CAST)
- [Official SLAKE evaluator](https://github.com/csyifan/CAST/blob/main/evaluate_slake.py)
- [Official MIMIC evaluator](https://github.com/csyifan/CAST/blob/main/evaluate_mimic.py)
- [ARegionCD reference implementation](https://github.com/ecoxial2007/ARegionCD)
- Phi-3.5-vision-instruct base and Phi-3.5V-Med LoRA used in the Ariel run (exact local checkpoints, revisions and hashes are recorded/checked in local plans and reports).

**Source-fidelity caveat:** Official `evaluate_slake.py` explicitly loads the model with `torch_dtype=torch.bfloat16` and `_attn_implementation='flash_attention_2'`. This was also **dynamically verified** in STEP 63 for the installed Phi-3.5V model. Do not call FP32/Eager an "official" execution.

## 2. Suspected paper/source discrepancies

| Factor | Public source path / observation | Paper-aligned target | Current evidence |
|---|---|---|---|
| **ROI Selection** | Public selection path accesses the dataset **GT answer text** to rank candidate masks (this is distinct from a GT ROI mask). | Produce a **Draft Answer** from image + question without GT, then select among the **same cached MedSAM3 candidate masks**. | Previous STEP 52 / 60B audits; full performance attribution pending. |
| **Spatial Attention Suppression** | Public mask construction uses 0.01 on highlighted positions and 3.0 elsewhere as a **2D mask** passed through Phi FlashAttention2. | Ensure weights truly act on **attention scores**, with ROI / non-ROI visual-token scope and text unaffected, unless the original paper/source establishes otherwise. | STEP 61 CPU candidate audit, STEP 62 FP32/Eager mechanistic GPU test, STEP 63 Official BF16/FA2 structural GPU test. |
| **Temporal Contrast** | Not found on Official SLAKE evaluation generation path in the inspected public source. | Apply paper's temporal logit correction after CFG: `l_final(t) = 1.0*l_CFG(t) - 0.5*l_CFG(t-1)`; define first-step behavior and token alignment explicitly. | STEP 53/59 candidate implementation exists locally; final controlled performance validation pending. |
| **Processor** | Official evaluator asks for ROI-specific processor kwargs/fields absent from stock Phi Processor. | Retain author's processor call interface; document minimal ARegionCD-derived compatibility substitution and prove token/highlight alignment. | STEP 57 compatibility audit and STEP 62/64A local processor path. |
| **Evaluation/score accounting** | Potential inconsistencies in overall aggregation and exact reproducer setup. | Match dataset split, 1,061 SLAKE evaluation samples where applicable, decoding limits, metrics, checkpoints, and preprocessing. | Audit before final comparisons. |

### Spatial operator currently validated only as a *candidate*

In STEP 61/62 the proposed unconditional-branch additive bias was:
```text
valid ROI visual key:         + log(0.01)
valid non-ROI visual key:     + log(3.0)
text / other valid key:          0
padding / blocked key:       preserve blocking
conditional branch:          unchanged
```
This is a **specific proposed reading of the paper**, not proof that the authors used exactly this token partition. Original STEP 59/60C paper-style path applied ROI-only `log(0.01)` and **did not implement separate beta=3.0**: do not present it as a complete paper-aligned performance measurement. Prior user decision: do **not** add an unrelated beta=1 comparator solely for its own sake.

## 3. Critical verified findings — with boundaries

### STEP 61 — CPU unit audit (passed)
Eight named tests passed, including conditional unchanged, unconditional ROI/non-ROI bias, no generated-text-key modification, input validation, padding/position preservation, text highlights excluded, expected softmax direction, and degenerate ROI/non-ROI partition. Local source: `CAST-step61-paper-audit/step61_spatial.py`. This does **not** validate FA2.

### STEP 62 — model-level mechanistic GPU audit (passed)
- Ariel Slurm Job **494996**, sample `slake-en-test-0318`.
- **FP32 / Eager** on NVIDIA RTX A5000, 32 decoder layers, 1 generation-token step; 129 ROI visual tokens and 2,380 non-ROI visual tokens.
- Conditional mask unchanged at all 32 layers; unconditional mask changed at all 32; padding mask and position IDs equal across branches; GT answer / dataset annotations not passed to the decoder.
- Same-score softmax comparisons recorded a ROI-mass decrease and non-ROI visual mass increase in **some heads**. Beware that strict head-count comparisons can count float roundoff; measure deltas with tolerances before strong magnitude claims.
- Max absolute branch logits delta **1.2394787073135376**; both argmax token IDs **3869**; peak GPU allocation **21.252 GiB**.
- Report: `results/step62-phi-audit/step62-494996.json`. **Mechanistic test only, not official/paper reproduction and not BF16/FA2 verification.**
- Initial STEP 62 launch (Job 494678) hung due to incorrect SHA256 iterator EOF sentinel `''` vs `b''`; canceled. Subsequent fixed script passed: `CAST-step62-phi-probe/step62_probe_fixed.py`. Preserve this incident as an anti-regression check.

### STEP 63 — public-path structural GPU audit (confirmed)
- Ariel Slurm Job **495028**, **BF16 / FlashAttention2**, torch 2.3.0+cu121, transformers 4.43.0, RTX A5000; 32 FA2 layers.
- **Text-only, positive-mask structural test**, not actual SLAKE image/ROI evaluation.
- Weighted mask of shape `[2,8]`, values `0.01..3.0`, all positive, reached first FA2 layer as **`None`**.
- With identical token inputs and controlled positions, **max/mean logits delta = 0.0**; both argmax token IDs 32007.
- Nonbinary weighted mask changed generated `position_ids` for one branch; `generate()` raised the Phi FA2 padding-side guard `ValueError` despite tokenizer configured left-padding. The actual issue is nonbinary mask semantics, not evidence that the tokenizer was right-padded.
- Five structural checks all true; `status=CONFIRMED`. Report `results/step63-official/step63-495028.json`.
- **Do not infer** from a text-only test that all multimodal Official CAST runs behave identically. STEP 64A exists to test that boundary.

### STEP 64A — real SLAKE multimodal Official-path probe (**GPU CONFIRMED**)
- Actual **GPU Job 495057**, sample `slake-en-test-0318`; CPU preflight PASS after correcting the processor import to `from repro.phase2_common import load_processor`.
- BF16 / **actual `flash_attention_2`**, NVIDIA RTX A5000, **32/32 FA2 layers** called; GPU peak allocated **9.489 GiB**. Sequence length **2,527**; negative image tokens **2,509**, highlighted ROI tokens **129**; image crops `[1,17,3,336,336]`. Weighted mask `[2,2527]` float32 with **no zeros**, values approximately `0.01…3.0`.
- First FA2 layer received `attention_mask=None`. With identical inputs and **explicitly fixed position IDs**, branch max/mean logits difference **0.0**, argmax **[3869,3869]**. **Observed: no effect from the positive mask weights on logits in this controlled direct-forward probe.**
- Preparation of generation position IDs differed between branches: **2,527/2,527** unconditional positions mismatched the binary-mask baseline (conditional 0 mismatches); example first 12 unconditional IDs `[2,5,8,...,35]`, last position **7193** instead of **2526**. Standard `model.generate` path raised `ValueError` mentioning `padding_side='right'` (nonbinary-mask guard; not proof tokenizer used actual right-padding).
- Six checks true and `STEP64A_STATUS=CONFIRMED`; JSON: `results/step64a-official/step64a-495057.json`; stdout/stderr: `results/step64a-official/slurm-495057.{out,err}`. Error JSON list was empty; `generate` failure was **expected and separately captured**. Job exit code from `sacct` was **not supplied**, so do not claim accounting-confirmed exit=0.
- **Boundary:** Structural Official-style path using a cached strict ROI and **ARegionCD-derived processor compatibility substitution**; no re-execution of author's GT-answer ROI Selection, no full Official SLAKE generate evaluation. This confirms the STEP63 structural issue in a **multimodal** test, not full performance or exact unmodified Official evaluation.
- **Release gate (new evidence):** Ariel reported the final `CAST-step64a-official/probe.py` SHA256 as `61594d6192088ffcf932475cc740948e8be06f70487d909f464864dec85c8c2c`, successful `py_compile`, and a reread of `step64a-495057.json` with `status=CONFIRMED`, all six checks true and **0** top-level errors. **Slurm `sacct` could not connect to accounting DB** (`ariel-master:6819` timeout); this is *not* proof of a failed job and not a verified exit code. Uploaded source **file contents were reviewed and SHA-matched**: [frozen STEP64A probe](experiments/step64a/probe.py), [source/evidence notes](experiments/step64a/README.md). The source is committed unchanged; its stale descriptive loader field is documented in the evidence notes. Do not rerun GPU just because `sacct` is temporarily unavailable.

### STEP 64B — BF16/FA2 augmented-QK bias kernel probe (**GPU_PASS**)
- **Job 495099** on NVIDIA RTX A5000 / **FlashAttention2 2.5.8**: source SHA256 `1acde6b58605b9e2626c692deb77a1b856347c28f6673b6958180b37e2515ba9`; **4/4 synthetic QKV GPU tests PASS**, no errors, 7/7 stage markers, peak allocation `0.031 GiB`. Actual GPU exit accounting code not supplied.
- **Published verified source:** [`experiments/step64b/probe.py`](experiments/step64b/probe.py), exact source Git Blob SHA1 `8fcab7991eb4bbd7fb0a47dc56c99ee8f0cc89a6`, [complete scope and method notes](experiments/step64b/README.md). No extra file requested after GPU PASS; committed unmodified verified source.
- Mathematical method: augment head dimension **96 → 104**; `Q'=[sqrt(104/96)Q,sqrt(104),0...]`, `K'=[K,log(w_key),0...]`, `V'=[V,0...]`. Using unchanged real FA2 kernel gives intended additive key bias in the dot-product score, with BF16 rounding.
- **Measured max/mean errors vs FP32 reference:** MHA prefill **0.004936 / 0.000138**, MHA 1-token decode **0.000370 / 0.0000746**, GQA prefill **0.004276 / 0.000176**, varlen unpadded **0.004240 / 0.000186**.
- **Scope limit:** these are synthetic Q/K/V kernel tests; **not** the Phi-3.5V model's projection, RoPE, per-token ROI mapping, KV cache, Official/CAST inference, or SLAKE metric verification. ROI/non-ROI probability mass checks were computed from explicit FP32 reference probabilities, while FA2 numerical outputs were tested against that reference; no FA2 internal attention matrix was captured.
- **Next STEP64C:** integrate an auditable **BF16/actual FA2** ROI bias in the Phi-3.5V unconditional Attention path, preserving source structure and correct RoPE/KV cache/positions/padding; validate on real SLAKE image before any full inference.

### STEP 64C — real-Phi BF16/FA2 model-integration probe (**GPU pending**)

- **Prepared local experiment only; source NOT committed yet.** Artifact `step64c_phi_fa2_probe.py` (Ariel destination `CAST-step64c-phi-fa2/probe.py`), authored SHA256 `06ba8c48ec10f6e13b0d3a3e58ca4eee59b923b8e6e7aad7a7d1b5f74f2bd142`. Local Python syntax and standalone CPU float64 QK identity tests pass (maximum identity error ~1.78e-15); **Ariel CPU preflight and actual GPU execution not yet performed**.
- Loads exactly the same real SLAKE sample `slake-en-test-0318`, model/LoRA plan and ARegionCD-derived processor compatibility loader as STEP64A; uses explicit binary attention mask and shared position IDs.
- Patch point: `Phi3FlashAttention2._flash_attention_forward`, **after** original QKV projection, RoPE, and KV cache updates. Neutral branch calls original function unchanged; paper-candidate weighted branch augments Q/K/V from 96→104 and passes explicit softmax scale to the same real FA2 function. Key partition: negative image-token placeholders & ROI highlight = 0.01; remaining negative image placeholders = 3.0; textual positions = 1.0.
- GPU tests planned: 32-layer native FA2/neutral parity, 32-layer augmented FA2 calls, nonzero modified branch logits, first-layer real post-RoPE QKV vs FP32 explicit score-bias reference, reference-only ROI/nonROI attention mass direction, one-token cached decode, cache length, cache-vs-full-recomputation logits parity.
- **Important:** Layer-0 reference mass is calculated from FP32 reference attention, **not read from the FA2 kernel**. This is a **single sample / single decode token integration probe**, not end-to-end CAST generation or a full performance comparison. If GPU report identifies bugs or unacceptable error, revise and rerun before GitHub code promotion.

### STEP 64C v3 — diagnostic release **GPU_NATIVE_CACHE_DRIFT_CONFIRMED** (Job 495424)
- **GPU completed** (`COMPLETED`, `0:0`, 1m06s), NVIDIA RTX A5000, single real SLAKE image `slake-en-test-0318`. **18/20 checks passed**, two strict Cache-vs-Full parity checks remain **failed**; source frozen with SHA256 `b3dff3cab702db060cb943e9135c52280632e25e9faa7e13b73978087689874e`.
- **Published reviewed diagnostic:** [`experiments/step64c/probe_v3.py`](experiments/step64c/probe_v3.py), [detailed release limits](experiments/step64c/README.md). Exact Git Blob SHA1 `0c3cbbb755840b2b1abae97418be70fbb3a2b02b` checked against local file. **Not a complete CAST decoding/inference implementation.**
- All 32 text FA2 layers: neutral head_dim `96`, weighted head_dim `104`, separate 24 visual FA2 calls head_dim `64`; unpatched/neutral wrapper logits exactly equal, weighted prefill max logit change `1.3125`; cached next token max change `1.125`; cache key length advances `2527→2528`.
- **Strict Cache/Full parity still fails even for native unpatched model**: native and neutral have identical max/mean logits drift `0.375/0.068097`; weighted has `0.250/0.043118`; all three retain argmax `29892`. First-layer mean last-token attention output drift `0.000014` neutral/`0.000012` weighted, growing to `0.008862`/`0.007740` by layer 31; first mean above 0.001 at layer 8 in both. **Cause not yet isolated to numerical precision/FA2/cache design**, and cannot claim strict equality.
- **Next:** before paper-vs-official accuracy, build a controlled small multi-token paired **cached Conditional/Unconditional CFG decoder** using the same model, masks, token step, and actual FA2. Optional native Cache/Full numerical study from layer 0 remains separate. **Keep this STEP64C diagnostic frozen**.

## Latest verified — STEP64C Projection Shape Control (GPU Job 495526)

**Ariel Job 495526:** Slurm `COMPLETED (0:0)`, 2m14s, 9/9 stages and 8/8 diagnostic checks passed, GPU peak **10.723 GiB**. Exact source SHA256 **`5bf26619d4ecd70852d4645dcfce9d16d00e34634db904576971a26ff220bc57`**, Git Blob SHA1 **`6c4451a0883e21ba3c3ffe9f67750dea80a0ec7e`**.

**Validated file:** [`experiments/step64c/projection_shape_probe.py`](experiments/step64c/projection_shape_probe.py). [Evidence, protocol and limits](experiments/step64c/PROJECTION_SHAPE.md). Report on Ariel: `results/step64c-projection-shape/step64c-proj-495526.json`.

Under a **controlled experimental Full-Recompute intervention**, the final token's QKV Projection is recomputed with the same **one-token input shape** as Cached Decode (entire original LoRA/base projection module). **Layer-0 QKV max error fell 0.015625 → 0**, while Cached vs experimental Full next-token logits errors fell **max 0.375 → 0.250** (33.33%) and **mean 0.0680967 → 0.0281727** (58.63%). This now passes the predeclared **max≤0.30, mean≤0.035** criteria **for this one sample/token**. All earlier tokens' QKV projections remain unchanged; hooks restore the untouched Full model output.

**Important:** This does **not** repair native, unmodified Phi's Cache/Full discrepancy. Native remains **max 0.375 / mean 0.0680967**, and *even experimental Full is not bitwise equal* (`0.250/0.0281727`). At layers 8 and 31, QKV max difference is still 0.0625; downstream numerical/path effects may persist. This is a successful **mechanistic causal probe**, not a released CAST model implementation or full-evaluation pass.

**Next controlled decision:** verify shape-dependent QKV and residual error on additional real SLAKE samples/decoding steps, then proceed to independently cached Conditional/Unconditional spatial decoding with strict alignment and a native baseline; **do not** silently alter the Official BF16/FA2 production path or call a one-token numerical tolerance pass general equivalence.

## 4. Historical work not to mislabel

- **STEP 60B:** selection manifest reportedly completed at **1,061 records**; local `results/step60b-selection/` and `full_roi_manifest.jsonl`, verify full manifests/receipts before reuse.
- **STEP 60C:** prior 4-GPU evaluation array was **user-canceled** because public vs paper paths were confounded by precision/backend and incomplete method fidelity. Partial outputs remain under `results/step60c-full-256-slurmfix/`; **do not compare their accuracies causally**.
- Previous reported per-path counts: paper-spatial-temporal **1,061/1,061**, paper-neutral **843/1,061**, public-auto **447/1,061**, public-null **265/1,061** (recorded historical counts, not a live status).
- Old "paper-spatial-temporal" used **FP32/Eager, Draft ROI, ROI-only alpha bias (no beta=3 non-ROI), and temporal**. Public run used **BF16/FA2** with documented compatibility/guard patches. This is **not** a matched paper-vs-open-source benchmark.
- Other worktrees and STEP 49–59 are described in [experiment log](docs/EXPERIMENT_LOG.md).

## 5. Experimental comparison design

**Primary design target (subject to engineering feasibility):**
- Official-source fidelity baseline: follow published BF16/FlashAttention2 code; record every compatibility patch explicitly rather than silently changing algorithm.
- Paper-aligned: **same model/LoRA, BF16, actual FA2 backend, processor/input construction, candidate proposals, token budget, metric and dataset**; modify only the paper/source-discrepant steps.
- If exact ROI bias cannot be realized by the installed FA2 kernel, **do not label Eager or another kernel as FA2**. Investigate an explicit alternative or report a BF16/Eager controlled study **separately**, not as exact Official parity.
- Controlled factorial design: ROI target `GT answer / Draft answer` × Attention `public behavior / verified paper candidate` × Temporal `off/on` (up to 8 conditions when both levels can run in the **same backend/precision**). Preserve candidate masks and sample IDs across conditions; include interaction effects and per-sample paired outputs.
- The term "annotation-free" must apply to the **whole path**. GT may be used for scoring, never for draft generation, proposal ranking, decoder inputs or hidden shortcuts in the paper-aligned strict run.
- Keep a small 1-GPU multimodal audit/pilot before any 1,061-sample full run. Verify exact per-token behavior and output parity where expected.

## 6. Ariel infrastructure and paths

- **Ariel working directory**: `/nas2/data/janthonio03/maip/cast-rebuild`. Shell commands assume this is `$PWD`; do not introduce a `ROOT` variable, prefix files with `~/`, or move paths unexpectedly.
- **Python**: `.envs/cast-phi/bin/python` (Python 3.11; system `python3` is not this environment).
- **Hardware**: ariel-v6 to ariel-v12 **only**, 1 GPU per exploratory job, RTX A5000-class 24 GiB observed; partition `batch_ugrad`; prefer first feasible available **allowed** node. Do **not** use `--nodes=1 --nodelist='ariel-v[6-12]'`: on this cluster it led Slurm to require 7 nodes. Use dynamically computed `--exclude` for non-allowed nodes, or an administrator-confirmed compatible node feature.
- **Typical Slurm resources**: `--gres=gpu:normal:1 --cpus-per-gpu=8 --mem-per-gpu=32G` when eligible; adjust walltime for audit scale and QoS.
- **Progress reporting is mandatory with future GPU experiment code**: supplied command must show job state, completed vs total records or named steps, remaining work, failure counts, recent throughput and ETA **when meaningful**, stdout/stderr and output report paths. Use unbuffered `python -u`, emit flushable `STEPxx_STAGE` markers; an N-stage counter is **not** a fraction of elapsed time.
- **No additional full-evaluation GPU submissions** without confirming a small pilot, resource feasibility and user's intended comparison design.
- **Server root is not itself a Git repository**. Code lives in several nested worktrees:
  - `CAST-repro/` (historical base)
  - `CAST-spatial-step51/`
  - `CAST-step59-eval/`
  - `CAST-step60c-eval/` — contains `repro/phase2_common.py`, `repro/step53_inputs.py`, `repro/step59_paper.py`, etc.
  - `CAST-step61-paper-audit/`, `CAST-step62-phi-probe/`, `CAST-step63-official/`, `CAST-step64a-official/` (standalone local audit directories)
- Do not assume this GitHub branch is checked out in any of those worktrees; this is a separate GitHub research repository until explicitly cloned/pulled.

## 7. GitHub governance — mandatory release gate

**User instruction:** **Do not commit/push experiment source code immediately after writing it.** Source code may be added to this branch **only after**:
1. CPU syntax/unit tests and source/processor/checkpoint validation pass.
2. Intended **actual GPU dynamic verification** finishes (report + stdout/stderr reviewed, with Slurm accounting checked when available); if `sacct` is unavailable, explicitly record the unknown accounting exit instead of claiming it was observed. Experiments that only test CPU behavior must be labeled as such.
3. Scientific validity and source fidelity are reviewed (dtype/backend actually observed; no accidental GT leakage; positional/padding behavior; same-input controls and expected invariants).
4. No additional code modification is judged necessary for the release candidate.
5. Version is frozen: record exact source SHA256, dependency versions, model/LoRA hashes or manifest IDs, Slurm Job IDs, immutable report/evidence pointer, and a concise Official-vs-modified diff rationale.

Documentation may be updated while experiments are underway; **unverified source stays on Ariel and does not enter the GitHub branch.** Never upload model weights, large images, medical datasets, user/secret tokens, private file contents, or raw personally sensitive logs. Preserve external licenses and provenance; do not silently vendor/copy the entire Official CAST or ARegionCD repository.

**Current branch code-publication status:** frozen GPU-verified source is archived for [STEP64A](experiments/step64a/probe.py), [STEP64B](experiments/step64b/probe.py), and the [STEP64C v3 diagnostic](experiments/step64c/probe_v3.py). Only STEP64C's **diagnostic** purpose succeeded (18/20 checks; strict cache parity fails). STEP61–63 local implementations and future end-to-end decoding code remain unpublished. Existing `main` KSC study code was inherited on branch creation and is unrelated to the CAST audit.

## 8. Next actions / resume without conversation history

Read [docs/CONTINUATION.md](docs/CONTINUATION.md) for exact commands and a first-10-minutes checklist; then consult [docs/EXPERIMENT_LOG.md](docs/EXPERIMENT_LOG.md).

1. STEP64A GPU report **CONFIRMED**; the actual uploaded `probe.py` was SHA-matched to frozen source and committed under `experiments/step64a/`. `sacct` accounting timed out (exit status **unknown**, not failure); optionally retry later without rerunning the GPU audit. Read the adjacent [STEP64A release notes](experiments/step64a/README.md), including a stale diagnostic `loader` description, before interpreting JSON provenance.
2. Preserve STEP64A findings (FA2 mask `None`, controlled logits delta 0, all 2527 unconditional position IDs altered, expected `generate` guard); do **not** equate structural success with full Official reproduction.
3. STEP64B **GPU_PASS** on synthetic QKV confirms an augmented-QK additive bias mechanism can run under the actual FA2 kernel, but **not yet** through the Phi-3.5V model. Read [STEP64B scope notes](experiments/step64b/README.md).
4. STEP64C v3 has confirmed one-image Phi BF16/FA2 mechanism and native Cache/Full drift; read its [validation record](experiments/step64c/README.md). **Next build a paired cached Conditional/Unconditional CFG multi-token pilot**, with matching positions/ROI keys/step and no GT leakage; only after GPU verification add Draft Selection, Temporal Contrast and matched ablations.
5. Update README + experiment log on every **verified research milestone**; commit vetted source only after the release gate above.

## 9. Previous repository research

The branch was created from `main`, which documented an earlier KSC ROI robustness paper. Its README is preserved at [docs/PREVIOUS_KSC_README.md](docs/PREVIOUS_KSC_README.md). Keep that project distinct from this CAST assignment.

### STEP 64C GPU attempt and revision — **GPU_PARTIAL, not released**
- **Job 495386**, source SHA256 `06ba8c48ec10f6e13b0d3a3e58ca4eee59b923b8e6e7aad7a7d1b5f74f2bd142`, ran all 10 stages on actual SLAKE `slake-en-test-0318`, BF16/FA2, but Slurm **FAILED (1:0)** because the probe intentionally returns nonzero for `GPU_PARTIAL`. Source is **not promoted** to GitHub.
- Evidence: conditional neutral logits max delta **0.0**; weighted prefill logits max effect **1.3125**; first-layer FA2 vs FP32 reference max diff **0.000579**; cached decode effect **1.125**; both cache lengths **2528**; cached-vs-full weighted max logit diff **0.25**, but the combined max/mean parity check **FAILED** (max was under 0.30, so mean exceeded 0.035).
- Failed structural counters `neutral_wrapper_calls_original_FA2_32`, `augmented_FA2_kernel_32_weighted`, `unconditional_uses_dim104_kernel`, `conditional_uses_original_dim96`; decoder receives native/augmented kernels but the original global spy also counts vision encoder FA2 calls during image prefill. Cached one-token decoding (which skips image encoder) **did** report 32 actual FA2 calls, supporting the instrumentation-confound hypothesis. No inference of actual kernel failure from the unfiltered counters alone.
- **Candidate STEP64C v2**, SHA256 `eae73a4d2ab63a548d472ab248db4f4d77e942893181193de34ac5bb1e3f728b`: scopes kernel spies to the patched **text decoder attention** calls, separately reports vision/other FA2 calls, adds an **unweighted neutral cache-vs-full** control with both max/mean errors and argmax, while retaining the original thresholds. Local syntax, CPU QK identity, and mocked 32-layer spy test passed; **GPU pending**, no source published.
- **Next:** submit exact v2 on v6–v12 with NAS HF cache env, inspect model-path counts and neutral-vs-weighted cache drift. Do not relax numerical thresholds just to force PASS. GPU-validated final code only is eligible for GitHub.

### STEP64C v2 GPU audit — Job 495409 (PARTIAL; code intentionally **not** published)
- Slurm `FAILED 1:0` (script reports `GPU_PARTIAL`), elapsed 4:40, all 10 stages, no exception in structured report, source SHA256 `eae73a4d2ab63a548d472ab248db4f4d77e942893181193de34ac5bb1e3f728b`. Report on Ariel `results/step64c-phi-fa2/step64c-495409.json`, peak GPU memory 12.608 GiB.
- **14/16 checks PASS**: actual Phi BF16/FlashAttention2, 32 text decoder kernels neutral **head_dim=96**, 32 biased **head_dim=104**, and **24 separate vision FA2 calls head_dim=64** in prefill (zero during cached decode); native vs neutral logits max error **0.0**; biased prefill logits effect **1.3125**; layer0 vs FP32 bias max error **0.000579**; biased cached decode effect **1.125**, key length 2528.
- Two strict cache-vs-full checks failed: **weighted** max/mean logits error **0.25 / 0.04311835** (vs limits 0.30/0.035); **neutral** **0.375 / 0.06809672** (also fails). Both cache/full Argmax pairs were **[29892,29892]**. Neutral drift is greater than weighted drift, suggesting the discrepancy is **not specific to the augmented bias**, but does not establish root cause.
- **STEP64C v3 diagnostic candidate (historical status prior to Job 495424):** `step64c_phi_fa2_probe_v3.py`, SHA256 `b3dff3cab702db060cb943e9135c52280632e25e9faa7e13b73978087689874e`. Adds a **genuinely unpatched native Phi** cache/full control (no monkeypatch or global FA2 spy), compares its outputs against wrapped-neutral cached/full outputs, and hooks all 32 text Attention modules to record final-token per-layer cache/full error. **Preserves original strict tolerance limits**, and reports `GPU_NATIVE_CACHE_DRIFT_CONFIRMED` only if other checks pass and the original model reproduces drift. This special status **does not mean strict cache parity passed**. CPU float64 score identity and 32-layer mock hook/spy tests passed, syntax compiled; GPU subsequently completed in Job 495424 and source is now archived under `experiments/step64c/probe_v3.py`.
- After v3 GPU run, the unpatched-vs-neutral controls were exactly equal, first-layer nonzero drift was observed, and strict parity remains unachieved. Do not simply increase thresholds.

### STEP 64C-Cache Debug — native Phi Q/K/V first-divergence probe (**GPU pending**)
- Follow-up to STEP64C v3 Job **495424**: native and neutral wrappers both had Cache/Full logits drift `0.375/0.068097` while the strict criteria remained unachieved. Do **not** infer this proves BF16 alone is the cause.
- New candidate script `step64c_cache_debug_probe.py`, source SHA256 **`8c40aa8d2bc2c3f378e159088c8f4c4aa8e5d8fd16dea477f03259573d6953c8`**. Local syntax, CPU float32 last-token attention reference, and mock observational-hook checks passed. **No Ariel GPU verification yet; code NOT published to this branch.**
- Runs **unweighted/unpatched native Phi BF16/actual FA2 only**, using the exact pinned STEP64C v3 sample/processor/model path, and instruments 32 layers to inspect last-token hidden states, QKV projection, post-RoPE/post-cache Q/K/V, preprojection FA2 outputs, and post-attention outputs. Captures full K/V for layers 0/8/31, compares prefix versus appended cached keys, and evaluates actual native Full attention vs native single-query FA2 **on identical Full Q/K/V**, plus FP32 last-query reference.
- Read-only method hooks are restored, then an **entirely uninstrumented native** cached/full control re-runs and must match instrumented logits. Original strict Cache/Full criteria `max<=0.30, mean<=0.035` remain recorded; a completed diagnostic is **not** the same as parity or repair.
- Expected Ariel file `CAST-step64c-cache-debug/probe.py`, report `results/step64c-cache-debug/step64c-cache-<job>.json`. **Next action:** test on ariel-v6..v12 with writable NAS caches, evaluate layer0 Q/K/V matching vs same-QKV FA2 query-length difference. Only after GPU validation and final source stability decision, publish the exact already-preserved script without asking user to resend it.

### STEP64C Native Cache First-Divergence — Job 495463, validated diagnostic
- **Job 495463 `COMPLETED (0:0)`**, 9/9 observational checks PASS; source SHA256 `8c40aa8d2bc2c3f378e159088c8f4c4aa8e5d8fd16dea477f03259573d6953c8`. Frozen GPU-validated code [`experiments/step64c/cache_debug_probe.py`](experiments/step64c/cache_debug_probe.py), [detailed findings](experiments/step64c/CACHE_DEBUG.md), exact Git blob `eec739585b53191359715f9e7a8d8119837e8375`.
- **New mechanism evidence**: at layer 0 cached/full final-token hidden state is exactly equal (max 0), but QKV Projection differs (max **0.015625**); cached prefix K/V is exactly equal to full prefix at layers 0/8/31, so no observed prior-token cache corruption. Identical Q(last)/K/V passed through full-query vs one-query FA2 differs only **0.000244** at layer 0. Shape-sensitive BF16/LoRA QKV GEMM is the **first observable difference**, not yet a proven sole cause of final logits drift.
- **Still not repaired**: native logits cache-vs-full max/mean **0.375/0.0680967**, same argmax `29892`; original strict limits **0.30/0.035** are exceeded. Instrumentation is non-invasive: traced vs wholly unpatched cached/full logits delta **0.0**.
- **Prepared next intervention**, SHA256 **`5bf26619d4ecd70852d4645dcfce9d16d00e34634db904576971a26ff220bc57`**, local `step64c_projection_shape_probe.py`, to recompute **only the newest Full token's QKV Projection using the same 1-token shape** as Cached Decode while preserving prefix QKV, LoRA module, BF16 and actual FA2. Local syntax and CPU mocked-LoRA hook tests passed; subsequently **GPU verified in Job 495526 and source published unchanged** (see latest section). This is a mechanistic diagnostic, **not** a released model fix or official matched benchmark.

### STEP64C Projection Shape multi-sample follow-up — preparation notes (**subsequently GPU tested in Job 495656**)
- Following Job **495526** (one sample/one token: native Cache vs Full 0.375/0.068097; experimental one-token-shaped Full QKV 0.250/0.028173), a bounded follow-up has been prepared for **4 distinct SLAKE images × up to 3 cached-greedy tokens each**, with shared exact token histories and the same Phi/LoRA BF16/real FA2 stack. **Historical pre-GPU state; source has since been GPU-tested and published (see latest result).**
- Local authored file `step64c_projection_multisample_probe.py`, SHA256 `eef168c8709796bf0ab27209fe110201e0ea9bae7dc7900e9d6d2b32fa1e3df8`, intended Ariel location `CAST-step64c-projection-multisample/probe.py`. Local compile, frozen 32-layer LoRA Hook mock, selection and summary unit tests PASS. **Local preflight was followed by GPU-completed Job 495656.**
- CPU preflight deterministically selects a pinned known control (`slake-en-test-0318`) and 3 other **distinct image SHA256** candidates from `results/step60c-plan-full-256-receiptfix/plan.json`, validating strict ROI files and token/crop contract, then writes `results/step64c-projection-multisample/selection.json`. No GT answer passed to the processor. Samples are checkpointed individually and fully source/plan/hash checked on resume.
- Each generated token's **native cached logits** are compared to untouched native Full and to Full with *only its final token* QKV Projection executed as `[1,1,H]` via the original (including LoRA) module; also tests QKV layer0 equality, 32-layer hook integrity, original max/mean thresholds 0.30/0.035, potential argmax flips, percentage improvement, EOS stop and per-sample failures. Cached native greedy trajectory is frozen for **all** comparisons.
- **Scientific classification:** `DIAGNOSTIC_COMPLETE` only means all selected samples have receipts; it never claims universal strict Cache/Full parity or a production CAST fix. Review 12-or-fewer token-level cases, negative improvements, threshold counts and argmax flips before proceeding to STEP64D. **The frozen diagnostic source was subsequently published after GPU completion and scientific review; see latest result for negative generalization finding.**

### STEP64C Multi-Sample Generalization — **GPU diagnostic completed, universal fix NOT supported**
- **Job 495656**: Slurm `COMPLETED (0:0)`, 59 seconds, 4 distinct-image SLAKE samples × 3 token steps = **12/12 measured steps**, 0 sample errors, no EOS; BF16/native FlashAttention2, fixed shared native-cached greedy token history. Frozen code [`experiments/step64c/projection_multisample_probe.py`](experiments/step64c/projection_multisample_probe.py), [numerical summary & interpretation](experiments/step64c/PROJECTION_MULTISAMPLE.md); SHA256 `eef168c8709796bf0ab27209fe110201e0ea9bae7dc7900e9d6d2b32fa1e3df8`, verified blob `91ec19e297541f6efb2101c37953e49326469e32`.
- Shape-controlled Full next-token logits **mean error improves in 8/12 steps but worsens in 4/12**. Strict `max≤0.30, mean≤0.035` accepted **native 2/12 versus control 5/12**. Median per-token relative mean-error reduction **+11.29%**, mean of relative reductions **−3.71%** (large regressions). Thus **not a consistent repair**, despite more passing steps.
- Critically, **`slake-en-test-0477` step 2**: Cached Argmax **263**, native Full and controlled Full Argmax **385**; shape control **did not remove the only observed token-selection discrepancy**. Big regressions: `0100` step2 native `0.02448`→control `0.07011` (strict PASS→FAIL), `0079` step1 `0.04795`→`0.09305`.
- **Release decision:** preserve frozen source as a **successful diagnostic**; **reject its QKV last-token Full-Recompute intervention as a general production/Official CAST patch**. Next preferable experiment is a small paired native BF16/FA2 *cached* Conditional/Unconditional spatial decoding pilot (independent synchronized caches and stepwise token checks), or a separately scoped base-LoRA/FA2 shape numerical study for regressions. No full SLAKE accuracy or paper reproduction claim.

### STEP64D — independent paired-cache Spatial CFG pilot (historical preparation; subsequently GPU_PASS Job 496067)
- **Prepared in conversation; executable source not yet promoted.** Candidate `step64d_paired_cached_cfg_probe.py`, SHA256 `47af7a8efa749b220d5f99048f67c80212d5203374e55ad4bad6dd7fc7b844ec`; intended Ariel path `CAST-step64d-paired-cache/probe.py`. Local Python syntax, CPU CFG dtype/algebra selftests (BF16 and FP32) and synthetic 32-layer FA2 trace checks passed. **Historical pre-GPU status; Job 496067 subsequently completed and source was released unchanged.**
- Official CAST [official guidance](https://github.com/csyifan/CAST/blob/main/cast/guidance.py) Git blob `f60c2a79e419c41bb60bd05d257ab0f599120f08`, and `evaluate_slake.py` blob `885ee045c3935f637e32c9a2edcb3d6b311f347f`: `use_log=True`, guidance scale **1.5**, 1-beam greedy. CFG rule `logp_uncond + 1.5*(logp_cond-logp_uncond)`, with model score dtype retained. **No Temporal Contrast** in this pilot.
- Reuse **frozen v3** Phi BF16/actual FA2 (SHA256 `b3dff3cab702db060cb943e9135c52280632e25e9faa7e13b73978087689874e`) and the verified 96→104 dimensional bias operator for **only Unconditional**. Conditional uses original 96-wide FA2. Two SLAKE samples `slake-en-test-0318`, `slake-en-test-0100`, up to 5 generated tokens each, separate independent KV Cache objects. Both branches always process **one identical chosen token** at an identical next position and shared binary causal mask length; generated text key bias always 1.0.
- Verification includes 32 text-layer FA2 kernel calls **each** per step (vision calls separated), initial ROI/nonROI FP32 reference direction and kernel parity, cache lengths, CFG dtype algebra and nonzero logit effect. After generation, **unpatched native Phi** with its own KV cache replays the identical CFG token trajectory, and must match all conditional cached logits to 1e-4. **No Cache-vs-Full comparison**, because that known BF16/FA2 numerical mismatch remains unresolved, and projection-shape patch was rejected after Job 495656 regressions.
- Scope: **small Spatial-only smoke test**; no fresh anatomical region proposals, no re-executed strict annotation-free ROI Selection, no GT answer input to decoding, no Temporal Contrast, no metrics/full SLAKE benchmark. CPU preflight writes `results/step64d-paired-cache/step64d-local.json`; Slurm report will be `step64d-<job>.json`. **The source has since been GPU-verified in Job 496067, reviewed and released** without requesting any re-upload.

### STEP64D — **GPU_PASS on two-image/ten-token Spatial CFG independent-cache pilot (Job 496067)**
- **Slurm `COMPLETED` `0:0`**, 2m10s; 6/6 stages, **2 distinct SLAKE images × 5 generated tokens = 10**, no errors or EOS; peak allocated GPU **12.578 GiB**. Source SHA256 `47af7a8efa749b220d5f99048f67c80212d5203374e55ad4bad6dd7fc7b844ec`, exact Git blob `ce278665095c3caccb197daa85f118a9414953cc`, committed unchanged at [`experiments/step64d/probe.py`](experiments/step64d/probe.py); [full scope, results, and limitations](experiments/step64d/README.md).
- **All configured per-sample and aggregate checks true**: independent Conditional/Unconditional KV caches; actual 32 text FA2 kernels per branch and step, widths **96/104**; synchronized token/position/key length; real logit effects min **0.625**; first-layer weighted FA2 reference; Conditional Cached Logits match an **independent wholly unpatched native Cached replay** exactly **max=0.0 for all 10 predictions**. Official Spatial `log_softmax` CFG default scale `1.5` used; no Temporal Contrast.
- Generated tokens: `0318` **[3869, 29892, 278, 1967, 947]**, `0100` **[7579, 304, 278, 3407, 2472]**. CFG differs from conditional argmax **1/10**, and from unconditional **2/10**; at `0100` step0 both branches top-1 `450`, but CFG top-1 `7579` (possible by per-token log-probability contrast).
- **Gate decision:** STEP64D Spatial-only pilot passed and source released. **Not** complete paper/Official reproduction; ROI Selection was not rerun, source uses sequential branch forwards vs official batched `generate`, no Temporal Contrast, and the **native BF16/FA2 Cache-vs-Full mismatch remains unresolved**. Next verify additional samples, then controlled temporal and ROI selection/full benchmark components with matched baselines.

### STEP64D-S — original pre-GPU preparation notes (subsequently tested Job 496106)
- Follow-up to **Job 496067 GPU_PASS on two images × five tokens**. The **same frozen source** `CAST-step64d-paired-cache/probe.py` SHA256 `47af7a8efa749b220d5f99048f67c80212d5203374e55ad4bad6dd7fc7b844ec` is imported unchanged for paired BF16/actual FA2 cached decoding; its conditional-only native shadow and official log-softmax CFG code are reused, **not rewritten**.
- New local candidate `step64d_stress_spatial_cfg_probe.py`, SHA256 **`2d5f473cd7b43c8e23fbf50ce068d805b37c0c12712987a79b257ea2335a231a`**, intended Ariel path `CAST-step64d-stress/probe.py`. Local Python compile and CPU selftest (official CFG identity, malformed IDs, EOS early-stop, synthetic token/cache/FA2 record validation) **PASS**; Ariel GPU subsequently completed successfully in Job 496106; frozen source is published (see latest entry).
- Default **six distinct-image SLAKE items, up to 16 greedy spatial CFG tokens each** (max 96 predictions), pinned anchor image IDs `0318,0100,0477,0079` plus two seed-6416 deterministic unique-image candidates. `--preflight` writes a checksummed selection manifest and pins model plan, previous strict ROI image/ROI SHA256, exact checkpoint/LoRA and script. All real model operations stay on one GPU, one model load.
- Every token receives existing frozen STEP64D two-branch 32-layer FA2 checks, separate KV objects, aligned key weights, same generated token/position, and native unpatched **cached** replay exactness. Additional independent receipt audit checks 96/104 decoder widths, vision prefill-only calls, per-token cache length and shared-history counters, EOS stop against model config and full-length completion. Atomic per-sample JSON receipts permit safe resume; no confirmed data is silently overwritten on incompatible runs.
- No Cache/Full repair, Temporal Contrast, automatic ROI Proposal/Selection rerun or full SLAKE evaluation. The `GPU_PASS` gate (if reached) means **stress test execution checks passed**, not evidence of VQA performance. Record whether an actual EOS was observed; synthetic EOS selftest alone is insufficient for an observed GPU EOS case.

### STEP64D-S Job 496106 — 6-image × 16-token **GPU_PASS**, Spatial CFG only
- Job `496106` Slurm `COMPLETED (0:0)`, elapsed `00:01:10`, max GPU allocation `12.587 GiB`. Six distinct-image SLAKE inputs `0318/0100/0477/0079/0941/0357`, each 16 tokens, total **96/96 generated steps**, 0 sample errors, 6/6 aggregate checks true.
- **Frozen source** [`experiments/step64d/stress_spatial_cfg_probe.py`](experiments/step64d/stress_spatial_cfg_probe.py) SHA256 `2d5f473cd7b43c8e23fbf50ce068d805b37c0c12712987a79b257ea2335a231a`, verified Git Blob `cd64d8a38fb6056ab41472e4632dc601b6c3f55d`; [full evidence/limits](experiments/step64d/STRESS.md). Original STEP64D pilot source is SHA-pinned and reused **without changes**.
- **96/96 native unpatched Cached-vs-Conditional Cached logits exactly equal** (`max_abs=0`); 32-layer FA2 per branch and step, widths 96/104, cache/token/position alignment and independent cache checks all passed. Branch logit max-effect minimum **0.5625**, never zero. CFG Argmax differs from conditional in **3/96** cases, from unconditional in **7/96**.
- **EOS never occurred** in 96 token predictions; CPU synthetic EOS test passed but actual GPU early EOS remains **unverified**. No Cache-vs-Full repair, no new automatic ROI Selection, no Temporal Contrast, no full official CAST scores. **GPU_PASS is scoped to paired-cache Spatial CFG stress**, not end-to-end paper reproduction.

### STEP64E — Historical pre-GPU preparation (subsequently GPU_PASS Job 496193)
- Exact paper arXiv HTML Sec.2.3 Eq.(3),(4): `l_CFG(t)=log p_u(t)+1.5*(log p_c(t)-log p_u(t))`, `l_final(t)=1.0*l_CFG(t)-0.5*l_CFG(t-1)`. **The paper does not specify the first-step/no-previous distribution behavior**; this controlled probe explicitly uses **t=0 Spatial-only** and starts the temporal correction at t=1. This is an **authored implementation choice**, not a proven author default. Source: `https://arxiv.org/html/2608.17427`.
- Prepared source **`step64e_temporal_probe.py`**, SHA256 **`52d00dc44af2b3d4bfaf1ab567c727c3a8bd87d93249b87196c7269a223c6ed5`**, local Python syntax/CPU selftests PASS, **no Ariel GPU test yet and no executable source uploaded**. Intended Ariel destination `CAST-step64e-temporal/probe.py`. It imports the exact frozen STEP64D paired-cache engine `CAST-step64d-paired-cache/probe.py` (SHA256 `47af7a8efa749b220d5f99048f67c80212d5203374e55ad4bad6dd7fc7b844ec`) and patches **only the returned CFG scores** inside a scoped/restored runner, keeping Phi/LoRA/BF16/actual FA2/KV/ROI untouched. Previously rejected QKV Full-shape patch NOT applied.
- 4 pinned distinct-image SLAKE inputs `0318,0100,0477,0079`, default **16 tokens each in Spatial-only AND separate Spatial+Temporal trajectories**. Compare first token identity, per-step **same-history spatial argmax vs temporal final argmax**, first full-trajectory divergence, temporal prev-score SHA provenance, independent caches and unpatched native **cached** Conditional shadow. Sample receipts atomic/resumable with frozen source/config/image/ROI checks. EOS is recorded if observed, not presumed.
- **No Temporal Contrast in inspected public Official Phi SLAKE evaluate_slake.py**; baseline scale 1.5 CFG is official, but this paper temporal addition and its t0 rule are candidate. No ground-truth answers passed to processor, yet ROI masks come from prior strict selection artifacts; end-to-end annotation-free provenance still requires separate audit. No full SLAKE/quality metric; diagnostic `GPU_PASS` if obtained would mean only technical correctness.

## Latest GPU-verified — STEP64E Temporal Contrast Job 496193
- Exact frozen code [experiments/step64e/probe.py](experiments/step64e/probe.py), SHA256 `52d00dc44af2b3d4bfaf1ab567c727c3a8bd87d93249b87196c7269a223c6ed5`, Git Blob `e7fd805330c11aa81c6abb5584503cb8ee679dac`, job `496193 COMPLETED (0:0)`, 1m41s, RTX A5000, peak GPU allocation 12.587 GiB. Evidence [STEP64E README](experiments/step64e/README.md).
- Four SLAKE inputs `0318/0100/0477/0079`, Spatial-only 64 and Spatial+Temporal 64 token predictions, all checks passed. Same-history temporal operation changed top1 **13/64**, all 4 independently generated trajectories diverged (first change steps 3/4/2/4). First token matches, previous **spatial** CFG score aligned, original native Cached Conditional shadow exact **max=0**. No EOS. Formula `final(t)=1.0*spatialCFG(t)-0.5*spatialCFG(t-1)`, **first-step rule is authored assumption**, not established author default.
- No full VQA accuracy/hallucination metric or end-to-end annotation-free inference has been shown; strict ROI files previously selected, no new proposal/selection.

## CURRENT next step — STEP65 ROI Selection provenance, official GT-answer path confirmed
- Official public [evaluate_slake.py](https://github.com/csyifan/CAST/blob/main/evaluate_slake.py) passes dataset GT answer in `meta['answer']` into `AutoMaskProvider`, which forwards it as scoring target `y_hat`. [CounterfactualSelector.score](https://github.com/csyifan/CAST/blob/main/cast/roi_selection.py) generates a Draft Answer **only when the target is absent or empty**; with a nonempty target it teacher-forces the GT answer and ranks masks on likelihood drop. **The released SLAKE auto path is GT-answer-dependent when proposals and selector exist; this differs from directly selecting a GT ROI mask.**
- Additional public input channels exist: `detection.json` bounding box/object name and `highlights` populated from object name or GT answer. Processor receives `bboxes`, `qs_highlighted_parts` and selected-ROI mask value based on the bbox; quantify separately. The frozen STEP64D/E probes intentionally pass zero bbox/empty highlights, but **their reused strict ROI file provenance remains unverified**.
- Read-only CPU audit script **step65_roi_selection_provenance_audit.py**, SHA256 **`b42cd5ebfad13626375c20de186ebc4b8acbdff99e24ef7d51cf846fbb0074f3`**, local compile/selftest/synthetic fixture PASS, **NOT run on Ariel plan or manifest and NOT committed as verified source**. Will cross-link 6 sample masks, `results/step60b-selection/full_roi_manifest.jsonl` and stored `results/step60c-plan-full-256-receiptfix/plan.json` via SHA/IDs/declared target source. Static evidence **never proves** absence of GT leak. [STEP65 notes](experiments/step65/README.md).
- Do not run full SLAKE score comparison until ROI target/source and annotation channels are traced; if incomplete, use a controlled identical-candidate **Draft target vs GT target** experiment, keeping the validated Spatial/Temporal decoder fixed.

### STEP65 ROI provenance metadata audit — Job 496252 completed, strict annotation-free still NOT PROVEN
- **Read-only CPU Job `496252 COMPLETED (0:0)`**; exact [`experiments/step65/provenance_audit.py`](experiments/step65/provenance_audit.py) source SHA256 `b42cd5ebfad13626375c20de186ebc4b8acbdff99e24ef7d51cf846fbb0074f3`, verified blob `b46f687edc01142f04f769e000e738638e0932a5`; details [`experiments/step65/README.md`](experiments/step65/README.md).
- Actual STEP60B selection manifest **1,061 valid rows** SHA256 `0184ee6f5ac30dbf338acf7cdeadefae9c39518928732cee2895da9beee93692`; STEP60C plan 1,061 samples SHA256 `7de204c98ccfbb41cbd10d73ae0c0e7af42c94127d09822649b564dfc8e84403`. Six prior-pinned real SLAKE images all exist, have strict ROI files, and each match **one** manifest record. All six records **self-report `GT_answer_used=false`** but **none explicitly identify a Draft target**.
- Audit classification **`PROVENANCE_UNKNOWN_NO_EXPLICIT_TARGET_DECLARATION`**, end-to-end annotation-free **`NOT_PROVEN_BY_STATIC_PROVENANCE_AUDIT`**; metadata is not executed provenance. Official auto use of dataset GT answer was separately verified from public source. **Next:** inspect exact STEP60B producer code/job/ROI-selection receipts and candidate mask hashes. No GT-vs-Draft experiment executed yet.

## Latest handoff correction — STEP68 resume inspection (2026-11-20)

User-provided read-only Ariel output established that the actual existing run's latest ticket is `results/step60c-full-256-slurmfix/batches/4e67ae3a4db94791a365ade68d21ade7.json` (array 491654). Its **actual plan directory is `results/step60c-plan-full-256-slurmfix`**, plan identity `4fb7dbc47e6cb6a84fff5efafa8684c1e9bf3e372db40508a7a42d7835b35608`. Do not substitute the separately documented receiptfix plan when resuming this run.

- Observed source SHA256: common `33e12e104bf042dd387feddac586d3ce3e645f2c577a950dd455ade503ecd55d`; results `ddfe17b382b574b29adffd1a7c518826af35c0c6842f50fe9f16a18a6ce348ec`; submit `20ff7758c4c4987fe10f567188420363f2b338176c1ac61e7c88056207565386`; worker `a2db15fd8ebcfcf33e483d66fc8f1047d7296a4ea31509efab94046b6324568b`. These are user-provided server-source observations; source itself has not been promoted here.
- `scoped_tasks()` supports only smoke/full. `run_ticket()` independently obtains that full scope before `ordered_tasks()`. Filtering only the submitter cannot restrict workers to paper-neutral. Preserve original plan/source and existing outputs; a condition-restricted resume must enforce the selection in actual workers.
- The supplied squeue snapshot was empty at inspection time; this is not a live guarantee. Previous raw-output coverage: neutral 960, spatial-temporal 1061, public-auto 529, public-null 352. Missing neutral 101 = 84 nonempty ROI + 17 empty ROI. **Receipt-valid counts are still pending.**
- Two read-only helper errors occurred: directly executing step60c_submit.py lacked the repro package path; a later helper accessed raw plan.json['plan_sha256'] and raised KeyError. Neither submitted GPU jobs. Original submitter uses `validate_plan()` and its normalized return; do not assume the raw plan JSON has identical fields.
- Latest revised command, supplied in conversation but **not yet confirmed executed**, first prints `validate_plan/validate_result`, `step60c_job.sh` and `step60c_queue.py`; then calls original `validate_plan(repo, plan_dir, assets=False)`, checks ticket/run identity, and scans existing full completion receipts. Await this output before constructing Neutral-only submission. No new GPU experiment or resume source is validated/released yet.
- Completing the historical FP32/Eager Neutral cohort remains a historical paired comparison; it does not turn STEP60C into the later BF16/FA2 paper-candidate implementation or isolate spatial vs temporal effects.


## STEP68C — receipt validation passed; Neutral-only resume candidate prepared (2026-11-20)

User-provided Ariel output confirmed original `validate_plan(..., assets=False)` returns plan identity `4fb7dbc47e6cb6a84fff5efafa8684c1e9bf3e372db40508a7a42d7835b35608`. Full receipt scan: valid paper-neutral 960, paper-spatial-temporal 1061, public-auto 529, public-null 352; missing 101/0/532/709 respectively; **invalid=0, extra=0**. The earlier KeyError came from reading raw plan JSON instead of the loader-normalized dict; plan identity is inserted from validation.json after checking the actual plan-file SHA.

Original queue/job source was inspected. Worker dynamically orders/claims scoped tasks, validates original plan/source/receipts, and writes append-only task evidence. A separate Neutral-only adapter was prepared in `CAST_STEP68_Neutral_Resume.zip` for Ariel `CAST-step68-neutral-resume/`; **source is not published here and GPU is NOT RUN/NOT VERIFIED**. Adapter SHA256 `4b59af7783d281fd7a88e243d09c531302c42fbad4ef395a09f0f3f9fedfe5ff`; ZIP SHA256 `ab18e878d1dceb7a465ec4bee1556bc957e53659cc8d1b5b7297d26aba3ac861`. Local Python syntax, synthetic selection-boundary rejection tests and Bash syntax passed. No new GPU Job ID exists yet.

Candidate design: original full plan and runner unchanged; exactly 101 missing Neutral keys frozen into ticket; four original array workers use an external wrapper to filter actual worker task selection; original submit/cluster prechecks, verified smoke gate, full plan-assets validation, atomic claims, accept/receipt validation retained. Requires no other user jobs at submit snapshot before requesting four GPUs; no automatic worker-count reduction. Existing inactive claims may be archived by original resume code. Source/launcher/request are SHA-pinned; snapshot records all old completion-receipt hashes. `submit/status/verify` modes provide launch, progress and final checks. Final verification requires all 101 new receipts, four successful finished workers, no batch task failures, unchanged old receipt bytes, no unexpected new completions, all full receipts valid, and both paper cohorts 1061. Original public missing work is excluded.

Next: user transfers ZIP to cast-rebuild, extracts into a new directory, runs `.envs/cast-phi/bin/python -B -u CAST-step68-neutral-resume/resume.py submit`; record returned Job ID/ticket. Use status mode plus squeue while running; once stopped use sacct/stdout/stderr and verify mode. If submission response is unknown, inspect queue/batch tickets before retry; if any failure occurs, preserve attempts and inspect rather than rerun blindly. Release this adapter source only after actual execution and final result review; this is historical FP32/Eager Neutral completion, not the later BF16/FA2 benchmark.

## STEP69 prepared — matched BF16/actual FA2 2x2 pilot, GPU PENDING

New candidate artifact `CAST_STEP69_Factorial_Pilot.zip` was authored; ZIP SHA256 **5d332453c1155583c48efc94b607dba269f983f67bb38b5432344ab411117413**, driver `pilot.py` SHA256 **6e10f6c6fc73da957fa67517a86cc04771b13baef75fd0d2955c31894180d2e2**. Intended Ariel install: `CAST-step69-factorial-pilot/`; outputs: `results/step69-factorial-pilot/`. **No Ariel CPU preflight or GPU job has yet been observed. No new driver source is published here.**

Design: 8 distinct underlying images, 2 questions in each empty/nonempty ROI × CLOSED/OPEN cell, deterministic selection from pinned existing plan/manifest. Four conditions per question: Neutral, Spatial-only, Temporal-only, Spatial+Temporal; **max256 tokens or model-config EOS**; 32 trajectories. Four fixed array shards, 2 questions each, all four conditions for a question on the same GPU. This is a balanced technical pilot, not a population performance estimate.

Reuses exact unchanged published project diagnostic files STEP64D (47af7a8...), STEP64E (52d00dc...), STEP66 v2 (4e96fb8...), STEP64C v3 (b3dff3c...). Bundled copies are SHA-pinned; runtime path references/input dispatch/score-combiner references are scoped overrides. Original attention, RoPE, projection and independent-cache engine remain frozen. **Spatial OFF selects conditional logp only**; unused weighted unconditional forward is still computed for path diagnostics and cannot contribute to selected scores. Spatial ON uses official-order CFG scale1.5 and alpha .01/beta3/text1 augmented-QK real FA2. Temporal ON uses previous **base** score (conditional logp when Spatial OFF, spatial CFG when ON), weights1/.5, explicit t0=current-base assumption. No forced output change is a pass requirement.

Uses frozen BF16 probe plan `results/step60c-plan-full-256-receiptfix/plan.json`, SHA **7de204c98ccfbb41cbd10d73ae0c0e7af42c94127d09822649b564dfc8e84403**, intentionally distinct from historical STEP68 slurmfix plan. Empty inputs use frozen foreground-match1 loader with zero selected keys and remaining visual beta3, not public literal mask0 mapping. Reuses proposal/selected-mask artifacts; no reranking or fresh annotation-free lineage claim. Labels' answer type is used for stratification; GT answer is excluded from decoder and only read for post-generation scoring.

Local validation passed: Python syntax of driver/frozen files; Bash syntax; balanced distinct-image selection and impossible-duplicate rejection; complete nonoverlapping four-shard coverage; wrong-condition and tampered-result receipt rejection. **Local runtime lacks torch/numpy/PIL**, so actual BF16/FP32 four-mode tensor algebra and real Processor/model/input preflight are mandatory on Ariel before submission. The preflight performs original tensor selftests plus four-condition 3-step base/previous-score tests, actual processor-call-source/input digests, selected mask/image SHA checks, frozen source/plan checks and actual checkpoint/config/source-byte SHA inventory. Workers validate exact frozen input identities, checkpoint metadata and config/source hashes; final verify rehashes checkpoint bytes.

Commands from cast-rebuild after ZIP verification/extraction:
```bash
.envs/cast-phi/bin/python -B -u CAST-step69-factorial-pilot/pilot.py selftest
.envs/cast-phi/bin/python -B -u CAST-step69-factorial-pilot/pilot.py preflight
.envs/cast-phi/bin/python -B -u CAST-step69-factorial-pilot/pilot.py submit
squeue -u "$USER" -o "%.18i %.28j %.12T %.24R"
.envs/cast-phi/bin/python -B -u CAST-step69-factorial-pilot/pilot.py status
.envs/cast-phi/bin/python -B -u CAST-step69-factorial-pilot/pilot.py verify
```
Preflight must pass before submit; checkpoint hashing may take time and emits filenames. Submit uses original Slurm cluster_policy(4), allowed v6..v12 exclusion, --test-only before allocation, gpu:normal:1/8CPUs/32G per worker, batch_ugrad/account ugrad/user QoS, max3day Slurm walltime. No user jobs may be queued/running at submit snapshot; no automatic resource reduction/retry. Frozen manifest and submit lock prevent silent reuse under a changed configuration. Explicit --resume is available only after earlier workers are inactive and errors investigated; ambiguous sbatch response requires inspecting queue/ledger first. Do not overwrite incompatible output or edit preflight-frozen source.

Completion evidence to collect: Slurm all four State/ExitCode, `slurm/<job>_<index>.{out,err}`, `workers/<job>/*.json`, all32 condition receipts, 8 pair receipts, and `verified_metrics.json`. Native conditional cached shadow must match; Neutral full trajectory must equal independent entirely unpatched native greedy; initial Neutral/Temporal and Spatial/Spatial+Temporal tokens must match; previous-base hashes must align. Final marker **STEP69_FACTORIAL_PILOT_GPU_VERIFIED**. Score semantics remain CLOSED substring and OPEN reference-token recall; outputs include token counts/EOS and paired conditional effects/interaction, with n2/cell and no hallucination/population claim. Once GPU/result review succeeds, freeze and publish the exact candidate driver with execution evidence; until then publish documentation only.


STEP69 candidate final local review: progress ignores in-flight JSON files until their receipt is installed, reports awaiting receipts, and resume ETA counts only completions from the current job. Candidate hashes above identify this final pre-delivery version. No Ariel/GPU validation yet.
