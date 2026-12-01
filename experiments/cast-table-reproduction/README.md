# CAST Table 1 재현

Phi-3.5V-Med와 같은 SLAKE 영어 시험 1,061문항(CLOSED 416, OPEN 645, 이미지 96개)에서 VCD, DoLA, OPERA, ARCD, CAST를 비교했다. 최종 검증 Job은 VCD·DoLA·CAST **506729**, OPERA **506838**, ARCD **507884**다. ARCD 최종 행은 공개 README의 FA2 경로를, CAST 최종 행은 영상 전용 Spatial과 Temporal ON을 사용한다. [CAST Table 1](https://arxiv.org/html/2608.17427v1#S3)

## 최종 결과

| 방법 | Decoder attention | CLOSED | OPEN | Overall | 논문 대비 CLOSED / OPEN %p |
|---|---|---:|---:|---:|---:|
| VCD | FA2 | 66.35 | 39.96 | 50.30 | +4.93 / −0.20 |
| DoLA | FA2 | 68.03 | 43.25 | 52.97 | +8.19 / −3.99 |
| OPERA | eager | 65.87 | 41.66 | 51.15 | +0.52 / +5.44 |
| ARCD | FA2 | 72.60 | 41.64 | 53.78 | +6.73 / −2.90 |
| CAST `visual` · Temporal ON | FA2 | 72.12 | 42.48 | 54.10 | −9.37 / −2.42 |

- CLOSED는 대소문자를 무시한 정답 문자열 포함, OPEN은 정답 토큰 집합 recall이다. Overall은 1,061문항 점수의 동일 가중 평균이다. CAST 논문의 일부 baseline Overall은 OPEN·CLOSED의 단순 평균과 일치한다. 논문 실제 집계 입력은 미확인이다.
- ARCD FA2−eager는 CLOSED −0.72 [−3.06, +1.67]%p, OPEN −0.75 [−2.65, +1.16]%p다. 답변은 880문항에서 달랐다. CAST ON−OFF는 CLOSED +4.33 [+1.25, +7.43]%p, OPEN −1.51 [−4.37, +1.32]%p다.
- 최종 점수는 세 Job을 동일 문항으로 병합했다. 각 원본 압축을 검증하고 5,305·2,122·1,061개 출력을 원본 정답으로 재채점했다. 두 조건의 구간은 이미지 단위로 10,000회 짝지어 재표집했다(seed 20261127). [검증 기록과 기계 판독 집계](../../evidence/cast-table-reproduction/summary.json)
- 논문 저자가 사용한 문항별 출력과 평가·실행 기록은 확인하지 못했다. 결과는 위 모델·코호트·공개 설정으로 얻은 재현 비교다.

### 논문 기재 점수와 비교

재현값은 SLAKE 영어 시험 1,061문항(CLOSED 416, OPEN 645)을 위 CAST 채점 규칙으로 계산했다. 논문값은 CAST Table 1의 Phi-3.5V-Med·SLAKE 행이다. 셀은 논문 / 재현 / 차이(%p) 순서다.

| 방법 | 재현 Job | CLOSED | OPEN | Overall |
|---|---|---:|---:|---:|
| VCD | 506729 | 61.42 / 66.35 / +4.93 | 40.16 / 39.96 / −0.20 | 50.79 / 50.30 / −0.49 |
| DoLA | 506729 | 59.84 / 68.03 / +8.19 | 47.24 / 43.25 / −3.99 | 53.54 / 52.97 / −0.57 |
| OPERA | 506838 | 65.35 / 65.87 / +0.52 | 36.22 / 41.66 / +5.44 | 50.79 / 51.15 / +0.36 |
| ARCD (FA2 재구현) | 507884 | 65.87 / 72.60 / +6.73 | 44.54 / 41.64 / −2.90 | 52.90 / 53.78 / +0.88 |
| ARCD (공식 CLI) | 509725–509812 | 65.87 / 72.12 / +6.25 | 44.54 / 42.08 / −2.46 | 52.90 / 53.85 / +0.95 |
| CAST `visual` · Temporal ON | 506729 | 81.49 / 72.12 / −9.37 | 44.90 / 42.48 / −2.42 | 59.25 / 54.10 / −5.15 |

- ARCD 논문 Table 1의 같은 Phi 행은 CLOSED 61.42, OPEN 48.82, Overall 55.11이다. 이 값과 비교하면 FA2 재구현은 +11.18 / −7.18 / −1.33%p, 공식 CLI는 +10.70 / −6.74 / −1.26%p다. [ARCD Table 1](https://arxiv.org/html/2512.17189v1#Sx4.T1)
- 공식 CLI 행은 공식 ARCD 커밋 `ddd220d`를 수정 없이 실행한 결과다. 기존 FA2 재구현과 강조 조건이 같은 928문항의 예측은 모두 같았다. [공식 ARCD 재실행](../cast-table-official-arcd/README.md)
- VCD·DoLA·OPERA의 논문값은 CAST와 ARCD 두 논문에서 같다.

### CAST Temporal ON 대비 차이

같은 문항의 baseline − CAST ON 차이를 %p로 표시했다.

| 방법 | CLOSED [95% CI] | OPEN [95% CI] |
|---|---:|---:|
| VCD | −5.77 [−10.02, −1.36] | −2.53 [−5.59, +0.43] |
| DoLA | −4.09 [−7.67, −0.25] | +0.77 [−2.42, +3.75] |
| OPERA | −6.25 [−9.76, −2.69] | −0.83 [−3.36, +1.70] |
| ARCD | +0.48 [−3.57, +4.49] | −0.85 [−3.81, +2.12] |

## 코드와 실행 버전

| 파일 | 역할 |
|---|---|
| [runner/decoders.py](runner/decoders.py) | VCD·DoLA, 공유 Phi forward, ARCD embedding·CFG와 eager 대조 |
| [runner/opera.py](runner/opera.py) | OPERA 후보 attention, shared-prefix KV, beam·EOS·되감기 |
| [runner/arcd_fa2.py](runner/arcd_fa2.py) | 최종 ARCD FA2 실행과 커널·eager 대조 검사 |
| [runner/cast_temporal.py](runner/cast_temporal.py) | CAST Temporal ON과 OFF·baseline 대조 |
| [runner/experiment.py](runner/experiment.py), [common-phi/spatial.py](common-phi/spatial.py) | 모델 로드·고정 입력·생성·evidence와 실제 decoder FA2 계측 |
| [runner/run.sh](runner/run.sh), [runner/submit.py](runner/submit.py), [runner/job.sh](runner/job.sh) | Slurm 사전 점검·제출·진행·검증·결과 압축과 워커 |
| [runner/verify_download.py](runner/verify_download.py) | 다운로드 SHA-256·완료 범위·재사용 출처·구간 검사 |
| [profiles.json](profiles.json), [manifests/](manifests/) | 8개 원본 제출 ZIP 및 멤버 해시, Job별 실행 소스와 외부 입력 |

`runner/`에는 최신 실행본 및 방법별 모듈이 있다. Job마다 달랐던 파일은 `versions/<Job ID>/`에 보존했다. `profiles.json`이 각 원본 파일의 저장 위치를 지정한다. `common-phi/`는 공유 Spatial 실행본과 두 개의 공개 processor 파일이다. 공급자 Phi 모델 소스는 체크포인트에 포함된 버전을 사용하며 실제 모델 소스 SHA-256은 `runner/upstream.json`에 있다. 로컬 SHA 대조에서 게시한 소스 바이트와 원본 실행 패키지의 소스 바이트가 일치했다.

## 실제 조건과 공식 코드 대비 변경

공통 조건은 Phi-3.5-vision-instruct와 `ecoxial2007/Phi-3.5V-Med` LoRA, BF16, RTX A5000, PyTorch 2.3.0+cu121, Transformers 4.43.0, flash-attn 2.5.8, PEFT 0.11.1, 공유 Phi QA 프롬프트, crop 최대 16, tokenizer EOS 32000, 새 토큰 최대 256이다. 정답은 채점에서만 사용했다. 모델·LoRA 파일 해시와 실제 backend는 [검증 기록](../../evidence/cast-table-reproduction/summary.json)에 있다.

| 방법 | 적용 설정과 이식 차이 | 공식 출처 |
|---|---|---|
| VCD | α=.35, β=.03, index 250의 1,000-step sigmoid noise. 고정 문항별 seed와 FA2 두 행에서 원본·노이즈 분기를 계산하고 샘플링한다. 부록 γ=.1과 저자 T의 정확한 적용은 미확인이다. | [VCD 원본](https://github.com/DAMO-NLP-SG/VCD/tree/d6568ff81b8fd306a49e630df44f2db5c2300191) · [ARCD 부록 Table 5](https://arxiv.org/html/2512.17189v1#A2) |
| DoLA | 후보층 2·4·6·8, 성숙층 32, relative top .1, 반복 패널티 1.2, greedy. Phi hidden states에 같은 LM head를 적용하고 음수 영상 토큰을 반복 패널티에서 제외한다. | [DoLA 원본](https://github.com/voidism/DoLa/tree/805230e57e63ca561cb759994681b122ff6f81f0) |
| OPERA | eager에서 최종 층 attention을 읽는다. beams 3, 후보 4, scale 40, penalty .85, threshold 15, window 512. Phi의 immutable image-prefix KV를 beam 간 공유한다. 원본 prompt-inclusive 길이 정규화·EOS와 반복 되감기 제외 이력을 반영했다. | [OPERA 원본](https://github.com/shikiw/OPERA/tree/e1bb7632508bdfaa5cdaf5b69b64419688107da8) |
| ARCD | greedy, 시각 ROI만 사용, 이미지 embedding 약화 .01, CFG 1.5. 공개 박스와 완전히 어긋난 11개 ROI를 해당 박스로 대체했다. README의 FA2 모드에서 eager 전용 가산 ROI 훅이 호출되지 않는 동작을 반영했다. 별도 eager 대조는 β=3 가산 훅을 적용한다. | [ARCD 원본](https://github.com/ecoxial2007/ARegionCD/tree/ddd220db3950fa6283c2a0ee4e4d0ae52d618138) · [공개 FA2 데모](https://github.com/ecoxial2007/ARegionCD#-demo) |
| CAST | 영상 key에만 공간 가중치를 적용한다. ROI .01, 그 밖 영상 key 3, 텍스트·생성 key 1, log-prob CFG 1.5. 이진 위치 마스크와 가중치를 분리하고 실제 FA2에 `log(w)`를 전달한다. Temporal은 현재 CFG에서 0.5 × 직전 보정 전 CFG를 뺀다. 첫 토큰은 기존 CFG를 쓴다. | [CAST 원본](https://github.com/csyifan/CAST/tree/9f709e4dce7aa1812a1dc292ed527766b609199f) |

ARCD FA2는 decoder가 `Phi3FlashAttention2`, vision이 `CLIPAttentionFA2`다. eager 대조는 `Phi3Attention`과 `CLIPSdpaAttention`이다. FA2 Job에서 커널 2,208,128회, 임베딩 훅 1,061회, ROI 가산 훅 0회를 확인했다. ARCD 비교에는 이 공개 실행 경로의 차이들이 함께 반영된다.

`upstream.json`의 `settings`는 초기 비교 설정이다. 최종 조건은 위 표와 [Job 증거의 method settings](../../evidence/cast-table-reproduction/summary.json)에 있으며, 각 Job의 실행 프로토콜이 초기 값을 덮어쓴다. OPERA MIT 원문은 `runner/OPERA-LICENSE`에 있다. 재배포한 CAST·ARCD 구성 및 Apache 코드의 라이선스는 [licenses/](licenses/)에 보존했다. DoLA의 동적 레이어 선택과 점수 계산은 이식 코드에 있고, DoLA 저장소 파일을 별도로 복제하지 않았다.

## 원본 실행 디렉터리 복원과 검증

Git에는 소스, 해시, 집계·검증 요약을 둔다. 모델·LoRA 바이트, 원본 영상, 문항별 정답·예측, ROI와 fixture는 기존 승인된 저장 위치에서 준비한다. `profiles.json`의 `external_members`는 실행 ZIP의 입력 자산과 과거 현장 실행 안내의 원래 이름·해시다. 해당 파일은 기존 원본 ZIP 또는 승인된 추출본에서 읽어야 원래 실행 디렉터리를 복원할 수 있다.

```bash
python3 -B experiments/cast-table-reproduction/stage.py all

python3 -B experiments/cast-table-reproduction/stage.py 507884 \
  --assets ~/projects/의료AI프로젝트/slake-decoding-r2/slake-decoding-arcd-fa2.zip \
  --output /tmp/cast-table-arcd-fa2
```

`stage.py`는 게시 소스를 확인한 후 외부 자산과 원본 manifest를 대조해 디렉터리를 복원한다. 예시는 Mac 로컬 검증이다. 실제 GPU 실행본은 원본 Slurm 환경에 맞춰 계정/파티션/QoS, `cast-phi` 환경, 기존 `cast-spatial-slake-full` 및 승인된 SLAKE fixture와 선행 Job 결과를 요구한다. 다음 표는 공개할 수 있는 실행 의존 관계다.

| 실행 Job | 프로토콜 | 핵심 선행 자료 |
|---|---|---|
| 504946 | CAST Spatial `visual` 및 `public_prompt` | STEP80/84 고정 입력·대조, Spatial 파일럿 결과 |
| 505190 | 초기 5종 비교 | 504946 CAST OFF, 505167 재사용 가능한 파일럿 |
| 505598 | 부록 설정 239문항 비교 | 505190 고정 대조 |
| 506523 | OPERA 원본 Beam 및 ARCD 공개 ROI의 239문항 비교 | 505598·505190 |
| 506573 | 1,061문항 네 baseline | 505190·505598·506523 및 공개 시각 ROI 보관본 |
| 506729 | CAST Temporal ON 1,061문항 | 506573 baseline·505190 CAST OFF |
| 506838 | ARCD 박스 보정·OPERA 되감기 후속 | 506729·506573 증거 |
| 507884 | ARCD FA2 1,061문항 | 506838 eager 대조·506729 CAST ON 및 동일 시각 ROI |

원본 사용자·Ariel 전용 경로를 재현 스크립트에 보존했다. 기존 결과 조회는 Seraph 대화형 터미널에서 실행한다. 신규 실행이 필요한 경우에만 `inspect → prepare → pilot → verify pilot → full`을 사용하고, 동시 사용량은 기존 작업을 합쳐 최대 4GPU다. 제출은 스크립트의 `sbatch` 경로를 사용한다.

```bash
runner=/nas2/data/janthonio03/maip/slake-decoding-arcd-fa2/run.sh
bash "$runner" status full
bash "$runner" verify full
```

`status full`은 Slurm 상태, 완료 수, 실패 수, 최근 로그, 실측 ETA·KST 완료 시각을 표시한다. 완료 결과는 `logs/507884/`, Slurm stdout/stderr는 같은 로그 루트의 `507884_<task>.out`·`.err`에 있다.

Mac에서 이미 가지고 있는 원본을 다시 검증한다.

```bash
repo="$PWD"
archive_dir=~/projects/의료AI프로젝트/slake-decoding-r2/results
python3 -B "$repo/experiments/cast-table-reproduction/runner/verify_download.py" \
  "$archive_dir/507884/slake-decoding-507884.tar.gz" \
  --arcd-eager-reference "$archive_dir/506838/slake-decoding-506838.tar.gz"
```
