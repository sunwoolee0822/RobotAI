# robot_ai2

설문(PHQ-9 / GAD-7) 라벨과 웨어러블·스마트폰 센서 시계열로 우울·불안을 이진 분류하는 연구 저장소.
두 백본(CoFormer, MTM) 위에 PyTorch Lightning 학습 파이프라인을 얹고, **결측이 많은 사람에게도
성능이 유지되도록 결측 패턴을 집단별로 주입하는 증강(group-aware missingness augmentation)** 과
그 효과를 검증하는 분석 코드를 담는다.

같은 저장소에 별도 주제인 **우울 페르소나 프롬프트 실험**(`src/persona/`)도 들어 있다.

## 목차

1. [저장소 구조](#저장소-구조)
2. [설치](#설치)
3. [데이터 배치](#데이터-배치)
4. [파이프라인 한눈에](#파이프라인-한눈에)
5. [전처리](#전처리-srcpreprocess)
6. [결측 그룹 분할과 증강](#결측-그룹-분할과-증강-srcaugment)
7. [학습](#학습)
8. [분석](#분석-srcanalysis)
9. [우울 페르소나 프롬프트 실험](#우울-페르소나-프롬프트-실험-srcpersona)
10. [작업 이력](#작업-이력)

## 저장소 구조

```
RobotAI/
├── build_dataset.py        증강 데이터셋 조립 진입점
├── train_coformer.py       CoFormer 학습 진입점
├── train_mtm.py            MTM 학습 진입점
├── setup.sh                서브모듈 고정 + 패치 적용
├── configs/
│   ├── aug/                증강 설정 (none, rate_only, group_aware_full, ablation_*)
│   ├── coformer/           trans_medical_missing.yml
│   └── mtm/                custom_v2.yaml
├── envs/                   conda 환경 정의 (coformer.yml, mtm.yml)
├── external/               백본 서브모듈 (coformer, mtm) — 수정 금지
├── patches/                coformer-fp16-maskfill.patch
├── src/
│   ├── paths.py            DATA_ROOT / OUTPUTS_ROOT 중앙 설정
│   ├── vendor.py           서브모듈 import용 컨텍스트 매니저
│   ├── preprocess/         step0 ~ step3
│   ├── augment/            그룹 분할, 프로파일, 주입, 검증
│   ├── models/             백본 어댑터 + LightningModule
│   ├── analysis/           pre_*(학습 전) / post_*(학습 후) 분석
│   └── persona/            우울 페르소나 프롬프트 실험
├── persona_prompts/        수집한 페르소나 프롬프트 틀·프로필·사전
├── docs/                   미팅 로그
├── data/                   (git 제외) 원본·캐시·데이터셋
└── outputs/                (git 제외) 체크포인트·표·그림
```

경로는 [src/paths.py](src/paths.py)가 한곳에서 정한다. 데이터나 산출물이 다른 디스크에 있으면
환경변수로 바꾼다.

| 환경변수 | 기본값 | 내용 |
| --- | --- | --- |
| `ROBOTAI_DATA_ROOT` | `<repo>/data` | 원본 데이터, 캐시, 학습용 데이터셋 |
| `ROBOTAI_OUTPUTS_ROOT` | `<repo>/outputs` | 체크포인트, 로그, 분석 표·그림 |

## 설치

### 외부 서브모듈

`external/`에 두 백본 저장소를 git submodule로 고정 커밋에 둔다. 원본은 수정하지 않고,
원본과 다르게 동작해야 하는 부분은 [src/models/](src/models/)의 어댑터(서브클래스, hook)로 처리한다.
fp16 학습에 필요한 최소 수정만 [patches/](patches/)의 패치로 관리한다.

| 경로 | 저장소 | 고정 커밋 |
| --- | --- | --- |
| `external/coformer` | [MediaBrain-SJTU/CoFormer](https://github.com/MediaBrain-SJTU/CoFormer) | `69261dbd2578994f758182fdce8ef36dc2205ed6` |
| `external/mtm` | [zshhans/MTM](https://github.com/zshhans/MTM) | `5cc68179b98647a836aaf75c265d36e777ba56ca` |

클론 직후 또는 서브모듈을 갱신한 뒤 아래를 실행한다. 여러 번 실행해도 안전하다.

```bash
./setup.sh
```

`setup.sh`는 서브모듈을 고정 커밋으로 체크아웃하고 `patches/coformer-fp16-maskfill.patch`를 적용한다.
이 패치는 fp16에서 `-1e10` masked_fill이 overflow해 softmax가 NaN이 되는 문제를 막는다.
`train_coformer.py`는 패치가 빠져 있으면 학습을 시작하지 않고 안내 메시지를 낸다.
패치가 적용된 상태에서는 `git status`에 `external/coformer`가 수정된 것으로 표시되는데 정상이다.

> CoFormer는 LICENSE 파일이 없어 재배포하지 않고 서브모듈로만 참조한다. 원저작권은 MediaBrain-SJTU에 있다.

### conda 환경

두 백본의 의존성이 달라 환경을 따로 둔다. 한 프로세스에서 두 모델을 함께 돌릴 수 없다.

```bash
conda env create -f envs/mtm.yml
```

```bash
conda env create -f envs/coformer.yml
```

| 환경 | 용도 | 핵심 버전 (Python 3.10) |
| --- | --- | --- |
| `mtm` | `train_mtm.py`, `src/preprocess/*`, `src/augment/*`, MTM 쪽 분석 | torch 2.10.0, pytorch-lightning 2.6.1, statsmodels 0.14.6 |
| `coformer` | `train_coformer.py`, CoFormer 쪽 분석 | torch 2.7.0, dgl 2.4.0, pytorch-lightning 2.6.1 |

CoFormer는 GAT 레이어(`GATv2Conv`, `KNNGraph`)를 항상 생성하므로 `dgl`이 필수다.
혼합모형 분석에는 R과 `lme4`, `lmerTest` 패키지가 필요하다.

## 데이터 배치

원시 데이터는 개인정보라 저장소에 포함하지 않는다. `DATA_ROOT` 아래에 다음처럼 둔다.

```
data/
├── survey/                       전체대상자_천안설문_{1..5}회차_인코딩.csv (ID, Timestamp, PHQ9_Score, GAD7_Score ...)
├── wearable/
│   ├── data_YYYY_MM_DD/          웨어러블 export (현재 7개: 2025_02_05 ~ 2026_07_01)
│   ├── 전체대상자_GPS데이터(25~26)/   GPS 원본 csv 23개 (월별 + 탈퇴회원 묶음)
│   └── data_gps/                 step0 산출물 (시간당 이동거리 wide 표)
├── cache/                        step1 산출물 (피험자별 DataFrame pickle)
├── cache_260807/                 이전 캐시 보관본
├── mtm/{phq9,gad7}/
│   ├── datasets/                 baseline, low_missing, high_missing, augmented_*
│   ├── work/                     group_profile.json, low_augmented_*
│   └── group_membership.json     subject별 low/high 분류
├── coformer/{phq9,gad7}/         위와 같은 구조 (packed 포맷)
└── persona/                      페르소나 실험용 사람 대화·원본 프로필
```

- `step1`은 `data/wearable/data_*` 폴더를 전부 읽는다. GPS 원본 폴더는 이름이 `data_`로 시작하지 않아 자동으로 빠진다.
- 캐시를 다시 만들 때는 이전 캐시를 지우지 말고 `data/cache_YYMMDD`로 이름을 바꿔 둔다.

## 파이프라인 한눈에

| 단계 | 명령 | 산출물 |
| --- | --- | --- |
| 0. GPS 변환 | `python -m src.preprocess.step0_gps_wide` | `data/wearable/data_gps/` |
| 1. 캐시 | `python -m src.preprocess.step1_prepare` | `data/cache/` |
| 2. CoFormer 배열 | `python -m src.preprocess.step2_arrays --target phq9` | `data/coformer/phq9/datasets/baseline` |
| 3. MTM 배열 | `python -m src.preprocess.step3_mtm --target phq9` | `data/mtm/phq9/datasets/baseline` |
| 4. low/high 분할 | `python -m src.augment.grouping --format mtm --target phq9` | `low_missing`, `high_missing`, `group_membership.json` |
| 5. 결측 프로파일 | `python -m src.augment.profile --target phq9` | `data/mtm/phq9/work/group_profile.json` |
| 6. 증강 | `python build_dataset.py --aug configs/aug/group_aware_full.yaml --format mtm --target phq9` | `augmented_*` |
| 7. 학습 | `train_mtm.py` / `train_coformer.py` | `outputs/{mtm,coformer}/...` |
| 8. 분석 | `src/analysis/post_*` | `outputs/analysis/...` |

모든 단계는 저장소 루트에서 실행한다. `--target`은 `phq9` 또는 `gad7`이다.

## 전처리 (`src/preprocess/`)

### step0: GPS → 시간당 이동거리

[step0_gps_wide.py](src/preprocess/step0_gps_wide.py)는 GPS 원본(한 행 = 한 사람의 15분 샘플)을
웨어러블 export와 같은 wide 표(시각 × loginId)로 바꿔, step1이 센서 하나로 읽게 한다.

- `(memberSeqNo, regDt)` 중복을 제거한다. 파일 내부 완전 중복, 월별·탈퇴 파일 양쪽에 있는 사람, 월말 자정 행이 해당한다.
- 2026-08-29 이후는 업로드 지연으로 미완성이라 제외한다.
- loginId × 시(hour)로 `distance`(m)를 합산한다. 샘플이 없는 시간은 결측으로 둔다.
- 한반도 밖 좌표는 빼지 않는다. 실제 해외 체류일 수 있기 때문이다.
- 좌표 점프는 step1에서 시간당 150 km 초과 값을 결측으로 바꿔 처리한다.

### step1: 피험자별 캐시

[step1_prepare.py](src/preprocess/step1_prepare.py)는 설문 csv와 센서 export를 읽어 피험자별 DataFrame을
pickle로 저장한다. 가장 오래 걸리는 단계다(1~2시간 이상).

- 산출물: `survey_all.pkl`, `daily_df_cache.pkl`, `minute_df_cache.pkl`, `minute_feat_cache.pkl`, `feature_info.json`
- 센서별 유효 범위를 벗어난 값은 결측으로 바꾼다. `gps_distance`는 0(정지)이 정상값이라 하한을 `< 0`으로만 적용한다.

### step2 / step3: 학습용 배열

- [step2_arrays.py](src/preprocess/step2_arrays.py): CoFormer용 packed 배열(`array.npy`, `time.npy`, `static.npy`, `mask.npy`, `gt.npy`, `split.npy`)
- [step3_mtm.py](src/preprocess/step3_mtm.py): MTM용 dense npz(`processed_data/1.npz`)와 `meta.json`, `feature_columns.json`, `subject_ids.json`, `sample_ids.json`

두 포맷 모두 같은 창 규칙을 쓴다.

- 1시간 단위 슬롯, 창 길이 72슬롯(3일), stride 24슬롯(1일)
- 설문 시점 기준 before/after 각 14일을 앞 9일과 뒤 5일로 나눈다. 앞 9일의 창은 train, 뒤 5일의 창은 val/test(1:2)로 간다.
- 경계에 걸친 창은 버려 train과 val/test가 겹치지 않게 한다.
- 분할은 subject 단위가 아니라 창 단위다.

### 피처 블록

블록 이름의 접두사는 수집 주기다. H = 시간(1h), D = 일(24h), W = EMA.
정의는 [src/augment/grouping.py](src/augment/grouping.py)의 `BLOCKS` 한곳에만 있다.

| 블록 | 피처 |
| --- | --- |
| `H_hr_rr` | hr, rr |
| `H_temp` | core_temp, skin_temp |
| `H_bp_glucose` | bp_sys, bp_dia, glucose |
| `H_gps` | gps_distance (2026-10-28 추가, 결측 구조가 밴드 센서와 달라 별도 블록) |
| `D_spo2` | spo2 |
| `D_hrv` | hrv |
| `D_light_proximity` | light_sensor, proximity |
| `D_step_sleep` | step, distance, screen_time, wake/sleep/deep/rem/light/total sleep time |
| `W_ema` | EMA_Anxiety, EMA_Depression, EMA_Sleep, EMA_Stress |

## 결측 그룹 분할과 증강 (`src/augment/`)

이 패키지가 논문의 핵심 방법이다. `verify.py`를 빼면 numpy/pandas만 쓴다.

| 파일 | 역할 |
| --- | --- |
| [grouping.py](src/augment/grouping.py) | 결측률 기준 low/high 분할. 블록·수집주기 정의의 단일 출처 |
| [profile.py](src/augment/profile.py) | low vs high의 블록·디바이스별 결측 패턴 프로파일 → `group_profile.json` |
| [inject.py](src/augment/inject.py) | 저장 포맷과 무관한 주입 로직 `inject_group_aware()` |
| [packing.py](src/augment/packing.py) | CoFormer packed ↔ dense NaN 격자 변환 |
| [build.py](src/augment/build.py) | 포맷별 로드·저장 드라이버, `ABLATIONS` 정의 |
| [verify.py](src/augment/verify.py) | 증강된 low가 high 분포에 가까워졌는지 검증 |

### low / high 분할

1. 수집주기 bin 안에 값이 하나라도 있으면 bin 전체를 관측값으로 채운다(`apply_period_fill`).
2. subject 단위 결측률을 잰다.
3. 결측률 순위의 중앙값으로 low / high 두 그룹을 나눈다.
4. 학습 표본 수가 같도록 많은 쪽을 무작위로 줄인다.

### 주입 방식

low_missing 학습 데이터에 high_missing의 결측 패턴을 주입해 "전체가 high 수준 결측"인 학습셋을 만든다.

- 목표는 그 (셀, 라벨) 집단의 high 결측률이다. 새로 넣을 양은 `목표 − 현재 결측률`로 미리 정한다.
- 이미 결측인 슬롯은 그대로 두고, 관측된 슬롯에서만 새로 고른다(naive union이 아니다).
- burst 분기와 bin 분기 모두 남은 예산만큼만 넣어 목표 결측률을 넘지 않는다.
- **train split에만 주입한다.** val/test는 원본 그대로다. 원본 스크립트는 전체를 합친 뒤 주입해 평가셋에도 합성 결측이 섞였고, 이를 고쳤다.

### 증강 조건 (9개)

셀 축 세 개(age, sex, patient)와 burst 재현 여부로 정의한다. burst=1인 여덟 조건이 2^3 큐브를 모두 채운다.

| 조건 | age | sex | patient | burst | 비고 |
| --- | --- | --- | --- | --- | --- |
| `augmented_uniform` | 0 | 0 | 0 | 1 | 셀 없음 |
| `augmented_age` | 1 | 0 | 0 | 1 | |
| `augmented_sex` | 0 | 1 | 0 | 1 | 2026-09-10 추가 |
| `augmented_patient` | 0 | 0 | 1 | 1 | 2026-09-10 추가 |
| `augmented_age_sex` | 1 | 1 | 0 | 1 | |
| `augmented_age_patient` | 1 | 0 | 1 | 1 | 2026-09-10 추가 |
| `augmented_sex_patient` | 0 | 1 | 1 | 1 | 2026-09-10 추가 |
| `augmented_full` | 1 | 1 | 1 | 1 | 논문 표에서는 `age_sex_patient`로 표기 |
| `augmented_rate_only` | 1 | 1 | 1 | 0 | full과 같은 셀, 결측률만 맞춤 |

참조 조건은 `baseline`(high+low 전체, 증강 없음), `low_missing`, `high_missing`이다.

`configs/aug/`에는 처음 다섯 사다리 조건의 yaml만 있다. 2026-09-10에 추가한 네 조건은 `build.py`를 직접 실행한다.

```bash
python build_dataset.py --aug configs/aug/group_aware_full.yaml --format mtm --target phq9
```

```bash
python -m src.augment.build --format mtm --target phq9 --ablation sex_patient
```

yaml에서 실제로 읽는 필드는 `method`와 `ablation`뿐이다. 나머지 필드는 참고용 주석이다.

## 학습

```bash
python train_mtm.py --target phq9 --datapath data/mtm/phq9/datasets/low_missing --wandb_name mtm_low_missing
```

```bash
python train_coformer.py --target phq9 --data_root data/coformer/phq9/datasets/low_missing/ --wandb_name coformer_low_missing
```

| | MTM | CoFormer |
| --- | --- | --- |
| 설정 파일 | `configs/mtm/custom_v2.yaml` | `configs/coformer/trans_medical_missing.yml` |
| 데이터 인자 | `--datapath` | `--data_root`, `--split_path`(기본 `<data_root>/split.npy`) |
| 데이터 모양 | `meta.json`에서 채널 수·길이 자동 인식 | `--static_dim 4`(sex/age/height/weight) |
| 공통 인자 | `--target`, `--seed`, `--gpu`, `--subset`, `--wandb_name`, `--no_wandb` | 같음 |
| 그 외 | `--cfg_path` | `--precision {bf16-mixed,16-mixed,32-true}`, `--num_layers 8`, `--d_model 256`, `--num_neighbors 30` |

산출물은 `outputs/{mtm,coformer}/{target}/{데이터셋 이름}/seed_{seed}/`에 쌓인다.
GPU 작업은 Slurm(`sbatch`)으로 제출한다. 로그인 노드에는 GPU가 없다.

## 분석 (`src/analysis/`)

파일 이름 접두사로 시점을 나눈다. `pre_`는 학습 전(데이터 자체), `post_`는 학습된 체크포인트가 필요한 분석이다.

### 학습 전 (`pre_`)

| 스크립트 | 내용 | 산출 위치 |
| --- | --- | --- |
| [pre_missing_rate.py](src/analysis/pre_missing_rate.py) | 피처별 결측률, 시간·요일 주기성, 결측 구간 길이 (F1~F3, A1) | `outputs/analysis/missing_rate/plots/` |
| [pre_demo_by_target.py](src/analysis/pre_demo_by_target.py) | PHQ-9 / GAD-7 각각 인구통계 × 결측률 비모수 검정. 증강 셀 선택 근거 (F4~F8) | `outputs/analysis/missing_rate/{target}/` |
| [pre_label_compare.py](src/analysis/pre_label_compare.py) | 환자/대조, 나이×성별 셀별 결측률 비교의 공용 함수 | 위와 같음 |
| [pre_verify_missrate_group.py](src/analysis/pre_verify_missrate_group.py) | 분석용 low/high 분류가 학습 데이터 분할과 일치하는지 확인하는 회귀 가드 | 콘솔 |
| [pre_gps_inventory.py](src/analysis/pre_gps_inventory.py) | GPS 원본 23개 파일의 입수 구조 인벤토리(파일별·사람별·일별 요약, 샘플링 간격) | `outputs/analysis/gps_inventory/` |
| [pre_label_window_coverage.py](src/analysis/pre_label_window_coverage.py) | 설문 라벨마다 before/after 14일 창에 센서·EMA·GPS가 있는지 세어 `keep` 플래그 생성 | `outputs/analysis/label_window_coverage/` |

### 학습 후: 결측률 구간별 성능 (논문 5.4)

모든 조건을 같은 시험지(baseline test)에서 fp32로 다시 추론해 비교한다.
학습 때 `trainer.test()`가 남긴 수치와 섞어 쓰지 않는다.

```bash
python -m src.analysis.post_missrate_group_performance --model mtm
```

```bash
python -m src.analysis.post_missrate_group_performance --model coformer
```

```bash
python -m src.analysis.post_missrate_group_performance --merge
```

모델마다 conda 환경이 달라 따로 돌린 뒤 `--merge`로 합친다. 창 단위 추론 CSV는
`outputs/analysis/test_dataset/`에 저장된다(이전 이름 `lmm_effect_size`).

| 스크립트 | 내용 |
| --- | --- |
| [post_missrate_group_performance.py](src/analysis/post_missrate_group_performance.py) | 조건 × 결측률 그룹(low/high) × 지표(Accuracy/F1/AUROC/AUPRC) seed별 표 |
| [post_missrate_group_table.py](src/analysis/post_missrate_group_table.py) | 사다리 관점 결과표(md/tex). 본문 표와 Appendix 표 |
| [post_aug_factor_table.py](src/analysis/post_aug_factor_table.py) | 2^3 큐브 관점 결과표. 참조 3행 + 증강 7행 |
| [post_missrate_group_bars.py](src/analysis/post_missrate_group_bars.py) | 타깃별 4×2 요약 막대(컬러, y 0~1 고정) |
| [post_missrate_group_bars_paper.py](src/analysis/post_missrate_group_bars_paper.py) | 논문 제출용. 흑백 인쇄 대응, 패널별 y축 범위, 2×2 레이아웃, delta 모드 |

산출물은 `outputs/analysis/missrate_group_performance/`에 모인다.

### 학습 후: ΔNLL 혼합모형 (논문 5.5)

증강이 high 그룹 예측을 얼마나 개선하는지를 subject 단위 ΔNLL로 검정한다.

```
ΔNLL(subject, seed, strategy) = mean_w[ nll_strategy(w) − nll_high_missing(w) ]
```

```bash
python -m src.analysis.post_build_lmm_input
```

```bash
Rscript src/analysis/post_lmm_delta_nll.R
```

```bash
python -m src.analysis.post_lmm_report
```

| 스크립트 | 내용 |
| --- | --- |
| [post_build_lmm_input.py](src/analysis/post_build_lmm_input.py) | 창 단위 추론 CSV → long 표(행 = model × subject × seed × strategy, 9전략 × 3seed = subject당 27행). 축 코딩표 `AXIS`의 단일 출처 |
| [post_lmm_delta_nll.R](src/analysis/post_lmm_delta_nll.R) | lme4 적합. MAIN(축 가법)과 INT(age×sex×patient 포화), LRT |
| [post_lmm_burst_slope.R](src/analysis/post_lmm_burst_slope.R) | 민감도 분석. burst에 subject 랜덤기울기를 넣어도 β_burst가 유지되는지 |
| [post_lmm_report.py](src/analysis/post_lmm_report.py) | 결과를 `outputs/analysis/lmm/lmm_report.md` 한 문서로 정리 |

모형과 해석:

- `MAIN: delta_nll ~ (age_aug + sex_aug + patient_aug + burst_aug) * model + 공변량 + (1 | subject_id)`
- MAIN의 축 주효과는 다른 축 상태를 평균해 그 축을 켤 때의 변화다. 음수면 개선이다.
- 전략별 값은 INT(포화) 모형의 적합값으로 읽는다.
- `burst_aug`는 `full − rate_only` 한 쌍으로만 식별된다. 다른 축과의 상호작용은 검정할 수 없다.
- 축 코딩은 Python의 `AXIS`에만 있고, R 스크립트와 리포트는 입력 CSV의 축 열을 읽는다. 축 열이 없으면 `post_build_lmm_input.py`를 다시 실행한다.

### 학습 후: 그 외

| 스크립트 | 내용 |
| --- | --- |
| [post_lmm_performance.py](src/analysis/post_lmm_performance.py) | 창 단위 예측을 인구통계·결측률과 함께 회귀(GEE)에 넣는 분석, partial-effect 그림 |
| [post_subgroup_cm.py](src/analysis/post_subgroup_cm.py) | 성별×나이 셀별 confusion matrix, F1 히트맵, 결측률 4분위별 F1 |
| [post_attention_viz.py](src/analysis/post_attention_viz.py) | CoFormer(GAT edge attention), MTM(Temporal / TokenMixing / Channel) attention 시각화 |

## 우울 페르소나 프롬프트 실험 (`src/persona/`)

위 센서 연구와 별개 주제다. 논문에 나온 우울 환자 페르소나 프롬프트를 LLM에 넣고, 실제 사람 대화의
대답 자리를 모델 대답으로 갈아끼운 뒤 우울 언어 지표와 챗봇 구분 지표를 잰다.
자세한 방법·결과·한계는 [docs/persona_meeting_log_2026-11-19.md](docs/persona_meeting_log_2026-11-19.md)에 있다.

| 파일 | 역할 |
| --- | --- |
| [render_prompts.py](src/persona/render_prompts.py) | 프롬프트 틀(YAML)에 프로필(JSON)을 채워 시스템 프롬프트 생성 |
| [generate.py](src/persona/generate.py) | LLM으로 대답 생성. 조건: `persona` / `plain`("그냥 사람") / `none` |
| [run_generate.sbatch](src/persona/run_generate.sbatch) | GPU 노드 제출 스크립트 |
| [metrics.py](src/persona/metrics.py) | 지표 10개 계산과 막대그래프 |
| [build_reference.py](src/persona/build_reference.py) | 정상군 기준 텍스트(NUS SMS 미국 발신자, DailyDialog) 구성 |
| `try_render.py` | jinja2 연습용 4줄 파일 |

```bash
sbatch src/persona/run_generate.sbatch --model Qwen/Qwen2.5-7B-Instruct
```

```bash
python -m src.persona.metrics --from-eeyore
```

- **프롬프트 자료** (`persona_prompts/`): PatientHub 프롬프트 틀 16개와 프로필 7종, Eeyore 저장소 파일, CACTUS, VADER 사전. 외부에서 받은 자료다.
- **실험**: ESConv 183건, DailyDialog 480건의 대답 갈아끼우기와 TalkDep 프로필 12명에게 질문 10개.
- **모델**: Llama-3.1-8B-Instruct, Qwen2.5-7B/32B-Instruct, Mistral-7B-Instruct-v0.3. temperature 0.7, top-p 0.9.
- **지표**: 우울 4개(1인칭 단수, 부정·긍정 정서어, 절대어)와 챗봇 구분 6개(발화 길이, 지문, 소문자 시작, 끝 구두점 없음, 쉼표, 이모지).
- **1차 결과 (2026-11-19)**: 페르소나를 넣으면 부정어가 사람 수준까지 올라가지만, 대답 길이가 사람의 2~3배이고 문장 형식에서 사람과 구분된다.
- **한계**: 검사 점수가 있는 실제 우울군 대화 데이터가 아직 없다. ESConv의 우울 단계는 LLM이 붙인 라벨이다.
- 산출물은 `outputs/persona/{rendered,gen,metrics}/`에 있다.

## 작업 이력

| 날짜 | 내용 |
| --- | --- |
| 2026-08-07 | 캐시 생성(`data/cache_260807`로 보관) |
| 2026-08-21 | 평가를 baseline test 단일 pool로 고정. low/high 분류 일치 검증 스크립트 추가 |
| 2026-09-04 | 5.4 표·그림 사양 확정(타깃별 4×2 막대, 본문 high / Appendix low) |
| 2026-09-08 | ΔNLL 혼합모형을 축 요인 분해 코딩으로 재수행 |
| 2026-09-10 | off-ladder 증강 조건 4개 추가(sex, patient, age_patient, sex_patient) |
| 2026-09-15 | 논문 제출용 흑백 막대그림 스크립트 |
| 2026-09-21 | 재추론 반복 버그 수정(파일 완결 판정을 핵심 열로 한정) |
| 2026-09-22 | LMM에 9전략 합류. 2^3 큐브 포화로 축 간 상호작용 검정 가능 |
| 2026-10-28 | GPS 채널 추가(step0, `H_gps` 블록). 센서 폴더를 `data_*` 전체로 확장(7개) |
| 2026-11-19 | 우울 페르소나 프롬프트 실험 1차 결과와 미팅 로그 |

## 참고

- CoFormer: https://github.com/MediaBrain-SJTU/CoFormer
- MTM: https://github.com/zshhans/MTM
- PatientHub: https://github.com/Sahandfer/PatientHub
