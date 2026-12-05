#!/usr/bin/env Rscript
# post_lmm_delta_nll.R  (0908 요인 분해 코딩, 타깃당 1개 모형; 0922 off-ladder arm 4개 합류 — 2^3 큐브 포화)
# ==================================================================
# 입력: post_build_lmm_input.py 가 만든 outputs/analysis/lmm/lmm_input_{target}.csv
#   행 = (model, target, subject_id, seed, strategy) + 축 열 age_aug/sex_aug/patient_aug/burst_aug
#   (축 코딩표는 post_build_lmm_input.AXIS 하나만 유지 — 여기서 다시 정의하지 않는다. lmm_axis.csv 참고)
#   ΔNLL = NLL_strategy − NLL_high_missing   (subject 창 평균, seed-matched, high group subject 만)
#   음수 = 그 전략으로 학습한 모델이 high_missing 단독 학습보다 NLL 이 낮다(보정이 좋다).
#
# 설계 (9 전략):
#   burst=1 큐브 8칸: uniform(0,0,0) age sex patient age_sex age_patient sex_patient full(1,1,1)
#   + rate_only = full 셀에서 burst 만 끈 것 (1,1,1,0)
#   -> age/sex/patient 는 2^3 이 포화되어 주효과와 2원 3개 + 3원 1개 상호작용이 모두 식별된다.
#   -> burst_aug 는 여전히 rate_only 한 칸으로만 식별 (full − rate_only). 다른 축과의 상호작용은 불가.
#
# 모형 (target 마다 1개, model 은 고정효과로 포함 — 모델별 분리 금지):
#   MAIN : delta_nll ~ (age_aug + sex_aug + patient_aug + burst_aug) * model + age_z + sex_F + patient + seed + (1 | subject_id)
#          축 주효과 = 다른 축 상태를 평균한 "축을 켜는 평균 효과" (더 이상 사다리 한 칸이 아님).
#   INT  : delta_nll ~ (age_aug * sex_aug * patient_aug + burst_aug) * model + ...
#          큐브에 대해 포화 모형. 칸별 적합값이 곧 (공변량 보정된) 전략별 ΔNLL.
#   ADD  : delta_nll ~ (age_aug + sex_aug + patient_aug + burst_aug) + model + ...    (전략축 × model 상호작용 없음)
#   보고 = MAIN 의 summary() 고정효과 (REML, Satterthwaite) + INT 고정효과(fixef_int_{target}.csv, 상호작용 항 해석용).
#   Appendix LRT (ML 적합, anova):
#     LRT-1  MAIN vs INT  : 축 간 상호작용(age×sex, age×patient, sex×patient, age×sex×patient, 각각 ×model 포함 → df 8).
#                            옛 사다리 설계에서는 열이 겹쳐 df=0 이었다(0908). 지금은 실제 검정.
#     LRT-2  ADD  vs MAIN : 전략 요인(4축, burst 포함) × model 상호작용 (모델에 따라 축 효과가 다른가).
#   emmeans / 순위표 / 조건별 델타표는 만들지 않는다.
#
# 사용법:
#   conda activate r_lmm   (또는 /home/hail/anaconda3/envs/r_lmm/bin/Rscript)
#   Rscript src/analysis/post_lmm_delta_nll.R [--input_dir outputs/analysis/lmm] [--out_dir outputs/analysis/lmm/fits_factor]
#          [--targets phq9,gad7] [--model_ref mtm] [--no_seed_fixed]
# 출력 (out_dir):
#   fixef_{target}.csv        MAIN 고정효과 (REML, Satterthwaite)
#   fixef_int_{target}.csv    INT 고정효과 (REML, Satterthwaite) — 축 간 상호작용 항
#   varcomp_{target}.csv      분산성분 + ICC
#   lrt_{target}.csv          Appendix LRT 2건 (ML)
#   summary_{target}.txt      summary(MAIN) 원문 + LRT 원문
#   lmm_factor_report.md      두 타깃 고정효과 표 + Appendix

suppressPackageStartupMessages({ library(lme4); library(lmerTest); library(performance) })

args <- commandArgs(trailingOnly = TRUE)
get_arg <- function(flag, default) { i <- match(flag, args); if (is.na(i) || i == length(args)) default else args[i + 1] }
has_flag <- function(flag) flag %in% args
input_dir  <- get_arg("--input_dir", "outputs/analysis/lmm")
out_dir    <- get_arg("--out_dir",   file.path(input_dir, "fits_factor"))
targets    <- strsplit(get_arg("--targets", "phq9,gad7"), ",")[[1]]
model_ref  <- get_arg("--model_ref", "mtm")
seed_fixed <- !has_flag("--no_seed_fixed")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
ctrl <- lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))

AXES_ALL <- c("age_aug", "sex_aug", "patient_aug", "burst_aug")

fmt  <- function(x, d = 4) formatC(x, digits = d, format = "f")
pfmt <- function(p) ifelse(is.na(p), "", ifelse(p < 1e-4, formatC(p, digits = 2, format = "e"), fmt(p, 4)))
stars <- function(p) ifelse(is.na(p), "", ifelse(p < .001, "***", ifelse(p < .01, "**", ifelse(p < .05, "*", "ns"))))
md_table <- function(df) {
  hdr <- paste0("| ", paste(names(df), collapse = " | "), " |")
  sep <- paste0("|", paste(rep("---", ncol(df)), collapse = "|"), "|")
  rows <- apply(df, 1, function(r) paste0("| ", paste(r, collapse = " | "), " |"))
  paste(c(hdr, sep, rows), collapse = "\n")
}
conv_msg <- function(m) if (is.null(m@optinfo$conv$lme4$messages)) "ok" else paste(m@optinfo$conv$lme4$messages, collapse = "; ")

report <- c("# ΔNLL 혼합모형 — 요인 분해 코딩 (0922: off-ladder arm 합류, 2^3 큐브 포화)\n",
            sprintf("입력 `%s/lmm_input_{target}.csv` · 적합 `src/analysis/post_lmm_delta_nll.R` (lme4 + lmerTest) · 산출 `%s/`\n", input_dir, out_dir),
            "\n## 1. 반응변수\n",
            "subject i, model m, 전략 s, seed k:\n",
            "```\nNLL_{i,m,s,k}  = mean_{w ∈ windows(i)} −log p_{m,s,k}(y_w | x_w)      (high group subject, canonical pool)\n",
            "ΔNLL_{i,m,s,k} = NLL_{i,m,s,k} − NLL_{i,m,high_missing,k}                (같은 seed 의 high_missing 단독 학습 모델이 기준)\n```\n",
            "음수 = 그 전략이 high_missing 보다 NLL 낮음(좋음). 단위 nat.\n",
            "\n## 2. 전략 코딩 (증강 축 0/1 요인 분해; 표는 lmm_axis.csv)\n",
            "\nage/sex/patient 세 축은 burst=1 인 8개 전략으로 2^3 큐브가 포화된다. MAIN 의 축 주효과는 다른 축 상태를 평균한 \"축을 켜는 평균 효과\"이고, ",
            "칸별 값(전략별 ΔNLL)은 INT(포화) 모형의 적합값으로 읽는다. ",
            "**β_burst_aug = full − rate_only** (같은 Sex×AgeGroup×label 셀에서 burst 패턴 재현 vs 결측률만 매칭; 음수 = burst 개선 — 논문 핵심 가설 항).\n",
            "\nburst_aug 는 rate_only 한 조건으로만 0 이 되므로 β_burst_aug 는 full vs rate_only 한 쌍의 대비로 식별된다: ",
            "패턴 효과는 가장 세밀한 셀(full) granularity 에서만 검정된 것이며, \"age 셀에서도 burst 가 이기는가\"는 여전히 답할 수 없다(limitation). ",
            "절편 β0 은 네 축이 모두 0 인 가상 조건(uniform 에서 burst 를 끈 것)이라 단독 해석하지 않는다.\n",
            "\n## 3. 모형 (타깃당 1개, model 고정효과 포함)\n",
            "```\nΔNLL_{imsk} = β0 + β_A·A_s + β_S·S_s + β_P·P_s + β_B·B_s\n",
            "            + β_M·M_m + β_AM·(A_s·M_m) + β_SM·(S_s·M_m) + β_PM·(P_s·M_m) + β_BM·(B_s·M_m)\n",
            "            + β_age·age_z_i + β_sex·sexF_i + β_pat·patient_i + γ_k\n",
            "            + u_i + ε_{imsk},      u_i ~ N(0, σ_u²),  ε ~ N(0, σ_e²)\n",
            sprintf("A/S/P/B = age_aug/sex_aug/patient_aug/burst_aug,  M = 1[model = coformer] (기준 %s),  γ_k = seed 고정효과,  u_i = subject 랜덤절편\n```\n", model_ref),
            "R: `lmer(delta_nll ~ (age_aug + sex_aug + patient_aug + burst_aug) * model + age_z + sex_F + patient + seed + (1 | subject_id))`  ",
            "REML, Satterthwaite df. age_z = 나이 표준화(1 SD), sex_F = 여성, patient = subject 대표 라벨.\n")

for (target in targets) {
  f <- file.path(input_dir, sprintf("lmm_input_%s.csv", target))
  if (!file.exists(f)) { cat(sprintf("[!] 없음: %s\n", f)); next }
  d <- read.csv(f, stringsAsFactors = FALSE)
  d <- d[d$missrate_group == "high", ]
  miss_ax <- setdiff(AXES_ALL, names(d))
  if (length(miss_ax)) stop(sprintf("%s: 축 열 없음 %s — post_build_lmm_input.py 를 다시 실행", target, paste(miss_ax, collapse = ",")))
  extra <- unique(d$strategy[is.na(d$age_aug)])
  if (length(extra)) { cat(sprintf("[!] %s: 축 코딩 없는 전략 제외: %s\n", target, paste(extra, collapse = ","))); d <- d[!is.na(d$age_aug), ] }
  n_na <- sum(!complete.cases(d[, c("delta_nll", "age", "sex_F", "patient")]))
  d <- d[complete.cases(d[, c("delta_nll", "age", "sex_F", "patient")]), ]
  AXIS <- unique(d[order(d$burst_aug, decreasing = TRUE), c("strategy", AXES_ALL)]); rownames(AXIS) <- NULL
  axes <- AXES_ALL
  const_axes <- axes[sapply(axes, function(a) length(unique(d[[a]])) < 2)]
  if (length(const_axes)) cat(sprintf("[!] %s: 상수 축 제외(해당 전략 없음): %s\n", target, paste(const_axes, collapse = ",")))
  axes <- setdiff(axes, const_axes)
  has_burst <- "burst_aug" %in% axes
  if (!(model_ref %in% d$model)) model_ref <- sort(unique(d$model))[1]
  d$model      <- relevel(factor(d$model), ref = model_ref)
  d$subject_id <- factor(d$subject_id)
  d$seed       <- factor(d$seed)
  d$age_z      <- as.numeric(scale(d$age))

  cat(sprintf("\n==================== %s ====================\n", target))
  cat(sprintf("rows=%d subjects=%d models=%s seeds=%d | NA 제거 %d행\n", nrow(d), nlevels(d$subject_id),
              paste(levels(d$model), collapse = ","), nlevels(d$seed), n_na))
  print(with(d, table(model, strategy)))
  if (target == targets[1]) report <- c(report, "\n전략 코딩표 (입력 CSV 의 축 열):\n\n", md_table(AXIS), "\n")

  seed_term <- if (seed_fixed && nlevels(d$seed) > 1) " + seed" else ""
  cov_rhs <- sprintf("age_z + sex_F + patient%s", seed_term)
  axes_sum <- paste(axes, collapse = " + ")
  axes_int <- paste(c(paste(setdiff(axes, "burst_aug"), collapse = " * "), if (has_burst) "burst_aug"), collapse = " + ")
  f_main <- as.formula(sprintf("delta_nll ~ (%s) * model + %s + (1 | subject_id)", axes_sum, cov_rhs))
  f_int  <- as.formula(sprintf("delta_nll ~ (%s) * model + %s + (1 | subject_id)", axes_int, cov_rhs))
  f_add  <- as.formula(sprintf("delta_nll ~ %s + model + %s + (1 | subject_id)", axes_sum, cov_rhs))
  cat("MAIN:", deparse1(f_main), "\n")

  # ---- Appendix LRT (ML) ----
  m_main_ml <- lmer(f_main, data = d, REML = FALSE, control = ctrl)
  m_int_ml  <- suppressMessages(lmer(f_int, data = d, REML = FALSE, control = ctrl))
  m_add_ml  <- lmer(f_add,  data = d, REML = FALSE, control = ctrl)
  dropped <- setdiff(colnames(model.matrix(lme4::nobars(f_int), d)), names(fixef(m_int_ml)))  # 고정효과 열만
  lrt1 <- anova(m_main_ml, m_int_ml)
  lrt2 <- anova(m_add_ml, m_main_ml)
  cols <- c("npar", "AIC", "BIC", "logLik", "Chisq", "Df", "Pr(>Chisq)")
  lrt <- rbind(
    data.frame(test = "LRT-1 aug-axis interaction (MAIN vs INT: age×sex, age×patient, sex×patient, age×sex×patient, each ×model)",
               model = c("MAIN", "INT"), lrt1[, cols], row.names = NULL, check.names = FALSE),
    data.frame(test = sprintf("LRT-2 strategy-axis(%s) × model (ADD vs MAIN)", paste(axes, collapse = ",")),
               model = c("ADD", "MAIN"), lrt2[, cols], row.names = NULL, check.names = FALSE))
  lrt$note <- ""
  lrt$note[2] <- if (length(dropped)) sprintf("rank-deficient: dropped %d aliased column(s): %s", length(dropped), paste(dropped, collapse = ", ")) else "all interaction columns identifiable"
  write.csv(lrt, file.path(out_dir, sprintf("lrt_%s.csv", target)), row.names = FALSE)

  # ---- 보고용 MAIN (REML) ----
  m <- lmer(f_main, data = d, REML = TRUE, control = ctrl)
  s <- summary(m)
  fe <- as.data.frame(coef(s)); fe$term <- rownames(fe); rownames(fe) <- NULL
  names(fe) <- c("estimate", "se", "df", "t", "p", "term"); fe <- fe[, c("term", "estimate", "se", "df", "t", "p")]
  fe$sig <- stars(fe$p)
  write.csv(fe, file.path(out_dir, sprintf("fixef_%s.csv", target)), row.names = FALSE)
  # INT (REML) 고정효과 — 상호작용 항 해석용
  m_int <- suppressMessages(lmer(f_int, data = d, REML = TRUE, control = ctrl))
  fe_int <- as.data.frame(coef(summary(m_int))); fe_int$term <- rownames(fe_int); rownames(fe_int) <- NULL
  names(fe_int) <- c("estimate", "se", "df", "t", "p", "term"); fe_int <- fe_int[, c("term", "estimate", "se", "df", "t", "p")]
  fe_int$sig <- stars(fe_int$p)
  write.csv(fe_int, file.path(out_dir, sprintf("fixef_int_%s.csv", target)), row.names = FALSE)
  vc <- as.data.frame(VarCorr(m))
  icc <- tryCatch(performance::icc(m)$ICC_adjusted, error = function(e) NA_real_)
  vcomp <- data.frame(component = c("subject_id (u_i)", "residual"), variance = vc$vcov, sd = vc$sdcor,
                      icc_adj = c(icc, NA), convergence = c(conv_msg(m), NA), n_rows = nrow(d), n_subjects = nlevels(d$subject_id))
  write.csv(vcomp, file.path(out_dir, sprintf("varcomp_%s.csv", target)), row.names = FALSE)

  sink(file.path(out_dir, sprintf("summary_%s.txt", target)))
  cat(sprintf("%s  rows=%d subjects=%d model_ref=%s seed_fixed=%s convergence=%s ICC_adj=%s\n\n",
              target, nrow(d), nlevels(d$subject_id), model_ref, seed_fixed, conv_msg(m), fmt(icc, 3)))
  cat("ΔNLL = NLL_strategy − NLL_high_missing (high group subject, seed-matched)\n\n")
  print(s)
  cat("\n--- Appendix LRT (ML) ---\n"); print(lrt1); cat("\n"); print(lrt2)
  cat(sprintf("\nINT dropped (aliased) columns: %s\n", if (length(dropped)) paste(dropped, collapse = ", ") else "(none)"))
  cat("\n--- INT fixed effects (REML) ---\n"); print(summary(m_int)$coefficients)
  sink()

  cat(sprintf("convergence=%s  ICC_adj=%s\n", conv_msg(m), fmt(icc, 3)))
  print(fe, row.names = FALSE, digits = 4)
  cat(sprintf("LRT-1 (aug interaction) df=%s p=%s [dropped: %s]\nLRT-2 (axis×model) chisq=%s df=%s p=%s\n",
              lrt1$Df[2], pfmt(lrt1$`Pr(>Chisq)`[2]), paste(dropped, collapse = ", "),
              fmt(lrt2$Chisq[2], 2), lrt2$Df[2], pfmt(lrt2$`Pr(>Chisq)`[2])))

  # ---- report ----
  fe_md <- data.frame(term = fe$term, estimate = fmt(fe$estimate), SE = fmt(fe$se), df = formatC(fe$df, digits = 0, format = "f"),
                      t = fmt(fe$t, 2), p = pfmt(fe$p), sig = fe$sig)
  report <- c(report,
              sprintf("\n## 4.%d %s — MAIN 고정효과 (summary(), REML, Satterthwaite)\n", match(target, targets), toupper(target)),
              sprintf("rows=%d, subjects=%d, model 기준=%s, seed 고정효과=%s, 수렴=%s, σ_u=%s, σ_e=%s, ICC_adj=%s\n\n",
                      nrow(d), nlevels(d$subject_id), model_ref, seed_fixed, conv_msg(m), fmt(vc$sdcor[1], 3), fmt(vc$sdcor[2], 3), fmt(icc, 3)),
              md_table(fe_md), "\n",
              "\n읽는 법: `age_aug`/`sex_aug`/`patient_aug` 는 기준 model 에서 다른 축 상태를 평균해 그 축을 켤 때의 ΔNLL 변화, `burst_aug` 는 full − rate_only (음수 = 개선). ",
              sprintf("`age_aug:modelcoformer` 등은 coformer 에서 그 칸의 추가 변화(coformer 의 칸 효과 = 주효과 + 상호작용). `modelcoformer` 는 축이 모두 기준일 때의 모델 차이.\n"))
  if (has_burst) {
    bB <- fe[fe$term == "burst_aug", ]; bBM <- fe[fe$term == "burst_aug:modelcoformer", ]
    co_b <- bB$estimate + bBM$estimate
    report <- c(report, sprintf("\n**burst (full − rate_only)**: %s = %s (SE %s, p=%s) → coformer = %s + %s = %s. 음수 = burst 패턴 재현이 결측률만 매칭보다 좋음.\n",
                                model_ref, fmt(bB$estimate), fmt(bB$se), pfmt(bB$p), fmt(bB$estimate), fmt(bBM$estimate), fmt(co_b)))
    if (target == "gad7") report <- c(report, "GAD-7 주의: rate_only 는 full 과 같은 Sex×AgeGroup×label 셀을 쓰므로 GAD-7 의 셀 희소성(환자 subject 189명, 최소 셀 3명; outputs/analysis/missing_rate/comparison_report.md 참고)을 그대로 물려받는다. GAD-7 의 β_burst_aug 는 잡음일 수 있어 PHQ-9 쪽이 주 결과.\n")
  }
  lrt_md <- data.frame(test = lrt$test, model = lrt$model, npar = lrt$npar, AIC = fmt(lrt$AIC, 1), BIC = fmt(lrt$BIC, 1),
                       logLik = fmt(lrt$logLik, 1), Chisq = ifelse(is.na(lrt$Chisq), "", fmt(lrt$Chisq, 2)),
                       Df = ifelse(is.na(lrt$Df), "", lrt$Df), p = pfmt(lrt$`Pr(>Chisq)`))
  int_terms <- fe_int[grepl(":", fe_int$term) & !grepl("model", sub(".*:", "", fe_int$term)) | grepl("_aug:.*_aug", fe_int$term), ]
  int_md <- data.frame(term = int_terms$term, estimate = fmt(int_terms$estimate), SE = fmt(int_terms$se), p = pfmt(int_terms$p), sig = int_terms$sig)
  report <- c(report, sprintf("\n### Appendix A.%d %s — LRT (ML 적합)\n", match(target, targets), toupper(target)),
              md_table(lrt_md), "\n",
              if (length(dropped)) sprintf("\nLRT-1: lme4 가 떨어뜨린 열 %s — 일부 상호작용이 식별되지 않음.\n", paste(sprintf("`%s`", dropped), collapse = ", "))
              else sprintf("\nLRT-1: 9개 전략으로 age×sex×patient 큐브가 포화되어 상호작용 열이 모두 식별된다. χ²(%s)=%s, p=%s.\n", lrt1$Df[2], fmt(lrt1$Chisq[2], 2), pfmt(lrt1$`Pr(>Chisq)`[2])),
              sprintf("LRT-2: 전략 축 × model 상호작용 χ²(%s)=%s, p=%s.\n", lrt2$Df[2], fmt(lrt2$Chisq[2], 2), pfmt(lrt2$`Pr(>Chisq)`[2])),
              "\nINT 모형의 축 간 상호작용 항 (REML):\n\n", md_table(int_md), "\n")
}

report <- c(report, "\n## 5. 주의\n",
            "- ΔNLL 의 기준은 항상 같은 seed 의 high_missing 단독 학습 모델. 대상은 high group subject 만이라 \"high 인구에서 증강 학습이 high-only 학습 대비 얼마나 나은가\"로만 읽는다.\n",
            "- MTM 은 fill 본(O), CoFormer 는 원본(X) canonical pool 에서 계산됐다. model 고정효과·상호작용이 이 차이를 포함하므로 `modelcoformer` 절대값은 해석하지 않는다.\n",
            "- 표본이 커서(3만 행) p 는 거의 다 유의하다. 크기(estimate, σ_e 대비)로 판단한다.\n",
            "- emmeans / 순위표 / 조건별 델타표는 이 버전에서 만들지 않는다(0908 결정).\n")
writeLines(report, file.path(out_dir, "lmm_factor_report.md"))
cat(sprintf("\n[*] report -> %s\n", file.path(out_dir, "lmm_factor_report.md")))
