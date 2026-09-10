#!/usr/bin/env Rscript
# post_lmm_burst_slope.R
# =====================
# 민감도 분석: burst_aug 에 subject 랜덤기울기를 넣어도 β_burst 가 흔들리지 않는지 확인한다.
#
# post_lmm_delta_nll.R 의 MAIN 은 subject 랜덤절편만 둔다:
#   MAIN  : delta_nll ~ (age_aug + sex_aug + patient_aug + burst_aug) * model + cov + (1 | subject_id)
# 이 경우 "burst 효과가 사람마다 다르다" 는 가능성이 잔차로 흡수되고, 그만큼 β_burst 의
# 표준오차가 과소추정될 수 있다. burst 는 논문의 핵심 가설 항이라 이 취약점을 직접 확인한다:
#   SLOPE : ... + (1 + burst_aug | subject_id)
#
# 고정효과가 동일하므로 REML LRT 로 랜덤효과 구조를 비교할 수 있다(경계 검정이라 p 는 보수적).
# 판단은 p 가 아니라 β_burst 의 추정치·SE 가 얼마나 움직이는가로 한다.
#
# 산출: fits_factor/burst_slope_{target}.csv   두 모형의 burst 계수 비교
#       fits_factor/burst_slope_summary.txt    varcomp + LRT 원문
#
#   Rscript src/analysis/post_lmm_burst_slope.R [input_dir] [out_dir]

suppressPackageStartupMessages({ library(lme4); library(lmerTest) })

args <- commandArgs(trailingOnly = TRUE)
input_dir <- if (length(args) >= 1) args[1] else "outputs/analysis/lmm"
out_dir   <- if (length(args) >= 2) args[2] else file.path(input_dir, "fits_factor")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

# post_lmm_delta_nll.R 과 동일한 축 코딩 — 두 스크립트가 어긋나면 비교가 무의미하다.
AXIS <- data.frame(
  strategy    = c("augmented_uniform", "augmented_age", "augmented_age_sex",
                  "augmented_full", "augmented_rate_only"),
  age_aug     = c(0, 1, 1, 1, 1),
  sex_aug     = c(0, 0, 1, 1, 1),
  patient_aug = c(0, 0, 0, 1, 1),
  burst_aug   = c(1, 1, 1, 1, 0),
  stringsAsFactors = FALSE)

ctrl <- lmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
model_ref <- "mtm"
targets <- c("phq9", "gad7")
rows <- list()
sink_path <- file.path(out_dir, "burst_slope_summary.txt")
con <- file(sink_path, "w")

for (target in targets) {
  f <- file.path(input_dir, sprintf("lmm_input_%s.csv", target))
  if (!file.exists(f)) { cat(sprintf("[!] 없음: %s\n", f)); next }
  d <- read.csv(f, stringsAsFactors = FALSE)
  d <- d[d$missrate_group == "high", ]
  d <- d[d$strategy %in% AXIS$strategy, ]
  d <- d[complete.cases(d[, c("delta_nll", "age", "sex_F", "patient")]), ]
  d <- merge(d, AXIS, by = "strategy", all.x = TRUE)
  d$model      <- relevel(factor(d$model), ref = model_ref)
  d$subject_id <- factor(d$subject_id)
  d$seed       <- factor(d$seed)
  d$age_z      <- as.numeric(scale(d$age))

  cat(sprintf("\n==================== %s ====================\n", target))
  cat(sprintf("rows=%d subjects=%d\n", nrow(d), nlevels(d$subject_id)))

  rhs <- "(age_aug + sex_aug + patient_aug + burst_aug) * model + age_z + sex_F + patient + seed"
  f_main  <- as.formula(sprintf("delta_nll ~ %s + (1 | subject_id)", rhs))
  f_slope <- as.formula(sprintf("delta_nll ~ %s + (1 + burst_aug | subject_id)", rhs))

  cat("  MAIN  적합...\n");  m_main  <- lmer(f_main,  data = d, REML = TRUE, control = ctrl)
  cat("  SLOPE 적합...\n")
  m_slope <- withCallingHandlers(
    lmer(f_slope, data = d, REML = TRUE, control = ctrl),
    warning = function(w) { cat("  [warn]", conditionMessage(w), "\n"); invokeRestart("muffleWarning") })

  conv <- length(m_slope@optinfo$conv$lme4$messages) == 0

  # burst 관련 두 항(주효과 = MTM, 상호작용 = CoFormer 추가분)만 뽑아 비교한다.
  terms_of_interest <- c("burst_aug", "burst_aug:modelcoformer")
  for (mod_name in c("MAIN", "SLOPE")) {
    m <- if (mod_name == "MAIN") m_main else m_slope
    co <- summary(m)$coefficients
    for (tm in terms_of_interest) {
      if (!(tm %in% rownames(co))) next
      rows[[length(rows) + 1]] <- data.frame(
        target = target, model_spec = mod_name, term = tm,
        estimate = co[tm, "Estimate"], se = co[tm, "Std. Error"],
        df = co[tm, "df"], t = co[tm, "t value"], p = co[tm, "Pr(>|t|)"],
        converged = if (mod_name == "SLOPE") conv else TRUE,
        stringsAsFactors = FALSE)
    }
  }

  vc <- as.data.frame(VarCorr(m_slope))
  lrt <- anova(m_main, m_slope, refit = FALSE)   # REML LRT (고정효과 동일)

  writeLines(sprintf("\n==================== %s ====================", target), con)
  writeLines(sprintf("rows=%d subjects=%d  SLOPE 수렴=%s", nrow(d), nlevels(d$subject_id), conv), con)
  writeLines("\n--- SLOPE 분산성분 ---", con)
  writeLines(capture.output(print(vc)), con)
  writeLines("\n--- LRT (MAIN vs SLOPE, REML) ---", con)
  writeLines(capture.output(print(lrt)), con)
  writeLines("\n--- SLOPE 고정효과 ---", con)
  writeLines(capture.output(print(summary(m_slope)$coefficients)), con)

  cat(sprintf("  LRT chisq=%.1f df=%d p=%.3g | slope SD=%.4f corr=%.2f\n",
              lrt$Chisq[2], lrt$Df[2], lrt$`Pr(>Chisq)`[2],
              vc$sdcor[vc$var1 == "burst_aug" & is.na(vc$var2)][1],
              vc$sdcor[!is.na(vc$var2)][1]))
}
close(con)

out <- do.call(rbind, rows)
write.csv(out, file.path(out_dir, "burst_slope.csv"), row.names = FALSE)
cat("\n=== burst 계수 비교 ===\n")
print(out, row.names = FALSE, digits = 4)
cat(sprintf("\n[*] saved -> %s\n[*] saved -> %s\n",
            file.path(out_dir, "burst_slope.csv"), sink_path))
