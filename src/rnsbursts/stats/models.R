# rnsbursts statistical models (spec 5.7), called by run_models.py.
#
# Usage: Rscript --vanilla models.R <data.csv> <spec.json> <out.json>
#
# data.csv: one row per clip x channel (beta band), all columns read as text; `subset` names the
#   rows a model uses ("day_night" or "slot").
# spec.json: {"seed": int, "n_sim": int, "models": [{name, subset, response, fixed, family,
#   offset, rows, required, dharma, per_location, fixed_reduced}]}. Python builds the fixed-effect
#   formula text; this script adds the offset and the (1 | patient/channel) random intercepts.
# out.json: per model the fixed-effect table (estimate, SE, Wald 95% CI, z, p), fit diagnostics
#   (convergence, pdHess, AIC, sigma, random-effect SDs, captured warnings) and, where asked, the
#   DHARMa dispersion and uniformity tests, per-location night effects and the location x night LRT.
#
# A failing model with required = true stops the script (non-zero exit, message on stderr); a
# failing optional model is reported with its error message and no estimates.

suppressPackageStartupMessages({
  library(glmmTMB)
  library(DHARMa)
  library(jsonlite)
})

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3) stop("usage: models.R data.csv spec.json out.json")
spec <- fromJSON(args[2], simplifyVector = FALSE)
raw <- read.csv(args[1], colClasses = "character", na.strings = c("", "NA"))
for (v in intersect(c("night", "usable_s", "burst_count", "dur_mean_s", "ap_exponent"), names(raw))) {
  raw[[v]] <- as.numeric(raw[[v]])
}
Z <- qnorm(0.975)

family_of <- function(name) {
  switch(name,
         nbinom2 = nbinom2(),
         poisson = poisson(),
         gamma_log = Gamma(link = "log"),
         gaussian = gaussian(),
         stop("unknown family ", name))
}

model_frame <- function(m) {
  d <- raw[raw$subset == m$subset, , drop = FALSE]
  rows <- if (is.null(m$rows)) "all" else m$rows
  if (rows == "count_pos") {
    d <- d[!is.na(d$burst_count) & d$burst_count > 0 & is.finite(d$dur_mean_s) & d$dur_mean_s > 0, ,
           drop = FALSE]
  } else if (rows == "ap_finite") {
    d <- d[is.finite(d$ap_exponent), , drop = FALSE]
  }
  d$patient <- factor(d$patient)
  d$channel <- factor(d$channel)
  if ("location" %in% names(d) && !all(is.na(d$location))) {
    d$location <- factor(d$location)
    # sum-to-zero contrasts: the `night` main effect is the unweighted mean over locations
    if (nlevels(d$location) >= 2) contrasts(d$location) <- contr.sum(nlevels(d$location))
  }
  if ("epoch" %in% names(d) && !all(is.na(d$epoch))) {
    d$epoch <- factor(d$epoch)
    if ("ref" %in% levels(d$epoch)) d$epoch <- relevel(d$epoch, ref = "ref")
  }
  if ("slot" %in% names(d) && !all(is.na(d$slot))) {
    d$slot <- factor(d$slot, levels = sort(unique(d$slot)))
  }
  d
}

model_formula <- function(m, fixed) {
  rhs <- fixed
  if (isTRUE(m$offset)) rhs <- paste(rhs, "+ offset(log(usable_s))")
  as.formula(paste(m$response, "~", rhs, "+ (1 | patient/channel)"))
}

fit_glmm <- function(m, d, fixed) {
  warns <- character(0)
  fit <- withCallingHandlers(
    glmmTMB(model_formula(m, fixed), data = d, family = family_of(m$family)),
    warning = function(w) {
      warns <<- c(warns, conditionMessage(w))
      invokeRestart("muffleWarning")
    })
  list(fit = fit, warnings = warns)
}

coef_table <- function(fit) {
  cf <- summary(fit)$coefficients$cond
  lapply(seq_len(nrow(cf)), function(i) list(
    term = rownames(cf)[i], estimate = cf[i, 1], se = cf[i, 2],
    ci_low = cf[i, 1] - Z * cf[i, 2], ci_high = cf[i, 1] + Z * cf[i, 2],
    z = cf[i, 3], p = cf[i, 4]))
}

re_sds <- function(fit) {
  vc <- VarCorr(fit)$cond
  setNames(lapply(names(vc), function(n) unname(attr(vc[[n]], "stddev"))[1]), names(vc))
}

per_location <- function(fit, d) {
  fe <- fixef(fit)$cond
  V <- vcov(fit)$cond
  ints <- grep("^night:location", names(fe), value = TRUE)
  C <- contrasts(d$location)
  if (length(ints) != ncol(C)) stop("location x night coefficients were dropped (rank deficient)")
  lapply(levels(d$location), function(lv) {
    g <- setNames(rep(0, length(fe)), names(fe))
    g["night"] <- 1
    g[ints] <- C[lv, ]
    est <- sum(g * fe)
    se <- sqrt(as.numeric(t(g) %*% V[names(fe), names(fe)] %*% g))
    list(term = paste0("night@", lv), estimate = est, se = se,
         ci_low = est - Z * se, ci_high = est + Z * se, z = est / se,
         p = 2 * pnorm(-abs(est / se)))
  })
}

fit_model <- function(m) {
  d <- model_frame(m)
  f <- fit_glmm(m, d, m$fixed)
  fit <- f$fit
  out <- list(
    family = m$family, formula = paste(deparse(model_formula(m, m$fixed), width.cutoff = 500), collapse = ""),
    n_obs = nobs(fit), n_patients = nlevels(droplevels(d$patient)),
    n_channels = nlevels(droplevels(interaction(d$patient, d$channel))),
    converged = isTRUE(fit$fit$convergence == 0), pdHess = isTRUE(fit$sdr$pdHess),
    optimizer_message = fit$fit$message,
    aic = AIC(fit), loglik = as.numeric(logLik(fit)), sigma = sigma(fit),
    re_sd = re_sds(fit), warnings = I(f$warnings), terms = coef_table(fit))
  if (isTRUE(m$dharma)) {
    # DHARMa 0.5.x's own glmmTMB simulation path calls glmmTMB::set_simcodes, which glmmTMB < 1.1.10
    # lacks, so the residual object is built by hand: unconditional simulations (random effects
    # redrawn, glmmTMB's simulate default) against population-level fitted values -- the same
    # pairing DHARMa uses for unconditional simulation.
    set.seed(spec$seed)
    sims <- as.matrix(simulate(fit, nsim = spec$n_sim))
    sim <- createDHARMa(simulatedResponse = sims, observedResponse = d[[m$response]],
                        fittedPredictedResponse = as.vector(predict(fit, type = "response", re.form = NA)),
                        integerResponse = m$family %in% c("nbinom2", "poisson"))
    out$dharma_simulation <- "unconditional"
    out$dispersion_p <- testDispersion(sim, plot = FALSE)$p.value
    out$uniformity_p <- suppressWarnings(testUniformity(sim, plot = FALSE)$p.value)
  }
  if (isTRUE(m$per_location)) {
    out$per_location <- per_location(fit, d)
  }
  if (!is.null(m$fixed_reduced)) {
    r <- fit_glmm(m, d, m$fixed_reduced)$fit
    chisq <- 2 * (as.numeric(logLik(fit)) - as.numeric(logLik(r)))
    df <- length(fixef(fit)$cond) - length(fixef(r)$cond)
    out$lrt <- list(reduced = m$fixed_reduced, chisq = chisq, df = df,
                    p = pchisq(chisq, df, lower.tail = FALSE))
  }
  out
}

result <- list(r_version = R.version.string,
               glmmTMB_version = as.character(packageVersion("glmmTMB")),
               DHARMa_version = as.character(packageVersion("DHARMa")),
               models = list())
for (m in spec$models) {
  res <- tryCatch(fit_model(m), error = function(e) e)
  if (inherits(res, "error")) {
    msg <- conditionMessage(res)
    if (isTRUE(m$required)) stop(sprintf("model %s failed: %s", m$name, msg))
    res <- list(family = m$family, error = msg, terms = list())
  }
  result$models[[m$name]] <- res
}
write_json(result, args[3], auto_unbox = TRUE, digits = NA, na = "null", null = "null", pretty = TRUE)
