# Gera tests/oraculos_metodos/oraculo_opls_regressao_r.json (referencia: pacote R pls, selectNcomp; stats::quantile type 7).
# Uso: Rscript tests/oraculos_metodos/gen_oraculo_opls_regressao.R
suppressPackageStartupMessages({library(pls); library(jsonlite)})
casos <- list()
cfgs <- list(list(id="baixo_ruido", n=40, p=30, k=3, ruido=0.05, seed=1),
             list(id="ruido_medio", n=48, p=50, k=4, ruido=0.4, seed=2),
             list(id="ruido_alto", n=36, p=25, k=2, ruido=1.0, seed=3),
             list(id="p_maior_n", n=30, p=120, k=3, ruido=0.2, seed=4),
             list(id="muitos_fatores", n=60, p=40, k=6, ruido=0.3, seed=5))
for (cf in cfgs) {
  set.seed(cf$seed)
  Tm <- matrix(rnorm(cf$n * cf$k), cf$n, cf$k)
  Pm <- matrix(rnorm(cf$k * cf$p), cf$k, cf$p)
  X <- Tm %*% Pm + 0.05 * matrix(rnorm(cf$n * cf$p), cf$n, cf$p)
  X <- round(X, 5)
  y <- as.vector(Tm %*% seq(1, 0.3, length.out = cf$k)) + cf$ruido * rnorm(cf$n)
  y <- round(y, 6)
  seg <- split(seq_len(cf$n), rep(1:5, length.out = cf$n))
  amax <- 8
  fit <- plsr(y ~ X, ncomp = amax, validation = "CV", segments = seg, method = "kernelpls", scale = FALSE)
  rm <- c(RMSEP(fit, "CV")$val)
  sel1 <- selectNcomp(fit, method = "onesigma", ncomp = amax)
  set.seed(100)
  # p-valores da aleatorizacao com muitas permutacoes (para comparar a menos do erro de Monte Carlo)
  allres <- cbind(y - (sum(y) - y) / (length(y) - 1), fit$validation$pred[, 1, ] - y)
  best <- which.min(rm)
  pv <- if (best > 1) sapply(seq_len(best - 1), function(ii) pls:::randomiz.test(allres[, ii], allres[, best], nperm = 200000)) else numeric(0)
  set.seed(101)
  selr <- selectNcomp(fit, method = "randomization", ncomp = amax, nperm = 99999, alpha = 0.01)
  casos[[length(casos) + 1]] <- list(id = cf$id, X = X, y = y, segmentos = lapply(seg, function(s) s),
    pred_cv = fit$validation$pred[, 1, ], rmsep_cv = rm, um_sigma = sel1, aleatorizacao = selr, p_valores = pv,
    q = unname(quantile(y, c(0.25, 0.75), type = 7)), iqr = IQR(y), dp = sd(y))
}
saida <- list(versoes = list(R = paste(R.version$major, R.version$minor, sep = "."), pls = as.character(packageVersion("pls"))),
              nota = "pred_cv: plsr kernelpls scale=FALSE, segmentos fixos (1-based); um_sigma/aleatorizacao: selectNcomp",
              casos = casos)
write(toJSON(saida, digits = NA, auto_unbox = TRUE, matrix = "rowmajor"), "tests/oraculos_metodos/oraculo_opls_regressao_r.json")
