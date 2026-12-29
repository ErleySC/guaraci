# Oraculo do SIMCA classico: mdatools::simca (lim.type = "chisq", retangular). Dados sinteticos.
library(mdatools); library(jsonlite)
set.seed(7)
n <- 25; p <- 8
base <- matrix(rnorm(2 * p), 2, p)
gera <- function(m, d) sweep(matrix(rnorm(m * 2), m, 2) %*% base + matrix(rnorm(m * p, sd = 0.2), m, p), 2, d, "+")
treino <- gera(n, rep(0, p))
novos <- rbind(gera(15, rep(0, p)), gera(15, rep(0.35, p)))
casos <- lapply(c(1, 2, 3), function(a) {
  m <- simca(treino, "a", ncomp = a, center = TRUE, scale = FALSE, lim.type = "chisq", alpha = 0.05)
  r <- predict(m, novos)
  list(componentes = a, t2 = unname(r$T2[, a]), q = unname(r$Q[, a]),
       limite_t2 = unname(m$T2lim[1, a]), limite_q = unname(m$Qlim[1, a]),
       aceita = unname(r$c.pred[, a, 1] == 1))
})
write_json(list(mdatools = as.character(packageVersion("mdatools")), treino = treino, novos = novos, casos = casos),
           "oraculo_simca.json", digits = 16, auto_unbox = TRUE)
