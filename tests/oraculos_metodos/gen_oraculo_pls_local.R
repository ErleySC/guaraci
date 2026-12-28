# Gera os fixtures de tests/test_pls_local.py a partir da funcao `lwplsr` do pacote R `rchemo` (M. Lesnoff et al.;
# espelho https://github.com/cran/rchemo), a implementacao dos autores do kNN-LWPLSR (Lesnoff, Metz & Roger 2020).
# Uso:  Rscript gen_oraculo_pls_local.R /caminho/do/clone/cran/rchemo   (grava oraculo_pls_local.json ao lado do script)
# Os arquivos R do pacote sao lidos com source(), sem instalar (o pacote `signal`, dependencia de outras funcoes
# do rchemo, nao esta disponivel e nao e' usado por lwplsr). Precisa de FNN (busca dos vizinhos) e jsonlite.
args <- commandArgs(trailingOnly = TRUE)
fonte <- if (length(args)) args[1] else "rchemo"
for (f in c("zfunctions.R", "plskern.R", "getknn.R", "wdist.R", "locw.R", "lwplsr.R"))
  source(file.path(fonte, "R", f))
versao <- read.dcf(file.path(fonte, "DESCRIPTION"), fields = "Version")[1, 1]

gen <- function(seed, n, p, q = 1, discreto = FALSE) {
  set.seed(seed)
  Z <- matrix(runif(n * 3, -1, 1), n, 3)
  L <- matrix(rnorm(3 * p), 3, p)
  X <- Z %*% L + 0.3 * sin(3 * Z[, 1]) %o% rnorm(p) + matrix(rnorm(n * p), n, p) * 0.05
  y1 <- sin(3 * Z[, 1]) + Z[, 2]^2 + 0.5 * Z[, 3] + rnorm(n) * 0.05
  Y <- if (q == 1) matrix(y1) else cbind(y1, exp(Z[, 2]) - Z[, 1] * Z[, 3] + rnorm(n) * 0.05)
  if (discreto) Y <- round(Y)
  list(X = round(X, 4), Y = round(Y, 4))   # 4 decimais: o JSON guarda os dados exatos com 15 digitos
}

casos <- list(
  list(id = "L1_eucl_X_bruto", seed = 1, n = 70, p = 15, m = 15, q = 1, nlvdis = 0, diss = "eucl", h = 2, k = 25, nlv = 1:5, cri = 4),
  list(id = "L2_mahal_scores", seed = 2, n = 70, p = 15, m = 20, q = 1, nlvdis = 5, diss = "mahal", h = 1, k = 30, nlv = 1:4, cri = 4),
  list(id = "L3_eucl_scores_h_pequeno", seed = 3, n = 60, p = 12, m = 15, q = 1, nlvdis = 3, diss = "eucl", h = 0.3, k = 20, nlv = 2:3, cri = 4),
  list(id = "L4_k_igual_n", seed = 4, n = 40, p = 10, m = 12, q = 1, nlvdis = 4, diss = "mahal", h = 1e6, k = 40, nlv = 1:4, cri = 1e6),
  list(id = "L5_pls2", seed = 5, n = 60, p = 14, m = 15, q = 2, nlvdis = 4, diss = "mahal", h = 3, k = 25, nlv = 1:4, cri = 4),
  list(id = "L6_p_maior_que_n", seed = 6, n = 40, p = 60, m = 10, q = 1, nlvdis = 5, diss = "mahal", h = 2, k = 20, nlv = 1:6, cri = 4),
  list(id = "L7_mahal_X_bruto", seed = 7, n = 60, p = 6, m = 15, q = 1, nlvdis = 0, diss = "mahal", h = 1.5, k = 30, nlv = 1:3, cri = 2),
  list(id = "L8_y_discreto_vizinhos_iguais", seed = 8, n = 50, p = 8, m = 15, q = 1, nlvdis = 3, diss = "mahal", h = 1, k = 4, nlv = 1:2, cri = 4, discreto = TRUE),
  list(id = "L9_k1", seed = 9, n = 30, p = 8, m = 8, q = 1, nlvdis = 3, diss = "eucl", h = 1, k = 1, nlv = 1, cri = 4)
)

saida <- list()
for (cs in casos) {
  d <- gen(cs$seed, cs$n + cs$m, cs$p, cs$q, isTRUE(cs$discreto))
  itr <- seq_len(cs$n); ite <- cs$n + seq_len(cs$m)
  Xtr <- d$X[itr, , drop = FALSE]; Ytr <- d$Y[itr, , drop = FALSE]; Xte <- d$X[ite, , drop = FALSE]
  fm <- lwplsr(Xtr, Ytr, nlvdis = cs$nlvdis, diss = cs$diss, h = cs$h, k = cs$k, nlv = max(cs$nlv), cri = cs$cri)
  r <- predict(fm, Xte, nlv = cs$nlv)
  pred <- if (is.list(r$pred)) r$pred else list(r$pred)
  saida[[length(saida) + 1]] <- list(
    id = cs$id, nlvdis = cs$nlvdis, diss = cs$diss, h = cs$h, k = cs$k, nlv = cs$nlv, cri = cs$cri,
    Xtrain = Xtr, Ytrain = Ytr, Xtest = Xte,
    pred = unname(lapply(pred, unname)),
    nn = unname(do.call(rbind, r$listnn)),
    d = unname(do.call(rbind, r$listd)),
    w = unname(do.call(rbind, r$listw)))
}
out <- list(
  referencia = "rchemo::lwplsr (funcoes zfunctions/plskern/getknn/wdist/locw/lwplsr lidas com source())",
  versoes = list(rchemo = versao, FNN = as.character(packageVersion("FNN")), R = R.version.string,
                 jsonlite = as.character(packageVersion("jsonlite"))),
  nota = "nn em base 1 (R); pred[[j]] corresponde a nlv[j]",
  casos = saida)
arq <- file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE))), "oraculo_pls_local.json")
writeLines(jsonlite::toJSON(out, digits = I(15), auto_unbox = TRUE, matrix = "rowmajor"), arq)
cat("gravado", arq, file.info(arq)$size, "bytes\n")
