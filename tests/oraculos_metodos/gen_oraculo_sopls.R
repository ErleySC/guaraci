# Gera tests/oraculos_metodos/oraculo_sopls.json para tests/test_sopls.py a partir do pacote R `multiblock`
# (K. H. Liland; espelho https://github.com/cran/multiblock, instalado com R CMD INSTALL), a referencia
# independente do SO-PLS.
# Uso:  Rscript gen_oraculo_sopls.R   (grava oraculo_sopls.json ao lado do script)
#
# O que se guarda, por caso: dados de treino/teste, a grade de combinacoes de VLs (compList do pacote),
# predicoes de um conjunto de teste (motor interno
# `multiblock:::sopls_worker` com Cval = Xteste_c Xtreino_c', o mesmo caminho usado pela CV do pacote),
# coeficientes B por combinacao (o script exige que reproduzam `sopls(...)$fitted`, que por isso nao e' guardado)
# e, quando ha' CV, o RMSECV por combinacao com segmentos
# = grupos (validation = "CV", segments = lista de indices por grupo).
#
# OBS 1: `predict.sopls(..., ncomp = c(a1, a2))` e `coef.sopls` do multiblock 0.8.11 NAO reproduzem `$fitted`
# quando mais de um bloco tem componentes (usam X_todos' ry para todos os componentes em vez de restringir ao
# bloco de cada componente). Por isso B aqui e' montado a partir da decomposicao do pacote (T, Ry, Q) com pesos
# restritos ao bloco de cada componente, W_j = X_b(j)' ry_j, B = W (T' X W)^-1 Q', e o script EXIGE
# (stopifnot) que Xc B + media(y) reproduza `$fitted` do pacote a 1e-9 em todas as combinacoes.
# OBS 2: com scale = TRUE a CV do pacote padroniza com o desvio-padrao de TODAS as amostras (antes de separar
# segmentos); o Guaraci aprende a escala so' no treino de cada segmento. Por isso a CV so' e' guardada para
# scale = FALSE.
suppressMessages(library(multiblock))

num <- function(x) paste0("[", paste(sprintf("%.17g", as.numeric(x)), collapse = ","), "]")
mat <- function(m) paste0("[", paste(apply(as.matrix(m), 1, num), collapse = ","), "]")
arr3 <- function(a) paste0("[", paste(sapply(seq_len(dim(a)[3]), function(k) mat(matrix(a[, , k], dim(a)[1], dim(a)[2]))), collapse = ","), "]")

gera <- function(seed, n, ps, nr, ngr = NULL) {
  set.seed(seed)
  Z <- matrix(rnorm(n * 4), n, 4)
  Xs <- lapply(seq_along(ps), function(b) {
    L <- matrix(rnorm(4 * ps[b]), 4, ps[b])
    Z %*% L + matrix(rnorm(n * ps[b]), n, ps[b]) * 0.5 + rnorm(ps[b])
  })
  Y <- Z %*% matrix(rnorm(4 * nr), 4, nr) + matrix(rnorm(n * nr), n, nr) * 0.3 + 2
  list(X = Xs, Y = Y)
}

caso <- function(id, seed, n, nt, ps, nr, ncomp, max_comps, scale, ngr) {
  d <- gera(seed, n + nt, ps, nr)
  tr <- 1:n; te <- (n + 1):(n + nt)
  X <- lapply(d$X, function(x) x[tr, , drop = FALSE]); Xt <- lapply(d$X, function(x) x[te, , drop = FALSE])
  Y <- d$Y[tr, , drop = FALSE]; colnames(Y) <- paste0("Y", 1:nr)
  nb <- length(X); names(X) <- paste0("X", 1:nb)
  dados <- X; dados$Y <- Y
  form <- as.formula(paste("Y ~", paste(names(X), collapse = " + ")))
  so <- sopls(form, data = dados, ncomp = ncomp, max_comps = max_comps, scale = scale)
  cl <- so$decomp$compList
  # centragem/escala de treino
  Xc <- Xtc <- list()
  for (b in 1:nb) {
    m <- colMeans(X[[b]]); s <- if (scale) apply(X[[b]], 2, sd) else rep(1, ncol(X[[b]]))
    Xc[[b]] <- sweep(sweep(X[[b]], 2, m), 2, s, "/")
    Xtc[[b]] <- sweep(sweep(Xt[[b]], 2, m), 2, s, "/")
  }
  C <- lapply(Xc, tcrossprod); Cv <- lapply(1:nb, function(b) tcrossprod(Xtc[[b]], Xc[[b]]))
  pt <- multiblock:::sopls_worker(C, Y, so$ncomp, max_comps, Cv)$Ypred
  stopifnot(identical(dim(pt)[3], nrow(cl)))
  # coeficientes por combinacao, a partir da decomposicao do pacote
  Tm <- so$decomp$T; Ry <- so$decomp$Ry; Q <- so$decomp$Q; cb <- so$decomp$changeBlock
  Xcat <- do.call(cbind, Xc); ptot <- ncol(Xcat); off <- c(0, cumsum(ps))
  Wfull <- matrix(0, ptot, ncol(Tm))
  for (j in 2:ncol(Tm)) { b <- cb[j]; Wfull[(off[b] + 1):off[b + 1], j] <- crossprod(Xc[[b]], Ry[, j]) }
  Bs <- array(0, c(ptot, nr, nrow(cl)))
  ym <- colMeans(Y)
  for (k in 2:nrow(cl)) {
    hits <- multiblock:::pathComp(cl[k, ], cl)$hits
    W <- Wfull[, hits, drop = FALSE]
    B <- W %*% solve(crossprod(Tm[, hits, drop = FALSE], Xcat %*% W)) %*% t(Q[, hits, drop = FALSE])
    Bs[, , k] <- B
    dif <- max(abs(Xcat %*% B + rep(ym, each = n) - so$fitted[, , k]))
    stopifnot(dif < 1e-9)
    dif2 <- max(abs(do.call(cbind, Xtc) %*% B + rep(ym, each = nt) - pt[, , k]))
    stopifnot(dif2 < 1e-9)
  }
  for (k in 1) Bs[, , k] <- 0
  cv <- "null"
  if (!is.null(ngr)) {
    grupos <- rep(1:ngr, length.out = n)
    segs <- lapply(1:ngr, function(g) which(grupos == g))
    socv <- sopls(form, data = dados, ncomp = ncomp, max_comps = max_comps, scale = FALSE,
                  validation = "CV", segments = segs, progress = FALSE)
    cv <- sprintf('{"grupos":%s,"RMSECV":%s}', num(grupos), num(socv$validation$RMSECV))
  }
  sprintf(paste0('{"id":"%s","ncomp":%s,"max_comps":%d,"scale":%s,"X":[%s],"Y":%s,"Xteste":[%s],',
                 '"compList":%s,"pred_teste":%s,"B":%s,"cv":%s}'),
          id, num(ncomp), max_comps, tolower(scale), paste(sapply(X, mat), collapse = ","), mat(Y),
          paste(sapply(Xt, mat), collapse = ","), mat(cl), arr3(pt), arr3(Bs), cv)
}

saida <- c(
  caso("S1_2blocos_y1_cv", 101, 40, 12, c(7, 5), 1, c(4, 4), 8, FALSE, 10),
  caso("S2_3blocos_y1_cv_max", 102, 36, 10, c(6, 4, 5), 1, c(3, 2, 3), 6, FALSE, 9),
  caso("S3_2blocos_y2_cv", 103, 32, 10, c(6, 6), 2, c(3, 3), 6, FALSE, 8),
  caso("S4_2blocos_escala", 104, 30, 10, c(5, 7), 1, c(3, 3), 6, TRUE, NULL),
  caso("S5_3blocos_y2_escala", 105, 28, 8, c(4, 5, 3), 2, c(2, 2, 2), 6, TRUE, NULL),
  caso("S6_p_maior_que_n_cv", 106, 16, 6, c(25, 20), 1, c(3, 3), 6, FALSE, 8)
)
vers <- sprintf('{"R":"%s","multiblock":"%s","pls":"%s"}', getRversion(), packageVersion("multiblock"), packageVersion("pls"))
arq <- file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)[1])), "oraculo_sopls.json")
writeLines(sprintf('{"versoes":%s,"casos":[%s]}', vers, paste(saida, collapse = ",\n")), arq)
cat("gravado", arq, "\n")
