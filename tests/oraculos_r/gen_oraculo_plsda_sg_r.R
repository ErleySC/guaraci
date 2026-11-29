# Gera tests/oraculos_r/oraculo_plsda_sg_r.json: referencias INDEPENDENTES em R para
#  - PLS-DA = PLS2 sobre a matriz indicadora das classes (pacote `pls`, NIPALS "oscorespls"): coeficientes,
#    Y predito e a classe pelo maior valor predito;
#  - Savitzky-Golay escrito do zero em R base (minimos quadrados do polinomio em cada janela, com `qr.solve`):
#    suavizacao, 1a e 2a derivadas, incluindo as bordas (o polinomio da primeira/ultima janela avaliado nos
#    pontos da borda, que e' o modo "interp" do scipy).
# So' R base + `pls`. Uso (fora da CI; o JSON gerado e' o que entra no repositorio):
#   apt-get install r-base-core r-cran-pls
#   Rscript tests/oraculos_r/gen_oraculo_plsda_sg_r.R
num <- function(x) paste0("[", paste(sprintf("%.17g", as.numeric(x)), collapse = ","), "]")
mat <- function(m) paste0("[", paste(apply(as.matrix(m), 1, num), collapse = ","), "]")
suppressMessages(library(pls))

espectros_classes <- function(seed, n_por, p, k) {
  set.seed(seed)
  eixo <- seq(0, 1, length.out = p)
  centros <- seq(0.2, 0.8, length.out = k)
  X <- NULL; y <- integer(0)
  for (c in seq_len(k)) {
    pico <- exp(-((eixo - centros[c]) / 0.06)^2)
    base <- exp(-((eixo - 0.5) / 0.3)^2)
    Xc <- outer(runif(n_por, 0.8, 1.2), base) + outer(runif(n_por, 0.2, 0.4), pico) +
          matrix(rnorm(n_por * p, 0, 0.02), n_por, p)
    X <- rbind(X, Xc); y <- c(y, rep(c - 1L, n_por))
  }
  list(X = X, y = y)
}

sg_r <- function(x, w, ordem, deriv) {
  n <- length(x); h <- (w - 1) / 2
  ajuste <- function(idx, alvo) {          # polinomio na janela idx, derivada avaliada nas posicoes alvo
    t <- idx - idx[1]
    A <- outer(t, 0:ordem, "^")
    b <- qr.solve(A, x[idx])
    sapply(alvo - idx[1], function(t0) {
      s <- 0
      for (j in deriv:ordem) s <- s + b[j + 1] * factorial(j) / factorial(j - deriv) * t0^(j - deriv)
      s
    })
  }
  out <- numeric(n)
  for (i in (h + 1):(n - h)) out[i] <- ajuste((i - h):(i + h), i)
  out[1:h] <- ajuste(1:w, 1:h)
  out[(n - h + 1):n] <- ajuste((n - w + 1):n, (n - h + 1):n)
  out
}

casos <- character()
for (cs in list(list(id = "A", seed = 21, n = 10, p = 50, k = 3, a = 3),
                list(id = "B", seed = 22, n = 8, p = 80, k = 4, a = 4),
                list(id = "C", seed = 23, n = 12, p = 40, k = 2, a = 2))) {
  d <- espectros_classes(cs$seed, cs$n, cs$p, cs$k)
  X <- d$X; y <- d$y
  Y <- outer(y, 0:(cs$k - 1), "==") * 1
  m <- plsr(Y ~ X, ncomp = cs$a, method = "oscorespls", scale = FALSE, validation = "none",
            maxit = 10000, tol = 1e-15)
  B <- coef(m, ncomp = cs$a, intercept = FALSE)[, , 1]
  Yhat <- fitted(m)[, , cs$a]
  classe <- max.col(Yhat, ties.method = "first") - 1L
  sg <- list()
  for (cfg in list(c(11, 2, 0), c(11, 2, 1), c(15, 3, 2))) {
    sg[[length(sg) + 1]] <- sprintf('{"janela":%d,"ordem":%d,"derivada":%d,"saida":%s}', cfg[1], cfg[2], cfg[3],
                                    mat(t(apply(X[1:3, , drop = FALSE], 1, sg_r, w = cfg[1], ordem = cfg[2],
                                                deriv = cfg[3]))))
  }
  casos <- c(casos, sprintf('{"id":"%s","ncomp":%d,"X":%s,"y":%s,"coef":%s,"Yhat":%s,"classe":%s,"sg":[%s]}',
    cs$id, cs$a, mat(X), num(y), mat(B), mat(Yhat), num(classe), paste(sg, collapse = ",")))
}
vers <- sprintf('{"R":"%s","pls":"%s"}', getRversion(), as.character(packageVersion("pls")))
arq <- file.path(dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)[1])),
                 "oraculo_plsda_sg_r.json")
writeLines(sprintf('{"versoes":%s,"casos":[%s]}', vers, paste(casos, collapse = ",\n")), arq)
cat("gravado", arq, "\n")
