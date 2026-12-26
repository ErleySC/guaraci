# Gera tests/oraculos_r/oraculo_mdatools.json: referencias do pacote mdatools (CRAN, MIT; Kucheryavskiy) para
#  - Selectivity Ratio (`selratio`) de PLS1 com X centrado, para y continuo e y binario 0/1, 1 a 3 VLs;
#  - DD-SIMCA (`simca` com lim.type = "ddmoments", estimador classico): distancias de treino e de teste,
#    media e graus de liberdade de cada distancia e a decisao (dentro/fora) de cada objeto de teste.
# O CRAN fica fora do alcance do ambiente de geracao; o mdatools (R puro) e' carregado do espelho publico no
# GitHub (github.com/cran/mdatools, commit gravado no JSON) com `source()` de todos os R/*.R.
# Uso (fora da CI; o JSON gerado e' o que entra no repositorio):
#   apt-get install r-base-core r-cran-spam
#   git clone https://github.com/cran/mdatools /caminho/mdatools
#   MDATOOLS_SRC=/caminho/mdatools Rscript tests/oraculos_r/gen_oraculo_mdatools.R
suppressMessages(library(methods))
src <- Sys.getenv("MDATOOLS_SRC")
for (f in list.files(file.path(src, "R"), full.names = TRUE, pattern = "\\.R$")) source(f)
versao <- read.dcf(file.path(src, "DESCRIPTION"), fields = "Version")[1, 1]
commit <- system(paste("git -C", shQuote(src), "rev-parse HEAD"), intern = TRUE)
num <- function(x) paste0("[", paste(sprintf("%.17g", as.numeric(x)), collapse = ","), "]")
mat <- function(m) paste0("[", paste(apply(as.matrix(m), 1, num), collapse = ","), "]")

espectros <- function(n, p, centro, intensidade = c(0.2, 0.4)) {
  eixo <- seq(0, 1, length.out = p)
  base <- exp(-((eixo - 0.5) / 0.3)^2); pico <- exp(-((eixo - centro) / 0.08)^2)
  outer(runif(n, 0.8, 1.2), base) + outer(runif(n, intensidade[1], intensidade[2]), pico) +
    outer(rnorm(n, 0, 0.05), eixo) + matrix(rnorm(n * p, 0, 0.01), n, p)
}

sr <- character()
for (cs in list(list(id = "continuo", seed = 61, n = 25, p = 30, binario = FALSE),
                list(id = "binario", seed = 62, n = 24, p = 50, binario = TRUE))) {
  set.seed(cs$seed)
  X <- espectros(cs$n, cs$p, 0.4)
  y <- if (cs$binario) rep(0:1, length.out = cs$n) else runif(cs$n)
  X <- X + outer(0.1 * y, exp(-((seq(0, 1, length.out = cs$p) - 0.7) / 0.05)^2))
  m <- pls(X, y, ncomp = 3, center = TRUE, scale = FALSE, cv = NULL)
  srs <- sapply(1:3, function(a) num(selratio(m, ncomp = a)))
  sr <- c(sr, sprintf('{"id":"%s","X":%s,"y":%s,"sr":[%s]}', cs$id, mat(X), num(y), paste(srs, collapse = ",")))
}

dd <- character()
for (cs in list(list(id = "n25_p40", seed = 71, n = 25, p = 40, ncomp = c(2, 3)),
                list(id = "n20_p150", seed = 72, n = 20, p = 150, ncomp = c(2, 3)))) {
  set.seed(cs$seed)
  Xtr <- espectros(cs$n, cs$p, 0.35)
  Xte <- rbind(espectros(10, cs$p, 0.35), espectros(10, cs$p, 0.42))
  s <- simca(Xtr, "alvo", ncomp = max(cs$ncomp), center = TRUE, scale = FALSE, lim.type = "ddmoments", alpha = 0.05)
  r <- predict(s, Xte)
  res <- sapply(cs$ncomp, function(a) sprintf(
    '{"ncomp":%d,"h_treino":%s,"q_treino":%s,"h_teste":%s,"q_teste":%s,"h0":%.17g,"Nh":%.17g,"q0":%.17g,"Nq":%.17g,"dentro_teste":%s}',
    a, num(s$res$cal$T2[, a]), num(s$res$cal$Q[, a]), num(r$T2[, a]), num(r$Q[, a]),
    s$T2lim["Mean", a], s$T2lim["DoF", a], s$Qlim["Mean", a], s$Qlim["DoF", a],
    paste0("[", paste(ifelse(r$c.pred[, a, 1] == 1, "true", "false"), collapse = ","), "]")))
  dd <- c(dd, sprintf('{"id":"%s","X_treino":%s,"X_teste":%s,"resultados":[%s]}', cs$id, mat(Xtr), mat(Xte),
                      paste(res, collapse = ",")))
}
json <- sprintf('{"versoes":{"R":"%s","mdatools":"%s","mdatools_commit":"%s"},"alpha":0.05,"sr":[%s],"ddsimca":[%s]}',
                paste(R.version$major, R.version$minor, sep = "."), versao, commit,
                paste(sr, collapse = ","), paste(dd, collapse = ","))
writeLines(json, "tests/oraculos_r/oraculo_mdatools.json")
