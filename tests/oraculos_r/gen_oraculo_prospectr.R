# Gera tests/oraculos_r/oraculo_prospectr.json: referencias do pacote prospectr (CRAN, MIT) para
#  - Kennard-Stone (`kenStone`, metrica euclidiana): ordem de selecao das amostras;
#  - DUPLEX (`duplex`, metrica euclidiana, k = metade das amostras): conjuntos de modelo e de teste.
# O CRAN fica fora do alcance do ambiente de geracao; o prospectr e' compilado do espelho publico no
# GitHub (github.com/cran/prospectr, commit gravado no JSON):
#   apt-get install r-base-core r-cran-rcpp r-cran-rcpparmadillo r-cran-foreach r-cran-iterators r-cran-mathjaxr
#   git clone https://github.com/cran/prospectr /caminho/prospectr
#   R CMD INSTALL -l /caminho/Rlib /caminho/prospectr
#   PROSPECTR_SRC=/caminho/prospectr R_LIBS_USER=/caminho/Rlib Rscript tests/oraculos_r/gen_oraculo_prospectr.R
# Fora da CI; o JSON gerado e' o que entra no repositorio. Indices gravados a partir de 0.
suppressMessages(library(prospectr))
src <- Sys.getenv("PROSPECTR_SRC")
commit <- system(paste("git -C", shQuote(src), "rev-parse HEAD"), intern = TRUE)
num <- function(x) paste0("[", paste(sprintf("%.17g", as.numeric(x)), collapse = ","), "]")
int <- function(x) paste0("[", paste(as.integer(x), collapse = ","), "]")
mat <- function(m) paste0("[", paste(apply(as.matrix(m), 1, num), collapse = ","), "]")

casos <- character()
for (cs in list(list(id = "n20_p5", seed = 51, n = 20, p = 5),
                list(id = "n31_p3", seed = 52, n = 31, p = 3),
                list(id = "n40_p50", seed = 53, n = 40, p = 50),
                list(id = "n60_p2", seed = 54, n = 60, p = 2))) {
  set.seed(cs$seed)
  X <- matrix(rnorm(cs$n * cs$p), cs$n, cs$p) %*% diag(seq(1, 2, length.out = cs$p))
  ks <- kenStone(X, k = cs$n, metric = "euclid")
  dp <- suppressWarnings(duplex(X, k = floor(cs$n / 2), metric = "euclid"))
  casos <- c(casos, sprintf('{"id":"%s","X":%s,"ks_ordem":%s,"duplex_k":%d,"duplex_modelo":%s,"duplex_teste":%s}',
                            cs$id, mat(X), int(ks$model - 1), floor(cs$n / 2), int(dp$model - 1), int(dp$test - 1)))
}
json <- sprintf('{"versoes":{"R":"%s","prospectr":"%s","prospectr_commit":"%s"},"casos":[%s]}',
                paste(R.version$major, R.version$minor, sep = "."), as.character(packageVersion("prospectr")),
                commit, paste(casos, collapse = ","))
writeLines(json, "tests/oraculos_r/oraculo_prospectr.json")
