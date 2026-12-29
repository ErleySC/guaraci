# Gera tests/oraculos_r/oraculo_preproc_multiway.json, referencias independentes para
#  - SNV, MSC e Savitzky-Golay: pacote prospectr (CRAN, MIT);
#  - EMSC polinomial: pacote EMSC (CRAN, GPL);
#  - PARAFAC nao negativo: pacote multiway (CRAN, GPL).
# O CRAN fica fora do alcance do ambiente de geracao; os pacotes sao compilados do espelho publico
# (github.com/cran/<pacote>). Fora da CI; o JSON gerado e' o que entra no repositorio.
#   apt-get install r-base-core r-cran-rcpp r-cran-rcpparmadillo r-cran-foreach r-cran-iterators r-cran-mathjaxr r-cran-pracma
#   R CMD INSTALL -l Rlib prospectr EMSC quadprog CMLS multiway
#   R_LIBS_USER=Rlib Rscript tests/oraculos_r/gen_oraculo_preproc_multiway.R
suppressMessages({library(prospectr); library(EMSC); library(multiway)})
num <- function(x) paste0("[", paste(sprintf("%.17g", as.numeric(x)), collapse = ","), "]")
mat <- function(m) paste0("[", paste(apply(as.matrix(m), 1, num), collapse = ","), "]")

# espectros sinteticos com espalhamento aditivo, multiplicativo e linha de base curva
set.seed(7)
p <- 60; n <- 8; x <- seq(0, 1, length.out = p)
banda <- function(c0, w) exp(-((x - c0) / w)^2)
X <- t(sapply(seq_len(n), function(i) {
  s <- runif(1, .5, 2) * banda(.3, .08) + runif(1, .5, 2) * banda(.7, .1)
  runif(1, .7, 1.3) * s + runif(1, -.3, .3) + runif(1, -.3, .3) * x + runif(1, -.3, .3) * x^2 + rnorm(p, 0, .003)
}))
colnames(X) <- seq_len(p)

sg <- function(m, pol, w) savitzkyGolay(X, m = m, p = pol, w = w)
pre <- sprintf('"X":%s,"snv":%s,"msc":%s,"emsc2":%s,"emsc3":%s,"sg_0_2_7":%s,"sg_1_2_11":%s,"sg_2_3_9":%s',
  mat(X), mat(standardNormalVariate(X)), mat(msc(X)),
  mat(EMSC(X, degree = 2)$corrected), mat(EMSC(X, degree = 3)$corrected),
  mat(sg(0, 2, 7)), mat(sg(1, 2, 11)), mat(sg(2, 3, 9)))

# tensor EEM: 3 fluoroforos gaussianos, ruido pequeno
set.seed(11)
I <- 12; J <- 15; K <- 18; R <- 3
g <- function(len, c0, w) exp(-((seq(0, 1, length.out = len) - c0) / w)^2)
B <- cbind(g(J, .2, .15), g(J, .5, .15), g(J, .8, .15))
C <- cbind(g(K, .3, .15), g(K, .55, .15), g(K, .75, .15))
A <- matrix(runif(I * R, .1, 2), I, R)
Tn <- array(0, c(I, J, K))
for (r in 1:R) Tn <- Tn + outer(outer(A[, r], B[, r]), C[, r])
Tn <- Tn + array(rnorm(I * J * K, 0, .01), c(I, J, K))
fit <- parafac(Tn, nfac = R, const = c("nonneg", "nonneg", "nonneg"), nstart = 20, maxit = 5000, ctol = 1e-10)
Bn <- sweep(fit$B, 2, sqrt(colSums(fit$B^2)), "/"); Cn <- sweep(fit$C, 2, sqrt(colSums(fit$C^2)), "/")
An <- sweep(fit$A, 2, sqrt(colSums(fit$B^2)) * sqrt(colSums(fit$C^2)), "*")
tens <- paste0("[", paste(sapply(1:I, function(i) mat(Tn[i, , ])), collapse = ","), "]")
erro <- sqrt(fit$SSE / sum(Tn^2))

v <- function(pkg) as.character(packageVersion(pkg))
writeLines(sprintf('{"versoes":{"R":"%s","prospectr":"%s","EMSC":"%s","multiway":"%s"},%s,"tensor":%s,"parafac_A":%s,"parafac_B":%s,"parafac_C":%s,"parafac_erro":%.17g}',
  paste(R.version$major, R.version$minor, sep = "."), v("prospectr"), v("EMSC"), v("multiway"),
  pre, tens, mat(An), mat(Bn), mat(Cn), erro), "tests/oraculos_r/oraculo_preproc_multiway.json")
