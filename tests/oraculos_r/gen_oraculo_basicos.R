# Gera oraculo_basicos.json: escala de Pareto e autoescala (R base), PCR (prcomp + lm) e kNN (pacote class).
# Rodar a partir desta pasta: Rscript gen_oraculo_basicos.R
library(class)
library(jsonlite)
set.seed(3)
X <- matrix(rlnorm(30 * 8), 30, 8) %*% diag(c(1, 10, 100, 1, 5, 50, 2, 1))
Xn <- matrix(rlnorm(6 * 8), 6, 8) %*% diag(c(1, 10, 100, 1, 5, 50, 2, 1))
y <- as.vector(X %*% c(.5, .02, .001, .3, 0, .01, .1, .2) + rnorm(30, 0, .2))
cl <- rep(c("a", "b"), 15)    # duas classes e k impar: sem empate, que o R sorteia
sds <- apply(X, 2, sd)
saida <- list(X = X, Xn = Xn, y = y, cl = cl, escalas = list())
for (modo in c("centrar", "autoescalar", "pareto")) {
  d <- switch(modo, centrar = rep(1, 8), autoescalar = sds, pareto = sqrt(sds))
  Z <- scale(X, center = TRUE, scale = d)
  Zn <- scale(Xn, center = attr(Z, "scaled:center"), scale = d)
  # sem tirar os atributos, o prcomp herda "scaled:scale" e o predict divide os novos dados outra vez
  Z <- matrix(Z, nrow(Z))
  Zn <- matrix(Zn, nrow(Zn))
  p <- prcomp(Z, center = TRUE, scale. = FALSE)
  pcr <- list()
  for (a in c(1, 3, 5)) {
    m <- lm(y ~ ., data = data.frame(y = y, p$x[, 1:a, drop = FALSE]))
    pcr[[as.character(a)]] <- as.vector(predict(m, data.frame(predict(p, Zn)[, 1:a, drop = FALSE])))
  }
  vizinhos <- list()
  for (k in c(1, 3, 5)) vizinhos[[as.character(k)]] <- as.character(knn(Z, Zn, factor(cl), k = k, use.all = TRUE))
  saida$escalas[[modo]] <- list(Zn = Zn, pcr = pcr, knn = vizinhos)
}
write_json(saida, "oraculo_basicos.json", digits = 12, auto_unbox = TRUE)
