# Oraculo da curva de calibracao univariada (src/guaraci/curva_univariada.py).
# Referencias INDEPENDENTES: stats::lm / anova (base R), chemCal::inverse.predict (regressao inversa,
# com e sem peso) e investr::invest (intercepto-x da adicao de padrao).
# Rodar a partir da raiz: Rscript tests/oraculos_r/gen_oraculo_curva.R
suppressMessages({library(chemCal); library(investr)})
num <- function(v) paste(format(v, digits = 15, trim = TRUE), collapse = ",")
j <- function(...) { a <- list(...); paste0("{", paste(sprintf('"%s": [%s]', names(a), sapply(a, num)), collapse = ", "), "}") }

set.seed(42)
x <- rep(c(0.5, 1, 2, 5, 10, 20), each = 3)
y <- 0.01 + 0.045 * x + rnorm(length(x), 0, 0.002 + 0.0015 * x)
amostra <- c(0.212, 0.219, 0.208)
ya <- mean(amostra)

caso <- function(k, nome) {
  w <- x^(-k); w <- w * length(w) / sum(w)
  m <- lm(y ~ x, weights = w)
  co <- summary(m)$coefficients
  cheio <- lm(y ~ factor(x), weights = w)
  a <- anova(m, cheio)
  w0 <- if (k == 0) 1 else {
    xh <- max((ya - coef(m)[1]) / coef(m)[2], min(x)); unname(xh^(-k) * length(x) / sum(x^(-k)))
  }
  ip <- inverse.predict(m, amostra, ws = w0, alpha = 0.05)
  sprintf('"%s": %s', nome, j(coef = unname(coef(m)), ep = unname(co[, 2]), s = summary(m)$sigma,
                              F = a$F[2], p = a$`Pr(>F)`[2], conc = ip$Prediction, ep_conc = ip$`Standard Error`,
                              ic = ip$`Confidence Limits`))
}

xa <- rep(c(0, 2, 4, 6, 8), each = 2)
yadd <- 0.102 + 0.041 * xa + rnorm(length(xa), 0, 0.002)
df <- data.frame(c = xa, s = yadd)
ma <- lm(s ~ c, data = df)
# x_E = -(x em que a reta prevista zera); mean.response = TRUE: incerteza so' da reta
inv <- invest(ma, y0 = 0, interval = "Wald", mean.response = TRUE, lower = -20, upper = 0)

# intervalo por inversao (Fieller), o que o programa mostra na adicao
fie <- invest(ma, y0 = 0, interval = "inversion", mean.response = TRUE, lower = -20, upper = 0)

# Mandel: anova reta x quadratica; ponto suspeito: maior residuo estudentizado externo (rstudent), Bonferroni
diag <- function(k, nome) {
  w <- x^(-k); w <- w * length(w) / sum(w)
  m <- lm(y ~ x, weights = w); q <- lm(y ~ x + I(x^2), weights = w)
  rs <- rstudent(m); i <- which.max(abs(rs))
  sprintf('"diag_%s": %s', nome, j(mandel = anova(m, q)$`Pr(>F)`[2], indice = i - 1,
                                   p = min(1, length(x) * 2 * pt(-abs(rs[i]), length(x) - 3))))
}

saida <- paste0("{\n",
  sprintf('"dados": %s,\n', j(x = x, y = y, amostra = amostra, xa = xa, ya = yadd)),
  diag(0, "nenhum"), ",\n", diag(2, "1/x2"), ",\n",
  caso(0, "nenhum"), ",\n", caso(1, "1/x"), ",\n", caso(2, "1/x2"), ",\n",
  sprintf('"adicao": %s\n}\n', j(conc = -inv$estimate, ep = inv$se, ic = c(-fie$upper, -fie$lower))))
writeLines(saida, "tests/oraculos_r/oraculo_curva.json")
