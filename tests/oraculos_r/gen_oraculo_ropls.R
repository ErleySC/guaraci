# Gera tests/oraculos_r/oraculo_ropls.json: referencias do pacote ropls (Bioconductor, CeCILL) para
#  - OPLS-DA binario (1 componente preditivo + k ortogonais, X so' centrado): escores preditivo e
#    ortogonais, Y ajustado e VIP preditivo;
#  - PLS-DA binario sem componentes ortogonais: VIP (o VIP classico de Wold).
# O Bioconductor e o CRAN ficam fora do alcance do ambiente de geracao; o ropls e' carregado do espelho
# publico no GitHub (github.com/bioc/ropls, commit gravado no JSON) com `source()` de allClasses.R e
# opls-functions.R, chamando a funcao interna `.coreF` -- o mesmo nucleo que `opls()` chama.
# Uso (fora da CI; o JSON gerado e' o que entra no repositorio):
#   apt-get install r-base-core
#   git clone https://github.com/bioc/ropls /caminho/ropls
#   ROPLS_SRC=/caminho/ropls Rscript tests/oraculos_r/gen_oraculo_ropls.R
suppressMessages(library(methods))
src <- Sys.getenv("ROPLS_SRC")
suppressWarnings({ source(file.path(src, "R", "allClasses.R")); source(file.path(src, "R", "opls-functions.R")) })
versao <- read.dcf(file.path(src, "DESCRIPTION"), fields = "Version")[1, 1]
commit <- system(paste("git -C", shQuote(src), "rev-parse HEAD"), intern = TRUE)
num <- function(x) paste0("[", paste(sprintf("%.17g", as.numeric(x)), collapse = ","), "]")
mat <- function(m) paste0("[", paste(apply(as.matrix(m), 1, num), collapse = ","), "]")
idF <- function(inpMCN, c2nL = TRUE) inpMCN     # y ja' numerico 0/1 (o que .char2numF faz com 2 classes)

espectros <- function(seed, n, p) {
  set.seed(seed)
  eixo <- seq(0, 1, length.out = p)
  y <- rep(0:1, length.out = n)
  base <- exp(-((eixo - 0.5) / 0.3)^2); pico <- exp(-((eixo - 0.6) / 0.05)^2)
  deriva <- eixo                                 # variacao sistematica nao ligada a y (o que o OPLS filtra)
  X <- outer(runif(n, 0.8, 1.2), base) + outer(0.05 * y + runif(n, 0, 0.03), pico) +
       outer(rnorm(n, 0, 0.2), deriva) + matrix(rnorm(n * p, 0, 0.01), n, p)
  list(X = X, y = y)
}

casos <- character()
for (cs in list(list(id = "A", seed = 31, n = 20, p = 40, orto = 1),
                list(id = "B", seed = 32, n = 24, p = 120, orto = 2),
                list(id = "C", seed = 33, n = 30, p = 60, orto = 3))) {
  d <- espectros(cs$seed, cs$n, cs$p)
  y <- matrix(d$y, ncol = 1)
  o <- .coreF(xMN = d$X, yMCN = y, orthoI = cs$orto, predI = 1, scaleC = "center", algoC = "nipals",
              crossvalI = 7, subsetL = FALSE, subsetVi = numeric(), .char2numF = idF, info.txtC = "none")
  p <- .coreF(xMN = d$X, yMCN = y, orthoI = 0, predI = 2, scaleC = "center", algoC = "nipals",
              crossvalI = 7, subsetL = FALSE, subsetVi = numeric(), .char2numF = idF, info.txtC = "none")
  casos <- c(casos, sprintf(paste0('{"id":"%s","seed":%d,"n_orto":%d,"X":%s,"y":%s,',
    '"opls":{"t_pred":%s,"t_orto":%s,"yhat":%s,"vip_pred":%s,"vip_orto":%s},',
    '"pls2lv":{"vip":%s,"yhat":%s}}'),
    cs$id, cs$seed, cs$orto, mat(d$X), num(d$y),
    num(o@scoreMN[, 1]), mat(o@orthoScoreMN), num(o@suppLs$yPreMN), num(o@vipVn), num(o@orthoVipVn),
    num(p@vipVn), num(p@suppLs$yPreMN)))
}
json <- sprintf('{"versoes":{"R":"%s","ropls":"%s","ropls_commit":"%s"},"casos":[%s]}',
                paste(R.version$major, R.version$minor, sep = "."), versao, commit, paste(casos, collapse = ","))
writeLines(json, "tests/oraculos_r/oraculo_ropls.json")
