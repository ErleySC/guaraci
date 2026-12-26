# Publicar uma versão: Release, Zenodo, PyPI e Software Heritage

**Público:** quem mantém ou contribui com o código · **Estado:** manual · **Atualizado em:** ver `docs/qualidade/estado_do_projeto.md`

Como uma versão do GUARACI sai do repositório para os lugares onde alguém a instala ou a cita. Só o mantenedor
publica; nada aqui roda sozinho. O workflow de envio ao PyPI só é disparado à mão.

## Regras

- **Uma etiqueta publicada nunca se move.** A `v1.0.0` foi movida várias vezes antes de existir Release, DOI ou
  pacote no PyPI. Depois deles, mover a etiqueta faz o DOI e o pacote apontarem para um código que não é mais o da
  etiqueta. Qualquer mudança, por menor que seja, sai numa versão nova (`1.0.1`, `1.0.2`...).
- **Uma versão enviada ao PyPI não pode ser trocada.** Dá para marcá-la como *yanked*, não para reenviar o mesmo
  número com outro conteúdo. Por isso o envio passa antes pelo TestPyPI.
- Commits e etiquetas assinados, como o resto do `master`.
- Nomes: a distribuição no PyPI é `guaraci-lab` (o nome `guaraci` pertence a outro projeto). O módulo
  continua `guaraci` e o comando continua `guaraci`; o pacote traz também o comando `guaraci-lab` (o mesmo
  programa) para `uvx guaraci-lab` e `pipx run guaraci-lab` funcionarem. Renomear o módulo
  quebraria todo modelo `.joblib` salvo, que guarda o caminho `guaraci.<módulo>` de cada classe.
- Consequência: o pacote `guaraci` do PyPI (outro projeto, 0.3.2) também instala o módulo `guaraci/` e o comando
  `guaraci` (conferido no wheel em 2026-12-26). Os dois não convivem no mesmo ambiente; os READMEs e
  `docs/usuario/instalacao.md` dizem isso. O comando `guaraci-lab` é o único nome sem colisão.

## Configuração feita uma vez

1. **Zenodo**: entrar em zenodo.org com a conta do GitHub, abrir *GitHub* no menu da conta e ligar o repositório.
   Tem de ser feito **antes** de publicar a Release: o Zenodo só arquiva Releases publicadas depois de ligado. Os
   metadados vêm do `CITATION.cff` (não há `.zenodo.json`; se um dia houver, ele passa a valer sozinho).
2. **PyPI e TestPyPI, publicador confiável pendente** (em cada um, *Publishing* > *Add a new pending publisher*):
   projeto `guaraci-lab`, dono `ErleySC`, repositório `guaraci`, workflow `publicar-pypi.yml`, ambiente
   `pypi` no PyPI e `testpypi` no TestPyPI. Um publicador pendente não reserva o nome: ele só passa a existir no
   primeiro envio.
3. **Ambientes no GitHub** (*Settings* > *Environments*): criar `testpypi` e `pypi`, cada um com o mantenedor em
   *Required reviewers*. O envio fica parado até ele aprovar na tela do Actions.
4. **Proteção do `master` e das etiquetas** (*Settings* > *Rules* > *Rulesets*): uma regra para o ramo padrão que
   bloqueia exclusão e *force push* e exige commits assinados; outra para as etiquetas `v*` que bloqueia exclusão e
   atualização. Sem exigir pull request nem checagens obrigatórias: o mantenedor publica direto no `master`.

## Cada versão

1. Num commit assinado, atualizar a versão em `pyproject.toml`, `src/guaraci/config.py` (núcleo congelado: rodar
   `scripts/congelar_nucleo.py` depois), `CITATION.cff` (as duas `version` e `date-released`), os selos de versão
   dos dois READMEs e o `CHANGELOG.md` (a seção `## Não lançado` vira `## vX.Y.Z — AAAA-MM-DD`).
2. Conferir: `python scripts/conferir_release.py --tag vX.Y.Z`. Também roda no workflow de publicação.
3. Esperar a CI do `master` passar. Criar a etiqueta assinada (`git tag -s vX.Y.Z`) e enviá-la.
4. Publicar a Release no GitHub a partir da etiqueta. O Zenodo arquiva e cria o DOI em alguns minutos.
5. Actions > *Publicar no PyPI* > *Run workflow*, com a etiqueta e destino `testpypi`. Aprovar o envio. Conferir a
   página no TestPyPI e instalar de lá num ambiente limpo.
6. O mesmo com destino `pypi`.
7. Num commit seguinte: o DOI de conceito do Zenodo (o que sempre leva à versão mais nova) no `CITATION.cff`
   (`identifiers`) e na seção de citação dos READMEs, e a instalação por `pip install guaraci-lab` /
   `uv tool install guaraci-lab` nos READMEs e em `docs/usuario/instalacao.md`.
8. Pedir o arquivamento no Software Heritage (archive.softwareheritage.org, *Save code now*, URL do repositório).

## O que o workflow confere antes de enviar

`.github/workflows/publicar-pypi.yml` (só `workflow_dispatch`):
- a etiqueta tem o formato `vX.Y.Z` e está no `master`;
- etiqueta, `pyproject.toml`, `config.__version__`, `CITATION.cff` e `CHANGELOG.md` dizem a mesma versão, e a data
  do `CITATION.cff` não é anterior ao commit nem posterior a hoje;
- constrói sdist e wheel (o wheel a partir do sdist, como faz o PyPI) e roda `twine check --strict`;
- o conteúdo passa pelas regras de `scripts/auditar_pacote_construido.py`, o commit gravado no pacote é o da
  etiqueta, sem mudança local, e o README do pacote não tem link relativo (o `setup.py` troca cada um pelo arquivo
  no GitHub naquele commit; no PyPI um link relativo vira página 404);
- instala o wheel num ambiente limpo e roda `guaraci --version`, `guaraci-lab --version` e `import guaraci`.

O envio usa *Trusted Publishing*: não há token do PyPI guardado no repositório, e o job de envio só tem a
permissão `id-token: write`. O PyPI gera as atestações de procedência (PEP 740) de cada arquivo.

## OpenSSF Scorecard

`.github/workflows/scorecard.yml` avalia as práticas de segurança do repositório toda segunda e a cada push no
`master`. O resultado aparece em *Security* > *Code scanning* e é publicado na API do Scorecard, de onde vem o selo.
Ele não muda nada no repositório. Notas baixas esperadas enquanto o projeto tiver um só mantenedor: *Code-Review*
(ninguém revisa os commits de outra pessoa) e *Branch-Protection* até a regra do item 4 existir.
