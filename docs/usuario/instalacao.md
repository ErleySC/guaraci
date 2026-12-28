# Instalação do GUARACI

**Público:** quem usa ou testa o programa · **Estado:** manual · **Atualizado em:** ver `docs/qualidade/estado_do_projeto.md`

Este guia cobre Windows, macOS, Linux e WSL. **A versão curta, de 5 passos por sistema, está na seção Instalação do [README](../../README.pt-BR.md)**; aqui ficam os detalhes e as mensagens de erro. **macOS: verificado só pelos testes automáticos**; ninguém usou o programa de verdade lá, então relate o que acontecer. O GUARACI precisa de **Python 3.11 ou mais novo**; recomendamos o **3.12**, e 3.11 a 3.13 são testados na CI. O **3.14** roda (na CI só no Windows), mas lá não existe o leitor de pastas `.D` da Agilent/Waters (`rainbow-api`): exporte esses dados para CSV. Ainda não há pacote publicado no PyPI (o nome `guaraci` no PyPI pertence a outro projeto, sem relação com este: não o instale): a instalação parte da pasta do projeto (o `.zip` do GitHub ou um clone). Quando for publicado, o pacote se chamará `guaraci-lab`; o comando continua `guaraci` (há também `guaraci-lab`, o mesmo programa, para `uvx` e `pipx run`) e o módulo continua `guaraci`, de modo que modelos `.joblib` já salvos seguem abrindo. Por isso o GUARACI e o outro pacote `guaraci` do PyPI (0.3.2, de outro autor) não convivem no mesmo ambiente: os dois instalam a pasta `guaraci/` e o comando `guaraci`, e o último instalado sobrescreve o primeiro; desinstalar um deles apaga arquivos do outro. Use um ambiente separado (`python3 -m venv`, `pipx`, `uv tool`) para cada um.

**Instalou antes de 2026-12-26 a partir da pasta?** O pacote se chamava `guaraci-chemometrics` e passou a `guaraci-lab`. Antes de reinstalar, rode `pip uninstall guaraci-chemometrics` (com o mesmo Python): sem isso, os dois nomes ficam registrados para os mesmos arquivos e um `pip uninstall` futuro deixa restos.

## Requisitos mínimos

**Recomendado:** 4 GB de RAM e 2 núcleos, 2 GB de disco livre, Python 3.11 ou mais novo. Internet só para instalar.

Medido em 2026-12-28 numa máquina Linux de nuvem (Python 3.13), com dados sintéticos e memória e núcleos limitados. **Não foi testado em computador fraco de verdade, nem no Windows ou no macOS.** A memória abaixo é a do programa; o sistema operacional e o navegador somam a parte deles.

| O quê | Medida |
|---|---|
| Disco, só o núcleo (`pip install .`) | cerca de 360 MB |
| Disco, `pip install ".[reports]"` (instalação padrão) | cerca de 380 MB (download de 105 MB) |
| Disco, `pip install ".[web,reports]"` | cerca de 690 MB (download de 190 MB) |
| Disco, `pip install ".[all]"` | cerca de 800 MB (download de 220 MB) |
| Abrir o programa (`guaraci --version`) | 0,2 s |
| Análise de exemplo (60 espectros), figuras a 600 dpi | 18 s, pico de 630 MB (um núcleo basta) |
| A mesma, com `dpi: 300` | 18 s, pico de 280 MB (rodou limitada a 384 MB) |
| 300 espectros × 1500 variáveis, 300 dpi | 45 s, pico de 310 MB (2 núcleos) |
| 1000 espectros × 1500 variáveis, 300 dpi | 3 min, pico de 630 MB (2 núcleos) |
| Interface web aberta, antes de analisar | cerca de 350 MB, fora o navegador |

- **Pouca memória:** o que mais pesa é a resolução das figuras. Com menos de 6 GB livres o programa já baixa para 300 dpi sozinho; você também pode pôr `dpi: 300` no `config.yaml`. Os números não mudam.
- **Processos paralelos** (`n_jobs_permutacao`): com 4 processos o exemplo caiu de 19 s para 15 s, mas a memória quase dobrou. Deixe em 1 numa máquina fraca.
- **Arquivos grandes:** ler um CSV de centenas de MB consome muita memória antes de qualquer análise.

## Windows

1. Instale o **Python 3.12** em <https://www.python.org/downloads/> e marque *"Add Python to PATH"*.
2. Baixe o GUARACI (botão **Code → Download ZIP** no GitHub), descompacte em uma pasta de nome curto (por exemplo, `C:\guaraci`) e **evite pastas sincronizadas** com a nuvem (serviços de sincronização): a sincronização pode travar arquivos durante a instalação e corromper o ambiente virtual.
3. Abra o PowerShell **dentro** dessa pasta e rode, uma linha por vez:

   ```powershell
   py -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install ".[reports]"
   python -m guaraci demo
   ```

   Use sempre `python -m guaraci ...` no lugar de `guaraci ...`: funciona igual e evita o bloqueio do `guaraci.exe` descrito abaixo.

**Se o PowerShell recusar o `Activate.ps1`** (mensagem sobre "execução de scripts desabilitada"), libere só para esta janela e repita o comando de ativação:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

Isso vale apenas até fechar a janela. Outra saída é não ativar nada e chamar o Python do ambiente direto: `.venv\Scripts\python.exe -m guaraci doctor`. No Prompt de Comando (`cmd`), use `.venv\Scripts\activate.bat`.

**Se o Windows disser que `guaraci.exe` foi bloqueado por política de Controle de Aplicativo**, o bloqueado é o atalho `guaraci.exe` que o `pip` cria a cada instalação, que não tem assinatura digital. Repetir o comando não resolve, e o bloqueio volta a cada reinstalação. Chame o programa pelo Python, que é assinado: `python -m guaraci` (ou `py -m guaraci` fora de um ambiente virtual). Um atalho na área de trabalho deve apontar para `python.exe` (ou `pythonw.exe`) com o argumento `-m guaraci`, nunca para `guaraci.exe`.

**Se o `guaraci doctor` terminar dizendo que o Controle de Aplicativo bloqueou um arquivo**, rode o mesmo comando de novo: o Windows costuma liberar a biblioteca depois da primeira checagem. Se continuar bloqueando, o Python usado provavelmente não é o instalador oficial do python.org (por exemplo, um Python que vem embutido em outra ferramenta); recrie o ambiente com o oficial.

## macOS

1. Instale o **Python 3.12** pelo instalador `.pkg` de <https://www.python.org/downloads/macos/>. Se o Terminal oferecer instalar as "ferramentas de linha de comando do desenvolvedor", aceite.
2. Baixe o ZIP do GitHub (**Code → Download ZIP**) e dê dois cliques para extrair.
3. No **Terminal**, digite `cd ` (com espaço no fim), arraste a pasta extraída para a janela e aperte Enter. Depois, uma linha por vez:

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install ".[reports]"
   python -m guaraci demo
   ```

- **Não use `".[benchmark]"` (nem `".[all,benchmark]"`) no Mac sem antes rodar `brew install libomp`:** o extra `benchmark` traz o `xgboost`, que precisa dessa biblioteca no macOS. O `.[all]` não inclui o `benchmark` (desde 2026-12-26), e o caminho acima também não.
- **`python3: command not found` ou versão errada:** feche e abra o Terminal depois de instalar o Python, e confira com `python3 --version`.
- **Mac com chip Apple (M1 ou mais novo):** o instalador do python.org já é compatível; não é preciso Rosetta.

## Linux (Ubuntu, Debian e Linux Mint)

No Debian e no Ubuntu o módulo `venv` vem em um pacote separado; sem ele, o `python3 -m venv` falha com a mensagem "ensurepip is not available". Instale o pacote da versão do Python que você usa (aqui, 3.12):

```bash
sudo apt update
sudo apt install python3.12 python3.12-venv
cd guaraci                      # a pasta descompactada ou clonada
python3.12 -m venv .venv
source .venv/bin/activate
pip install ".[reports]"
python -m guaraci demo
```

Outras distribuições: use o pacote equivalente do seu gerenciador (o nome varia). As figuras são gravadas em arquivo sem abrir janela, então o **Tk não é necessário** para rodar o GUARACI; só instale `python3-tk` se os seus próprios scripts quiserem janelas do matplotlib.

No `zsh` (padrão em alguns sistemas), mantenha as **aspas** em `".[reports]"`: sem elas o shell interpreta os colchetes e o `pip` falha.

### `error: externally-managed-environment` (PEP 668)

No Ubuntu 23.04 em diante, no Debian 12 em diante e no Linux Mint 22 em diante, o Python do sistema recusa `pip install` fora de um ambiente virtual e mostra `error: externally-managed-environment`. Não é defeito do GUARACI, e **não** contorne com `sudo pip` nem com `--break-system-packages`: isso mistura pacotes com os do sistema e pode quebrar programas dele. Há dois caminhos:

1. **Ambiente virtual** (o caminho acima): ative o `.venv` antes de cada `pip`. É o único em que `guaraci doctor --instalar` funciona, porque usa o `pip` do ambiente.
2. **Como aplicativo, por `pipx`** (ou `uv tool`), sem ambiente para ativar:

   ```bash
   sudo apt install pipx
   pipx ensurepath                 # feche e abra o terminal depois
   cd guaraci                      # a pasta descompactada ou clonada
   pipx install ".[reports]"
   guaraci demo
   ```

   O ambiente do `pipx` não tem `pip` próprio: para acrescentar um extra depois, rode de novo, na pasta, `pipx install --force ".[all]"` (o `guaraci doctor --instalar` diz isso quando detecta esse caso). O mesmo vale para `uv tool install --force ".[all]"`.

### Abrir sem ativar nada: `iniciar_guaraci.sh`

Na pasta do GUARACI, `./iniciar_guaraci.sh` abre o menu e `./iniciar_guaraci.sh web` abre o app no navegador (qualquer subcomando do `guaraci` funciona). O script procura, nesta ordem, o `.venv` da pasta, o `~/.venvs/guaraci` e o comando `guaraci` do `pipx`; se não achar nenhum, mostra os comandos para criar o ambiente. Para abrir com dois cliques no gerenciador de arquivos do Mint, deixe-o executável (`chmod +x iniciar_guaraci.sh`, já vem assim no clone) e escolha "Executar no terminal".

## WSL (Windows com Linux por dentro)

O WSL com Ubuntu segue exatamente os passos do Linux acima, dentro do terminal do Ubuntu. Dois cuidados:

- Trabalhe numa pasta **dentro** do Linux (por exemplo, `~/guaraci`), não em `/mnt/c/...`: o disco do Windows visto pelo WSL é bem mais lento e mistura tipos de fim de linha.
- `guaraci web` abre o servidor em `127.0.0.1`; o navegador do Windows costuma alcançá-lo pelo endereço `http://localhost:...` que o Streamlit imprime no terminal. Se não alcançar, confira esse endereço e a porta.

## O que instalar (extras)

| Comando | Para que serve |
|---|---|
| `pip install .` | Núcleo: terminal (`guaraci`), análises e gráficos. |
| `pip install ".[web]"` | Núcleo + app no navegador (`guaraci web`). |
| `pip install ".[reports]"` | Relatórios em PDF, Word, Excel e PowerPoint. |
| `pip install ".[all]"` | Tudo isso e os leitores de instrumentos opcionais (mais demorado e maior). Não inclui o `benchmark`. |
| `pip install ".[benchmark]"` | Comparação opcional com SVM, RF e XGBoost (`xgboost` e `shap`; no Linux puxa cerca de 400 MB, incluindo uma biblioteca CUDA). |
| `pip install ".[opus]"`, `".[spc]"`, `".[rmn]"`, `".[hplc]"` | Só o leitor de um formato: Bruker OPUS, Thermo/Galactic SPC, pasta Bruker de RMN, pasta Agilent/Waters de HPLC/GC. |
| `pip install ".[multiway]"`, `".[imagem]"` | PARAFAC (fluorescência 3D e HSI) e textura de imagem. |

**Não sabe o que falta? Deixe o GUARACI instalar.** `guaraci doctor --instalar` confere o ambiente, mostra o que falta (relatórios e os leitores de OPUS, SPC, RMN e HPLC/GC, PARAFAC, textura de imagem e PCV disponíveis para o seu Python), pergunta se pode instalar e roda o `pip` do mesmo Python que executa o GUARACI. Com `--sim` ele não pergunta. As versões vêm do próprio pacote instalado, então funciona também a partir de um clone. A interface web não entra (instale com `pip install ".[web]"`). Fica de fora o extra `benchmark` (`xgboost` e `shap`, grandes, só para comparar com outros algoritmos): `pip install ".[benchmark]"`. Se o `pip` falhar (sem conexão, por exemplo), o comando sai com erro e `guaraci doctor` mostra o que continua faltando. O `rainbow-api` (HPLC/GC) não tem versão para o Python 3.14 em diante; o `doctor` avisa e sugere exportar os dados para CSV.

Sem um desses extras o programa roda, mas o formato correspondente não abre: a tela `[2.4]` marca o formato com `(extra: pip install ...)` e avisa quando você o escolhe, e `guaraci doctor` e `guaraci checar` listam o que falta e quais técnicas isso afeta.

Para trabalhar no código do projeto (e não só usá-lo), veja [`CONTRIBUTING.md`](../../CONTRIBUTING.md).

## Conferir que deu certo

```bash
guaraci --version      # mostra a versão instalada e o commit de onde ela veio
guaraci doctor         # confere Python, memória, processador e bibliotecas
guaraci demo           # roda a análise completa em dados sintéticos
```

Um `[ausente]` em um extra opcional (como `streamlit`) **não é erro**: só quer dizer que aquele recurso não foi instalado.

**Terminal de fundo claro?** A paleta foi pensada para fundo escuro. Em fundo branco, defina `GUARACI_TERMINAL=claro` antes de rodar (no PowerShell: `$env:GUARACI_TERMINAL = "claro"`; no Linux: `export GUARACI_TERMINAL=claro`).

## Quando algo dá errado

- Anote a mensagem **exatamente como apareceu**, o sistema operacional, a versão (`guaraci --version`) e o comando usado.
- Veja [`SUPPORT.md`](../../SUPPORT.md) para saber onde perguntar e como relatar o erro.
- O roteiro [`roteiro_teste_usabilidade.md`](roteiro_teste_usabilidade.md) mostra uma instalação completa, passo a passo, em um ambiente virgem.
