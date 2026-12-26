#!/usr/bin/env bash
# GUARACI no Linux (e no macOS): abre o menu do terminal sem precisar ativar o ambiente.
# Uso: ./iniciar_guaraci.sh          (menu)
#      ./iniciar_guaraci.sh web      (app no navegador; qualquer subcomando do `guaraci` funciona)
# Procura, nesta ordem: o ambiente .venv desta pasta (o caminho do README), o ~/.venvs/guaraci e o comando
# `guaraci` no PATH (instalacao por pipx ou uv tool). No Linux Mint/Ubuntu/Debian o pip do sistema recusa
# instalar fora de um ambiente (PEP 668, erro "externally-managed-environment"): por isso o ambiente.
# Para abrir com dois cliques: chmod +x iniciar_guaraci.sh e, no gerenciador de arquivos, "Executar no terminal".
set -u
cd "$(dirname "$(readlink -f "$0")")" || exit 1

for py in ".venv/bin/python" "$HOME/.venvs/guaraci/bin/python"; do
    if [ -x "$py" ] && "$py" -c "import guaraci" >/dev/null 2>&1; then
        exec "$py" -m guaraci "$@"
    fi
done
if command -v guaraci >/dev/null 2>&1; then
    exec guaraci "$@"
fi

cat >&2 <<'MSG'

 [ERRO] Ambiente do GUARACI nao encontrado (nem .venv nesta pasta, nem ~/.venvs/guaraci, nem `guaraci` no PATH).
 Crie com os comandos abaixo, nesta pasta (leva alguns minutos):
   sudo apt install python3-venv
   python3 -m venv .venv
   .venv/bin/pip install ".[web,reports]"
 Ou instale como aplicativo, sem ambiente para ativar:
   sudo apt install pipx && pipx ensurepath
   pipx install ".[all]"

MSG
exit 1
