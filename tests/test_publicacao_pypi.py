"""Preparacao do envio ao PyPI: README sem link relativo, commit no sdist, comando extra, workflow so' manual e
conferencia de versao (scripts/conferir_release.py). Roteiro em docs/contribuir/publicar_release.md."""
from __future__ import annotations

import datetime as dt
import importlib.util
import re
import sys
import tarfile
import types
import zipfile
from pathlib import Path

import pytest
import yaml

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts"))
import conferir_release as cr  # noqa: E402


def _setup(monkeypatch):
    """Importa o setup.py sem rodar o setup() (so' roda como __main__). O setuptools nao vem num venv novo do
    Python 3.12: no lugar dele entra um modulo falso so' com o que o setup.py importa."""
    try:
        import setuptools.command.build_py  # noqa: F401
        import setuptools.command.sdist  # noqa: F401
    except ImportError:
        falso = types.ModuleType("setuptools")
        falso.setup = lambda **kw: None
        for sub, cls in (("build_py", "build_py"), ("sdist", "sdist")):
            m = types.ModuleType(f"setuptools.command.{sub}")
            setattr(m, cls, type(cls, (), {}))
            monkeypatch.setitem(sys.modules, f"setuptools.command.{sub}", m)
        monkeypatch.setitem(sys.modules, "setuptools", falso)
        monkeypatch.setitem(sys.modules, "setuptools.command", types.ModuleType("setuptools.command"))
    spec = importlib.util.spec_from_file_location("setup_guaraci", RAIZ / "setup.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_readme_do_pypi_troca_link_relativo_e_ancora_e_deixa_os_absolutos(monkeypatch):
    rp = _setup(monkeypatch).readme_para_o_pypi
    h = "a" * 40
    texto = ("[L](LICENSE) [D](./docs/x.md) [S](#secao) [W](https://x.org/a) [M](mailto:a@b) "
             "![i](https://img.shields.io/b)")
    saida = rp(texto, h)
    base = f"https://github.com/ErleySC/guaraci/blob/{h}/"
    assert f"[L]({base}LICENSE)" in saida and f"[D]({base}docs/x.md)" in saida
    assert f"[S]({base}README.md#secao)" in saida
    assert "[W](https://x.org/a)" in saida and "[M](mailto:a@b)" in saida and "(https://img.shields.io/b)" in saida
    assert "/blob/master/LICENSE" in rp("[L](LICENSE)", None)


def test_readme_real_fica_sem_link_relativo(monkeypatch):
    saida = _setup(monkeypatch).readme_para_o_pypi((RAIZ / "README.md").read_text(encoding="utf-8"), "b" * 40)
    assert cr._LINK_NAO_ABSOLUTO.findall(saida) == []


def test_pyproject_nome_modulo_e_dois_comandos():
    t = (RAIZ / "pyproject.toml").read_text(encoding="utf-8")
    assert re.search(r'^name = "guaraci-chemometrics"$', t, re.M)
    assert re.search(r'^guaraci = "guaraci\.guaraci:main"$', t, re.M)
    assert re.search(r'^guaraci-chemometrics = "guaraci\.guaraci:main"$', t, re.M)
    assert 'dynamic = ["readme"]' in t and not re.search(r"^readme\s*=", t, re.M)


def test_workflow_de_publicacao_so_roda_a_mao_e_so_ele_tem_id_token():
    wf = yaml.safe_load((RAIZ / ".github/workflows/publicar-pypi.yml").read_text(encoding="utf-8"))
    gatilhos = wf.get("on", wf.get(True))            # o YAML 1.1 le a chave `on` como True
    assert set(gatilhos) == {"workflow_dispatch"}
    assert wf["permissions"] == {}
    assert wf["jobs"]["construir"]["permissions"] == {"contents": "read"}
    assert wf["jobs"]["publicar"]["permissions"] == {"id-token": "write"}
    assert wf["jobs"]["publicar"]["environment"]["name"] == "${{ inputs.destino }}"


@pytest.mark.parametrize("nome", ["publicar-pypi.yml", "scorecard.yml"])
def test_acoes_fixadas_por_hash_e_entrada_fora_do_shell(nome):
    texto = (RAIZ / ".github/workflows" / nome).read_text(encoding="utf-8")
    for uso in re.findall(r"uses:\s*(\S+)", texto):
        assert re.search(r"@[0-9a-f]{40}$", uso), uso
    wf = yaml.safe_load(texto)
    for job in wf["jobs"].values():
        for passo in job["steps"]:
            assert "${{" not in passo.get("run", ""), passo   # entrada do usuario so' por env:


def _escrever_repo(tmp_path, versao="1.0.1", cff_data="2026-12-20", changelog="## v1.0.1 — 2026-12-20"):
    (tmp_path / "src/guaraci").mkdir(parents=True)
    (tmp_path / "pyproject.toml").write_text(f'[project]\nversion = "{versao}"\n', encoding="utf-8")
    (tmp_path / "src/guaraci/config.py").write_text('__version__ = "1.0.1"\n', encoding="utf-8")
    (tmp_path / "CITATION.cff").write_text(f'version: "1.0.1"\ndate-released: "{cff_data}"\npreferred-citation:\n'
                                           f'  version: "1.0.1"\n', encoding="utf-8")
    (tmp_path / "CHANGELOG.md").write_text(f"# C\n\n{changelog}\n", encoding="utf-8")


def test_conferencia_da_tag_aceita_o_que_bate(tmp_path, monkeypatch):
    _escrever_repo(tmp_path)
    monkeypatch.setattr(cr, "RAIZ", tmp_path)
    assert cr.problemas_da_tag("v1.0.1", dt.date(2026, 12, 21), dt.date(2026, 12, 20)) == []


@pytest.mark.parametrize("tag,kw,trecho", [
    ("v1.0.2", {}, "tag v1.0.2"),
    ("v1.0.1", {"cff_data": "2026-12-30"}, "no futuro"),
    ("v1.0.1", {"cff_data": "2026-12-01"}, "anterior ao commit"),
    ("v1.0.1", {"changelog": "## Não lançado"}, "CHANGELOG"),
    ("v1.0.1", {"versao": "1.0.0"}, "config.__version__"),
])
def test_conferencia_da_tag_reprova_divergencia(tmp_path, monkeypatch, tag, kw, trecho):
    _escrever_repo(tmp_path, **kw)
    monkeypatch.setattr(cr, "RAIZ", tmp_path)
    problemas = cr.problemas_da_tag(tag, dt.date(2026, 12, 21), dt.date(2026, 12, 20))
    assert any(trecho in p for p in problemas), problemas


@pytest.mark.slow
def test_pacote_construido_leva_commit_e_readme_absoluto(tmp_path):
    """Constroi de verdade (sdist, e o wheel a partir dele) e confere com as regras do workflow de publicacao."""
    pytest.importorskip("build")
    import subprocess
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=RAIZ, capture_output=True, text=True).stdout.strip()
    if len(commit) != 40:
        pytest.skip("sem git")
    antes = (RAIZ / "src/guaraci/_commit_arquivo.txt").read_bytes()
    r = subprocess.run([sys.executable, "-m", "build", "--outdir", str(tmp_path), str(RAIZ)], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert (RAIZ / "src/guaraci/_commit_arquivo.txt").read_bytes() == antes   # o clone nao e' tocado
    whl = next(tmp_path.glob("*.whl"))
    with zipfile.ZipFile(whl) as z:
        linha = z.read("guaraci/_commit_build.txt").decode()
        entrada = next(n for n in z.namelist() if n.endswith("entry_points.txt"))
        assert "guaraci-chemometrics = guaraci.guaraci:main" in z.read(entrada).decode()
    assert linha.split()[0] == commit
    with tarfile.open(next(tmp_path.glob("*.tar.gz"))) as t:
        nome = next(n for n in t.getnames() if n.endswith("/src/guaraci/_commit_arquivo.txt"))
        assert t.extractfile(nome).read().decode().split()[0] == commit
    # "modificado" so' some num checkout limpo (o da CI de publicacao); aqui so' as outras regras
    problemas = [p for p in cr.problemas_do_dist(tmp_path, commit) if "mudanca local" not in p]
    assert problemas == []
