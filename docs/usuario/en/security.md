# Security policy — GUARACI

**Audience:** everyone · **Status:** manual · English translation of `SECURITY.md`; if they differ, the Portuguese file prevails.

## How to report a vulnerability

**Private channel:** use GitHub's private vulnerability report: on the repository page, *Security* tab, *Report a vulnerability* (<https://github.com/ErleySC/guaraci/security/advisories/new>). Only the maintainers see it. **Do not open a public issue with details** of a vulnerability that is not fixed yet. The project publishes no e-mail address. General questions go to GitHub Discussions (see `SUPPORT.md`).

**Timing:** the goal is a first reply within 7 business days, with no guarantee of timing or fix (one person maintains the project). If possible, include steps to reproduce, the version (`guaraci --version`) and the operating system.

**Supported versions:** the latest published release and the `master` branch. While there is no release in a package repository, only `master` counts.

## Threat model: two modes of the web app

The web app (`app_quimiometria.py`) runs in one of two modes, chosen by an environment variable. **The default is the safe one.**

| | **Server mode (default)** | **Local mode** (`GUARACI_LOCAL_MODE=1`) |
|---|---|---|
| Who the visitor is | Anyone, untrusted | Only you, on your machine |
| Input | Table upload only (`.csv`, `.txt` or `.tsv`, up to 50 MB) or synthetic demo | Any path, folders, CSV, HSI |
| Where files go | Isolated session folder, random id, **deleted at the end of the session** (and swept after 6 h) | Where you choose |
| `config.yaml` | **Never read or written**; settings belong to the session (you can download the YAML) | Read/written in the app folder |
| Model for prediction | **Only the portable `.portatil.json`** (runs no code) | `.joblib` with signed manifest |
| Errors | Short message and error code; the traceback goes only to the server log | Full traceback |

Local use: `guaraci web` (starts the installed app, turns local mode on and binds to `127.0.0.1`) or `GUARACI_LOCAL_MODE=1 streamlit run app_quimiometria.py`.

### Hardening in server mode

- **Upload:** only `.csv`, `.txt` and `.tsv`, at most 50 MB, and the table is refused before being fully read if it exceeds 100,000 rows, 50,000 columns or 20 million cells. The file name is sanitised and the refusal message shows no path.
- **Cost ceilings:** permutations and Wold permutations limited to 1000; BCa and VIP bootstrap limited to 2000. The ceiling only lowers the requested value, and the screen says when it did.
- **Errors:** the visitor sees only a short message and a code; details stay in the server log.
- **Model:** only the portable `.json`; no `.joblib` is loaded.
- **Local signing key** (`~/.guaraci/model_signing.key`): created with owner-only permission (`0o600` on POSIX).

**If you host it.** These limits come from the repository's `.streamlit/config.toml` and `Dockerfile`. Installing the package and running `streamlit run` directly on a server **does not** apply them. On a network, use the repository `Dockerfile` or pass the options on the command line. `guaraci web` is for local use and must not be exposed on the network. **In a network deployment do not set `GUARACI_LOCAL_MODE`.**

## Loading a `.joblib` model is arbitrary code execution

GUARACI saves trained models as `.joblib`, which uses **pickle**. A pickle can contain instructions that **run code the moment the file is loaded**, before any content check. This is how pickle works (scikit-learn, joblib, pandas…), but it means loading a `.joblib` of unknown origin is like running an unknown program.

### What GUARACI does

1. **`guaraci.predicao.load_model(path, confiar=False)`** is the only place a `.joblib` is loaded. It refuses by default; `confiar=True` is the explicit human confirmation (a y/n question in the CLI, a mandatory box in the local web app).
2. **Signed manifest, fail-closed.** Every `modelo_plsda.joblib` written by the pipeline comes with `<model>.manifest.json` holding the file's SHA-256 and an **HMAC-SHA256 signature made with a local secret key** (`~/.guaraci/model_signing.key`, never sent anywhere). The model loads **only if** the manifest exists, is readable, its `sha256` matches and the signature is valid for this installation's key. The file is read once: the bytes whose hash was checked are the ones loaded.
   - The hash alone is only integrity; the signature is what authenticates the origin.
   - A model from another machine does not load until you **sign it explicitly**, after checking where it came from. An integrity failure is **never** offered for signing.
3. **Portable JSON model** (`modelo_plsda.portatil.json`): plain data, runs no code. The only format accepted by the web app in server mode.
4. **Web in server mode:** see the table above. Class labels and user data are escaped before any HTML, and absolute paths are hidden from error messages.

### What this does NOT solve

- The signature proves **this installation** released the file, not that the content is safe. If you sign a malicious `.joblib`, it runs.
- There is no automatic "is this safe" check for pickle.
- Anyone who can write to your home folder (`~/.guaraci`) and read your key can forge signatures: the threat model is "file coming from outside", not "malware already running as you".
- Local mode is **not** to be exposed on a network.

### Recommendations

- Load only `.joblib` files you trained yourself or that come from a source you control. Prefer sharing **data** or the **portable `.json` model**.
- Never sign a `.joblib` received by e-mail or public link.
- In public deployments, keep `GUARACI_LOCAL_MODE` **off**.

## Dependencies with a known alert

`pip-audit` runs in CI. An alert is only ignored with a written reason here and in `.github/workflows/test.yml`; each exception is reviewed at every release of the dependency.

| alert | package | why it is ignored | when it goes |
|---|---|---|---|
| CVE-2026-137940 | Pillow 13.0.0 | `INT32_MIN / -1` division in `ImageMath` crashes the process with a crafted TIFF. GUARACI does not call `ImageMath`, and Pillow 13.0.0 is the latest version, with no published fix (checked 2026-12-26). | When the fixed version is out: raise the Pillow floor and remove `--ignore-vuln`. |
