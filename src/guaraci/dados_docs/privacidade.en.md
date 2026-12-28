# Privacy notice of the hosted demo

**Audience:** users of the hosted GUARACI demo · **Status:** draft, awaiting the maintainer's approval; not yet cited in the README or the app · English translation of `docs/usuario/privacidade.md`; if they differ, the Portuguese file prevails.

This notice describes what the **hosted demo** (GUARACI running on a server, in server mode) does with what you send. It describes the behaviour of the code; **it is not a statement of compliance with any law** and does not replace legal advice. When you use GUARACI installed on your own computer (`guaraci web` or the command line), nothing is sent to a project server: the files stay on your machine.

## 1. What the demo receives

- The files you upload: text tables (`.csv`, `.txt`, `.tsv`) and, on the prediction screen, the portable model (`.json`).
- The settings you choose on the screens (technique, preprocessing, validation).
- What the program produces from them: tables, figures and reports.
- Technical connection data recorded by the hosting itself (for example the visitor's network address). This is done by the hosting platform, not by GUARACI (see section 5).

GUARACI asks for no name, e-mail or sign-up, uses no user accounts and includes no usage analytics or tracking code. Streamlit usage statistics are turned off in the project settings.

## 2. What the data is used for

Only to run the analysis you asked for and show the result in your session. The project does not use what you send to train models, build data sets or publish anything.

## 3. Where it is kept and for how long

- **Session folder.** Each visit gets its own folder with a random name, holding your uploads and results. Another visitor cannot open it through the app.
- **When it is deleted.** When your session ends, that is, when the server discards the session state (for example when you close the tab and the connection expires) or when the server process ends normally.
- **6-hour safety net.** Whenever a new session starts, the server deletes session folders untouched for more than 6 hours. **Limitation:** this sweep only runs when someone opens a new session. If the server stops abruptly and nobody visits afterwards, the folder may remain beyond 6 hours until the next visit or until the hosting discards the temporary disk.
- **Memory.** While the session is open, the uploaded content is also in server memory.
- The program keeps no backup of your uploads. Copies and logs the hosting may keep are not controlled by GUARACI.

## 4. Error logs

When something fails, the screen shows only a short message and an 8-character error code. The full technical detail goes to the **server log** with the same code. That log may contain fragments of error messages, such as the name of a column or file you sent. Whoever operates the hosting may have access to it, and the hosting decides how long it is kept.

## 5. Third-party hosting

The demo runs on a hosting company's infrastructure, which is not the project. Its servers may be **outside Brazil**, and the platform applies its own privacy and logging rules, which you should read on its site.

## 6. What you should and should not send

- **Do not send personal data** (people's names, documents, health or contact data) **or secret, confidential or contract-bound data**. Use synthetic data or data already openly published.
- Upload limits: up to 50 MB per file; tables of up to 100,000 rows, 50,000 columns and 20 million cells.
- For data that cannot leave your computer, install the program and run it locally (`docs/usuario/instalacao.md`).

## 7. Your rights and contact

Uploads are deleted at the end of the session and the program keeps no identification of you, so the project holds no record to correct or delete. For questions: open a GitHub Discussion; if it cannot be public, use GitHub's private channel (*Security* tab, *Report a vulnerability*).

Terms of use of the demo: see the `termos` topic.
