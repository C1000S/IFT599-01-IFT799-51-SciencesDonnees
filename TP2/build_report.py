#!/usr/bin/env python3
"""Génère RAPPORT_TP2.pdf : page de garde (style IFT713_SRMA) + corps rendu
depuis RAPPORT_TP2.md.

Dépendances : python-markdown et Google Chrome (mode headless pour l'impression PDF).
    python -m venv venv && source venv/bin/activate
    pip install markdown
    python build_report.py
"""
import os
import shutil
import subprocess
import sys
import tempfile

import markdown

HERE = os.path.dirname(os.path.abspath(__file__))
MD_PATH = os.path.join(HERE, "RAPPORT_TP2.md")
OUT_PDF = os.path.join(HERE, "RAPPORT_TP2.pdf")
BANNER = os.path.join(HERE, "assets", "cover_uds_banner.jpg")

# ---- Métadonnées de la page de garde (cf. TP2-Specs.pdf) -------------------
COVER = {
    "titre_tp": "TP2 — Clustering et visualisation des données",
    "cours": "IFT 599 / IFT 799 — Science de données",
    "session": "Automne 2026",
    "professeur": "Professeur : Shengrui Wang",
    "equipe": [
        ("Cheikh Ahmadou Tidiane Ly", "lyzc3821"),
        ("Godsoul Mael Harmony Hounkou", "houg1304"),
        ("Mouhamadou Moustapha Gueye", "guem8961"),
    ],
    "faculte": "Faculté des Sciences — Département d'informatique",
    "date": "Novembre 2026",
}


def build_body_html():
    with open(MD_PATH, encoding="utf-8") as f:
        md_text = f.read()
    # Retirer le bloc de métadonnées d'en-tête (tout ce qui précède le premier
    # séparateur ---) : ces informations figurent désormais sur la page de garde.
    parts = md_text.split("\n---\n", 1)
    body_md = parts[1] if len(parts) == 2 else md_text
    return markdown.markdown(
        body_md,
        extensions=["tables", "fenced_code", "sane_lists", "attr_list"],
    )


def build_cover_html():
    membres = "\n".join(
        f'<div class="membre">{nom}, <b>{cip}</b></div>' for nom, cip in COVER["equipe"]
    )
    banner_uri = "file://" + BANNER
    return f"""
<section class="cover">
  <img class="cover-banner" src="{banner_uri}" alt="Université de Sherbrooke — Faculté des sciences">
  <div class="cover-title-block">
    <div class="cover-tp">{COVER['titre_tp']}</div>
    <div class="cover-cours">{COVER['cours']}</div>
    <div class="cover-session">{COVER['session']}</div>
    <div class="cover-prof">{COVER['professeur']}</div>
  </div>
  <div class="cover-team">
    <div class="cover-team-label">Équipe :</div>
    {membres}
  </div>
  <div class="cover-foot">
    <div>{COVER['faculte']}</div>
    <div>{COVER['date']}</div>
  </div>
</section>
"""


CSS = """
@page { size: A4; margin: 18mm 20mm; }
@page :first { margin: 0; }
* { box-sizing: border-box; }
body {
  font-family: "Liberation Serif", "Times New Roman", Georgia, serif;
  font-size: 11pt; line-height: 1.5; color: #1a1a1a; margin: 0;
}

/* ---------- Page de garde ---------- */
.cover {
  height: 297mm; width: 100%; padding: 0 0 20mm;
  page-break-after: always; text-align: center;
  display: flex; flex-direction: column; align-items: center;
}
.cover-banner {
  width: 100%; height: auto; display: block; margin-bottom: 26mm;
}
.cover-title-block { padding: 0 18mm; }
.cover-tp { font-size: 19pt; font-weight: bold; margin-bottom: 10mm; }
.cover-cours { font-size: 21pt; font-weight: bold; margin-bottom: 3mm; }
.cover-session { font-size: 13pt; margin-bottom: 1mm; }
.cover-prof { font-size: 13pt; font-weight: bold; }
.cover-team { margin-top: 26mm; }
.cover-team-label {
  font-size: 15pt; font-weight: bold; text-decoration: underline; margin-bottom: 5mm;
}
.cover-team .membre { font-size: 14pt; margin: 2mm 0; }
.cover-foot {
  margin-top: auto; font-variant: small-caps; font-size: 12pt; line-height: 1.6;
}

/* ---------- Corps ---------- */
h1 { font-size: 20pt; margin: 0 0 4mm; }
h2 {
  font-size: 15pt; margin: 9mm 0 3mm; padding-bottom: 1.5mm;
  border-bottom: 1px solid #cfcfcf; page-break-after: avoid;
}
h3 { font-size: 12.5pt; margin: 6mm 0 2mm; page-break-after: avoid; }
h4 { font-size: 11.5pt; margin: 4mm 0 2mm; page-break-after: avoid; }
p { margin: 0 0 2.5mm; text-align: justify; }
ul, ol { margin: 0 0 3mm; padding-left: 7mm; }
li { margin: 1mm 0; }
code {
  font-family: "Liberation Mono", "Courier New", monospace; font-size: 9.5pt;
  background: #f3f3f3; padding: 0.3mm 1mm; border-radius: 2px;
}
pre {
  background: #f6f8fa; border: 1px solid #e1e4e8; border-radius: 4px;
  padding: 3mm 4mm; overflow-x: auto; page-break-inside: avoid;
}
pre code { background: none; padding: 0; font-size: 9.5pt; }
blockquote {
  margin: 3mm 0; padding: 1mm 4mm; border-left: 3px solid #b8c4d0;
  background: #f7f9fb; color: #2c3e50;
}
table {
  border-collapse: collapse; width: 100%; margin: 3mm 0 5mm;
  font-size: 10pt; page-break-inside: avoid;
}
th, td { border: 1px solid #c9c9c9; padding: 1.4mm 2.4mm; text-align: left; }
th { background: #eef1f4; font-weight: bold; text-align: center; }
td code { font-size: 9pt; }
img {
  display: block; max-width: 85%; height: auto; margin: 4mm auto;
  page-break-inside: avoid;
}
hr { border: none; border-top: 1px solid #d8d8d8; margin: 6mm 0; }
"""


def main():
    chrome = (
        shutil.which("google-chrome")
        or shutil.which("chromium")
        or shutil.which("chromium-browser")
    )
    if not chrome:
        sys.exit("Google Chrome / Chromium introuvable.")

    cover = build_cover_html()
    body = build_body_html()
    base_uri = "file://" + HERE + "/"
    html = f"""<!DOCTYPE html>
<html lang="fr"><head><meta charset="utf-8">
<base href="{base_uri}">
<title>Rapport TP2 — Clustering et visualisation des données</title>
<style>{CSS}</style></head>
<body>
{cover}
<main>
{body}
</main>
</body></html>"""

    # Écrire le HTML dans le dossier du projet pour que figures/ et assets/ se résolvent.
    html_path = os.path.join(HERE, "_rapport_build.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)

    profile = tempfile.mkdtemp(prefix="chrome-pdf-")
    try:
        subprocess.run(
            [
                chrome, "--headless=new", "--disable-gpu", "--no-sandbox",
                f"--user-data-dir={profile}",
                "--no-pdf-header-footer",
                f"--print-to-pdf={OUT_PDF}",
                "file://" + html_path,
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    finally:
        shutil.rmtree(profile, ignore_errors=True)
        if os.path.exists(html_path):
            os.remove(html_path)

    print(f"OK -> {OUT_PDF}")


if __name__ == "__main__":
    main()
