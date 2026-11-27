"""Write paper_writing_kit/04_LITERATURE_FACTS.md from the comparison tables
(paper/tables/literature_A.tex, literature_B.tex), the theme subsections of
paper/main.tex and the reference list (paper/references_items.tex)."""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
P = os.path.join(ROOT, "paper")
OUT = os.path.join(ROOT, "paper_writing_kit", "04_LITERATURE_FACTS.md")
COLS = ["Problem", "Methodology", "Dataset", "Evaluation", "Key findings", "Limitations"]


def clean(s):
    s = " ".join(s.split())
    for a, b in [("\\&", "&"), ("--", "–"), ("\\%", "%"), ("$\\pm$", "±"), ("$\\sim$", "~"),
                 ("\\textbf", ""), ("\\emph", ""), ("\\,", " "), ("{,}", ","), ("\\ ", " ")]:
        s = s.replace(a, b)
    s = re.sub(r"\\url\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\$([^$]*)\$", r"\1", s)
    return s.replace("{", "").replace("}", "").strip()


def rows():
    out = {}
    for f in ("literature_A.tex", "literature_B.tex"):
        t = open(os.path.join(P, "tables", f)).read()
        body = t[t.index("\\midrule") + 8:t.index("\\bottomrule")]
        for r in body.split("\\\\"):
            r = r.replace("\\addlinespace", "").strip()
            m = re.match(r"\\cite\{([^}]+)\}\s*(.*)", r, re.S)
            if not m:
                continue
            cells = [c.strip() for c in re.split(r"(?<!\\)&", m.group(2))]
            out[m.group(1)] = [clean(c) for c in cells]
    return out


def bib():
    t = open(os.path.join(P, "references_items.tex")).read()
    return {k: clean(v) for k, v in re.findall(r"\\bibitem\{([^}]+)\}(.*?)(?=\\bibitem|\Z)", t, re.S)}


def themes():
    t = open(os.path.join(P, "main.tex")).read()
    lit = t[t.index("\\section{Literature Review"):t.index("\\subsection{Comparative Analysis}")]
    return re.findall(r"\\subsection\{([^}]+)\}\s*\\WRITE\{\\cite\{([^}]+)\}\}", lit)


def main():
    R, B = rows(), bib()
    L = ["# Literature: facts for the review (20 journal articles, 2025–2026, plus the base paper)", "",
         "Source: the Phase-2 comparison tables (`paper/tables/literature_A.tex`, `literature_B.tex`, already in "
         "the paper as Tables comparisonA/B) and the reference list. Write the review in your own words: "
         "for each article cover problem, method, dataset, evaluation, findings and limitations, then compare "
         "articles with each other (agreements, disagreements, what none of them does).", ""]
    n = 0
    for theme, keys in themes():
        ks = [k.strip() for k in keys.split(",")]
        L += [f"## {theme} ({len(ks)} articles)", ""]
        for k in ks:
            n += 1
            name, *cells = R.get(k, ["(not in table)"] + [""] * 6)
            L += [f"### {n}. {name}  — cite key `{k}`", "", f"*Reference:* {B.get(k, '?')}", ""]
            L += [f"- **{c}:** {v}" for c, v in zip(COLS, cells)] + [""]
    base = R.get("moreno2026")
    if base:
        L += ["## Base paper row (as in Table comparisonA)", "", f"### {base[0]} — cite key `moreno2026`", ""]
        L += [f"- **{c}:** {v}" for c, v in zip(COLS, base[1:])] + [""]
    L += ["## Cross-cutting observations (for the Comparative Analysis and Research Gap boxes)", "",
          "- Platform: almost every article uses Twitter/X benchmarks (TwiBot-20/22, Cresci-15/17, "
          "Bot Repository); Meng 2026 uses Bluesky; only the base paper studies Mastodon.",
          "- Graph and temporal models (BotDMM, LLMBotGuard, CB-MTE, MMHGT, dual-GNN, synthetic-graph work) need "
          "follow/interaction graphs or post sequences that the public Fediverse release does not contain.",
          "- Explainability studies agree with the base paper's metadata-only finding: Lopez-Joya 2026 finds "
          "metadata can match state of the art while staying interpretable; Zhang 2025 finds compact behavioural "
          "features with a random forest effective and interpretable.",
          "- Calibration or uncertainty is studied by Giroux 2025 (Bayesian NN); most others report "
          "accuracy/F1 only, often on balanced samples (e.g. Razo 2026, 1,000 accounts 50/50).",
          "- Significance testing over repeated CV is rare; reviews (Cresci 2025, Alkathiri 2025, Meng 2026) "
          "call for more rigorous and replicable evaluation.",
          "- Ethical work (FATe 2026) stresses false positives harm real users → supports a review queue "
          "instead of automatic bans (our triage).", ""]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w").write("\n".join(L))
    print(n, "articles ->", OUT)


if __name__ == "__main__":
    main()
