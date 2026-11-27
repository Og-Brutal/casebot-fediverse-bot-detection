"""List every \\WRITE{...} box of paper/main.tex, grouped by section, into
paper_writing_kit/06_SECTION_MAP.md (a tick-list for writing the paper). Run from anywhere."""
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TEX = os.path.join(ROOT, "paper", "main.tex")
OUT = os.path.join(ROOT, "paper_writing_kit", "06_SECTION_MAP.md")
GUIDE = {"Abstract": "§1", "Keywords": "§2", "Introduction": "§0, §3",
         "Literature Review and Related Work": "§4 + 04_LITERATURE_FACTS.md",
         "Proposed Methodology": "§5.1–5.6", "Experimental Setup and Implementation": "§5.7, §6",
         "Results and Comparative Analysis": "§7, §7b, §8 + 05_RESULTS_NUMBERS.md",
         "Discussion": "§7–8 + 05_RESULTS_NUMBERS.md", "Limitations and Future Work": "§9, §10",
         "Conclusion": "§3 (contributions), §7"}


def grab(s, i):
    d = 0
    for j in range(i, len(s)):
        if s[j] == "{":
            d += 1
        elif s[j] == "}":
            d -= 1
            if d == 0:
                return s[i + 1:j], j
    return s[i + 1:], len(s)


def tidy(s):
    s = " ".join(s.split())
    s = re.sub(r"\\(?:ref|eqref)\{([^}]+)\}", r"[\1]", s)
    s = re.sub(r"\\cite\{([^}]+)\}", r"[cite: \1]", s)
    for a, b in [("~", " "), ("\\%", "%"), ("\\,", " "), ("--", "–"), ("\\_", "_"), ("\\ ", " "),
                 ("{,}", ","), ("\\times", "×"), ("\\rightarrow", "→"), ("\\textbf", ""), ("\\emph", "")]:
        s = s.replace(a, b)
    return re.sub(r"\$([^$]*)\$", r"\1", s)


def main():
    t = open(TEX).read()
    t = t[t.index("\\title{"):]  # skip the preamble (macro definitions)
    pat = re.compile(r"\\(section|subsection)\*?\{|\\WRITE\{|\\begin\{abstract\}|\\begin\{IEEEkeywords\}|\\title\{")
    L, n, pos = [], 0, 0
    while (m := pat.search(t, pos)):
        tok = m.group(0)
        if tok.startswith("\\begin{"):
            sec = "Abstract" if "abstract" in tok else "Keywords"
            L += [f"## {sec}  (guide {GUIDE[sec]})", ""]
            if sec == "Keywords":
                kw, _ = re.search(r"\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}", t, re.S).groups()[0], 0
                L += [f"Already in main.tex: {tidy(kw)}", ""]
            pos = m.end()
            continue
        body, end = grab(t, m.end() - 1)
        pos = end + 1
        if tok.startswith("\\title"):
            L += [f"**Title (suggested):** {tidy(body)}", ""]
        elif tok.startswith("\\WRITE"):
            n += 1
            L += [f"- [ ] **Box {n}:** {tidy(body)}", ""]
        elif m.group(1) == "section":
            sec = tidy(body)
            L += [f"## {sec}" + (f"  (guide {GUIDE[sec]})" if sec in GUIDE else ""), ""]
        else:
            L += [f"### {tidy(body)}", ""]
    head = ["# Section map: every box you must write in `paper/main.tex`", "",
            "Each `\\WRITE{...}` box is a paragraph (or a few) you write in your own words. The note says "
            "what it must contain; keep every `\\ref` / `\\cite` it mentions (shown here as [label] and "
            "[cite: key]). \"Guide\" = sections of 01_WRITING_GUIDE.md.", "",
            f"**{n} boxes in total.** Tick them off as you write. When all are done, set `\\draftfalse` in "
            "main.tex: a forgotten box then stops the compile.", ""]
    open(OUT, "w").write("\n".join(head + L))
    print(n, "boxes ->", OUT)


if __name__ == "__main__":
    main()
