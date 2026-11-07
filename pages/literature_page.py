import time
import tomllib
from collections import Counter
from pathlib import Path
from urllib.parse import quote

from page import PAGES, link_bar, text, write_page

PAPERS_FILE = Path.home() / "literature" / "papers.toml"
PAGE_FILE = PAGES / "literature.html"
PDF_FOLDER_FROM_PAGE = "../literature"
READ_CHIPS = {
    "full": ("done", "read in full"),
    "partly": ("partly", "read in part"),
    "not read": ("later", "not read"),
}
FACTS = (
    ("goes_in", "What goes in"),
    ("trick", "The trick"),
    ("cost", "The cost"),
    ("breaks", "Where it breaks"),
    ("viode", "On VIODE"),
)


def read_chip(paper):
    kind, words = READ_CHIPS[paper["read"]]
    return f'<span class="chip {kind}">{words}</span>'


def paper_tag(paper):
    return f'<a class="tag" href="#{text(paper["key"])}">{text(paper["name"])}</a>'


def code_cell(paper):
    if paper.get("code_link"):
        return f'<a href="{text(paper["code_link"])}">{text(paper["code"])}</a>'
    return text(paper["code"])


def in_family_order(papers, families):
    position = {family["key"]: index for index, family in enumerate(families)}
    return sorted(papers, key=lambda paper: (position[paper["family"]], -paper["year"], paper["name"]))


def matrix_table(papers, families):
    label = {family["key"]: family["short"] for family in families}
    rows = "".join(
        f'<tr><th><a href="#{text(paper["key"])}">{text(paper["name"])}</a></th>'
        f'<td class="num">{paper["year"]}</td>'
        f'<td><span class="tag">{text(label[paper["family"]])}</span></td>'
        f'<td class="wide">{text(paper["sensors"])}</td>'
        f"<td>{text(paper['gpu'])}</td>"
        f"<td>{code_cell(paper)}</td>"
        f"<td>{read_chip(paper)}</td></tr>"
        for paper in in_family_order(papers, families)
    )
    return (
        '<div class="scroll"><table class="matrix"><thead><tr><th>Paper</th><th class="num">Year</th>'
        "<th>Family</th><th>Sensors</th><th>Needs a GPU</th><th>Code public</th><th>Read</th></tr></thead>"
        f"<tbody>{rows}</tbody></table></div>"
    )


def carried_lessons(lessons, papers):
    by_key = {paper["key"]: paper for paper in papers}
    items = "".join(
        f"<li><b>{text(lesson['title'])}</b><span>{text(lesson['detail'])}</span>"
        f'<div class="from">{"".join(paper_tag(by_key[key]) for key in lesson["sources"])}</div></li>'
        for lesson in lessons
    )
    return f'<ol class="items">{items}</ol>'


def paper_links(paper):
    links = [
        f'<a href="{PDF_FOLDER_FROM_PAGE}/{quote(paper["pdf"])}">PDF on disk</a>',
        f'<a href="{text(paper["link"])}">Paper online</a>',
    ]
    if paper.get("code_link"):
        links.append(f'<a href="{text(paper["code_link"])}">Code</a>')
    else:
        links.append(f"<span>Code: {text(paper['code'].lower())}</span>")
    return f'<div class="links">{"".join(links)}</div>'


def paper_block(paper):
    facts = "".join(f"<dt>{label}</dt><dd>{text(paper[field])}</dd>" for field, label in FACTS if paper.get(field))
    lessons = "".join(f"<li><span>{text(lesson)}</span></li>" for lesson in paper["lessons"])
    return (
        f'<article class="paper" id="{text(paper["key"])}">'
        f"<h4>{text(paper['name'])}</h4>"
        f'<p class="full">{text(paper["title"])}</p>'
        f'<div class="meta"><span>{text(paper["authors"])}</span><span class="tag">{text(paper["venue"])}</span>'
        f"{read_chip(paper)}</div>"
        f'<p class="note">{text(paper["read_note"])}</p>'
        f'<dl class="facts">{facts}</dl>'
        f'<p class="label">Lessons for us</p><ul class="lessons">{lessons}</ul>'
        f"{paper_links(paper)}</article>"
    )


def papers_by_family(papers, families):
    groups = []
    for family in families:
        members = [paper for paper in in_family_order(papers, families) if paper["family"] == family["key"]]
        if members:
            groups.append(
                f'<h3 class="family">{text(family["label"])}<small>{text(family["note"])}</small></h3>'
                + "".join(paper_block(paper) for paper in members)
            )
    return "".join(groups)


def leads_list(leads):
    items = "".join(
        f"<li><b>{text(lead['name'])}</b><span>{text(lead['why'])}</span>"
        f"<small>{text(lead['cite'])}</small><small>{text(lead['state'])}</small></li>"
        for lead in leads
    )
    return f'<ol class="items">{items}</ol>'


def counts_line(papers, leads):
    read = Counter(paper["read"] for paper in papers)
    return (
        f"{len(papers)} papers on file. {read['full']} read in full, {read['partly']} read in part. "
        f"{len(leads)} more are leads, not read yet."
    )


def sources():
    return (
        f"<p>Built {time.strftime('%Y-%m-%d %H:%M', time.gmtime())} UTC from "
        "<code>literature/papers.toml</code>. Every entry is written from the paper's own PDF.</p>"
        "<p>Rebuild after an edit: <code>scripts/session.sh page literature</code>.</p>"
    )


def page_body(notes):
    papers, families, leads = notes["papers"], notes["families"], notes["leads"]
    return f"""<header class="top">
{link_bar(PAGE_FILE)}
<p class="eyebrow">{text(notes["title"])}</p>
<h1>{text(notes["heading"])}</h1>
<p class="lede">{text(notes["lede"])}</p>
<p class="stamp">{text(counts_line(papers, leads))} {text(notes["note"])}</p>
</header>
<section class="piece">
<h2>The field at a glance</h2>
<p class="note">One row per paper. A paper's name jumps to its notes below.</p>
{matrix_table(papers, families)}
</section>
<section class="piece">
<h2>Lessons we carry</h2>
<p class="note">What more than one paper agrees on. These shape our own method. The tags name the papers behind each lesson.</p>
{carried_lessons(notes["lessons"], papers)}
</section>
<section class="piece">
<h2>Paper by paper</h2>
<p class="note">The same questions for every paper, then what we take from it.</p>
{papers_by_family(papers, families)}
</section>
<section class="piece">
<h2>Not read yet</h2>
<p class="note">Papers named by the ones above. A lead is not a source until its PDF is opened.</p>
{leads_list(leads)}
</section>
<footer class="sources">
{sources()}
</footer>
"""


if __name__ == "__main__":
    notes = tomllib.loads(PAPERS_FILE.read_text())
    write_page(PAGE_FILE, f"{notes['title']} Literature", page_body(notes))
