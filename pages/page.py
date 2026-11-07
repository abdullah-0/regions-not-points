import html
from pathlib import Path

PAGES = Path(__file__).parent
STYLE_FILE = PAGES / "page.css"
FONTS = (
    "https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,600;12..96,700"
    "&family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&display=swap"
)
SIBLING_PAGES = (("Status", "status.html"), ("Literature", "literature.html"))
CURRENT_PAGE = ' aria-current="page"'


def text(value):
    return html.escape(str(value))


def link_bar(page_file):
    links = "".join(
        f'<a href="{file_name}"{CURRENT_PAGE if file_name == page_file.name else ""}>{text(label)}</a>'
        for label, file_name in SIBLING_PAGES
    )
    return f'<nav class="pages" aria-label="Pages">{links}</nav>'


def document(title, body):
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{text(title)}</title>
<link rel="stylesheet" href="{FONTS}">
<style>
{STYLE_FILE.read_text()}</style>
</head>
<body>
<div class="page">
{body}</div>
</body>
</html>
"""


def write_page(page_file, title, body):
    page_file.write_text(document(title, body))
    print(f"Wrote {page_file}")
