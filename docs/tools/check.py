"""Check navigation, links, images and anchors in the built documentation.

    npm run build && npm run check

Use the same ``BASE`` as the build. Check links to this repository against
tracked paths and Markdown headings. When the site URL is configured, also
check links from the README and CONTRIBUTING.md to the site. Skip external
network requests.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urljoin, urlsplit

ROOT = Path(__file__).resolve().parents[2]


class Page(HTMLParser):
    """Collect links, sidebar entries, anchors and the canonical URL of a page."""

    def __init__(self, text: str):
        super().__init__()
        self.urls, self.menu, self.anchors, self.address = [], [], set(), None
        self._in_menu = False
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        """Record link targets and distinguish sidebar links from content links."""
        values = dict(attrs)
        self.anchors.add(values.get("id"))
        if tag == "nav":
            self._in_menu = "sidebar" in (values.get("class") or "")
        if values.get("rel") == "canonical":
            self.address = values["href"]
        for url in (values.get("href"), values.get("src"), values.get("poster")):
            if url:
                self.urls.append(url)
                if self._in_menu:
                    self.menu.append(url)

    def handle_endtag(self, tag):
        """Stop collecting sidebar entries at the end of the navigation element."""
        if tag == "nav":
            self._in_menu = False


def headings(file: Path) -> set[str]:
    """Return GitHub-style anchors for the headings in a Markdown file."""
    lines = re.findall(r"^#+ (.+)$", file.read_text(encoding="utf-8"), re.MULTILINE)
    return {re.sub(r"[^\w\- ]", "", line.lower()).replace(" ", "-") for line in lines}


def check(dist: Path, base: str, root: Path, tracked: set[str]) -> tuple[str, list[str]]:
    """Check the site against its base path and tracked files. Return a summary and a list of problems."""
    repository = re.search(r"repository = '(.+?)'", (root / "docs/tools/pages.mjs").read_text(encoding="utf-8"))[1]
    pages = {base + file.relative_to(dist).as_posix().removesuffix("index.html"): Page(file.read_text(encoding="utf-8"))
             for file in sorted(dist.rglob("*.html"))}
    site = "{0.scheme}://{0.netloc}".format(urlsplit(pages[base].address or "http://localhost"))

    def problem(url: str) -> str | None:
        address, _, anchor = unquote(url).partition("#")
        file = re.fullmatch(rf"{re.escape(repository)}/(?:blob|tree)/[^/]+/(.+)", address)
        path = address.removeprefix(site)
        if file:
            if file[1].rstrip("/") not in tracked:
                return "is no file of the repository"
            anchors = headings(root / file[1]) if anchor else ()
        elif not address.startswith(f"{site}/"):
            return None  # another website
        elif path in pages:
            anchors = pages[path].anchors
        else:
            served = path.startswith(base) and (dist / path.removeprefix(base)).is_file()
            return None if served else "leads nowhere"
        return "names no heading of its page" if anchor and anchor not in anchors else None

    links = [(address, urljoin(site + address, url)) for address, page in pages.items() for url in page.urls]
    for name in ("README.md", "CONTRIBUTING.md"):
        text = re.sub(r"<!--.*?-->", "", (root / name).read_text(encoding="utf-8"), flags=re.DOTALL)
        links += [(name, urljoin(f"{repository}/blob/main/{name}", url))
                  for url in Page(text).urls + re.findall(r"\]\(([^)\s]+)\)", text)]
    menu = {urljoin(base, url) for url in pages[base].menu}
    found = [f"{address} is not in the menu" for address in pages if address not in menu | {f"{base}404.html"}]
    found += [f"{at}: {url} {problem(url)}" for at, url in dict.fromkeys(links) if problem(url)]
    return f"{len(pages)} pages and {len(links):,} links and images", found


if __name__ == "__main__":
    files = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\0")
    tracked = {*files, *(folder.as_posix() for file in files for folder in Path(file).parents)}
    checked, found = check(ROOT / "docs/dist", os.environ.get("BASE", "").rstrip("/") + "/", ROOT, tracked)
    print(*found, f"{len(found)} problems in {checked}", sep="\n")
    sys.exit(bool(found))
