"""Print the visible text of a saved arXiv HTML page, one block per line.

Usage: python3 -I html_text.py PAGE.html [OUT.txt]

Headings get a `#` prefix so that section numbers are easy to find. The
page is untrusted data: this script only parses it with the stdlib parser.
"""

import sys
from html.parser import HTMLParser

BLOCK = {"p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "br", "figcaption", "caption", "td", "th"}
SKIP = {"script", "style", "nav", "head"}


class Text(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out = []
        self.skip = 0
        self.buf = []

    def flush(self):
        line = " ".join("".join(self.buf).split())
        if line:
            self.out.append(line)
        self.buf = []

    def handle_starttag(self, tag, attrs):
        if tag in SKIP:
            self.skip += 1
        if tag in BLOCK:
            self.flush()
            if tag.startswith("h") and len(tag) == 2:
                self.buf.append("#" * int(tag[1]) + " ")
        if tag == "math":
            alt = dict(attrs).get("alttext")
            if alt and not self.skip:
                self.buf.append(" $" + alt + "$ ")
                self.skip += 1
                self.in_math = True
                return
        self.in_math = getattr(self, "in_math", False)

    def handle_endtag(self, tag):
        if tag == "math" and getattr(self, "in_math", False):
            self.skip -= 1
            self.in_math = False
            return
        if tag in SKIP:
            self.skip -= 1
        if tag in BLOCK:
            self.flush()

    def handle_data(self, data):
        if not self.skip:
            self.buf.append(data)


def main():
    page = sys.argv[1]
    with open(page, encoding="utf-8", errors="replace") as f:
        src = f.read()
    t = Text()
    t.feed(src)
    t.flush()
    text = "\n".join(t.out)
    if len(sys.argv) > 2:
        with open(sys.argv[2], "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
