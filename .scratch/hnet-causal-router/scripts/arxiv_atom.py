"""Print id, title and the first part of the abstract of each entry in a saved arXiv API Atom file.

Usage: python3 -I arxiv_atom.py FEED.xml [CHARS]

The feed is untrusted data: this script only parses it with the stdlib XML parser.
"""

import sys
import xml.etree.ElementTree as ET

NS = {"a": "http://www.w3.org/2005/Atom"}


def main():
    chars = int(sys.argv[2]) if len(sys.argv) > 2 else 900
    root = ET.parse(sys.argv[1]).getroot()
    for e in root.findall("a:entry", NS):
        eid = e.findtext("a:id", default="", namespaces=NS).rsplit("/", 1)[-1]
        title = " ".join(e.findtext("a:title", default="", namespaces=NS).split())
        pub = e.findtext("a:published", default="", namespaces=NS)[:10]
        summ = " ".join(e.findtext("a:summary", default="", namespaces=NS).split())
        print(f"== {eid} ({pub}) {title}\n{summ[:chars]}\n")


if __name__ == "__main__":
    main()
