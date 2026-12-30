"""Screen the 2026 public conference schedules and journal indexes by title.

Usage: python catalog.py SNAPSHOT_DIR OUT_DIR [--fetch]. Never fetch article PDFs.
"""

import argparse
from collections import Counter
from hashlib import sha256
import html
import json
from pathlib import Path
import re
import unicodedata
from urllib.request import urlopen
from urllib.parse import urljoin

FEEDS = {
    v: f"https://{v}.cc/static/virtual/data/{v}-2026-orals-posters.json"
    for v in ("neurips", "icml", "iclr")
}
FEEDS.update(jmlr="https://jmlr.org/papers/v27/", tmlr="https://jmlr.org/tmlr/papers/")
TAGS = {
    "testing": r"\b(sequential (testing|tests?|inference|audit\w*|decision\w*|evaluation)|confidence sequences?|anytime valid|finite populations?|sampling without replacement|optional stopping|optimal stopping|sequential hypothesis|hypothesis testing|e processes?)\b",
    "monitoring": r"\b(early stopping|validation costs?|training (monitoring|dynamics|efficiency|acceleration)|training time|time to (accuracy|quality)|(?:fast\w*|efficient|accelerat\w*) training|learning curves?|checkpoint selection)\b",
    "evaluation": r"\b((?:accurate|adaptive|efficient|cheap|budgeted|sequential|cost effective|low cost|economical|reliable|scalable|fast|faster) (?:[a-z]+ ){0,2}(?:evaluation|benchmarking)|evaluation (?:efficiency|budget|costs?|at scale)|benchmark (?:compression|subsets?|subsampling)|active testing|adaptive data analysis)\b",
}


def clean(title):
    return " ".join(html.unescape(re.sub("<[^>]*>", "", title)).split())


def titles(venue, data):
    if venue in ("iclr", "icml", "neurips"):
        for r in json.loads(data)["results"]:
            if (r["sourceurl"] or "").endswith(
                ("/Conference", "/Evaluations_and_Datasets_Track")
            ) and (r["decision"] or "").lower().startswith("accept"):
                yield r["name"], urljoin(FEEDS[venue], r["virtualsite_url"])
    elif venue == "jmlr":
        for title, link in re.findall(
            r"<dt>(.*?)</dt>.*?<a href=['\"]([^'\"]+\.html)['\"]>abs</a>", data, re.S
        ):
            yield clean(title), urljoin(FEEDS[venue], link)
    else:
        for key, title in re.findall(
            r'openreview.net/pdf\?id=([^"]+)"><b>([^\n]+?)</b></a></h4>\s*<p><i>[^\n]+?</i>, \w+ 2026',
            data,
        ):
            yield clean(title), "https://openreview.net/forum?id=" + key


def screen(snapshot, out, fetch=False):
    snapshot.mkdir(exist_ok=True, parents=True)
    out.mkdir(exist_ok=True, parents=True)
    index = {}
    candidates = []
    for venue, url in FEEDS.items():
        path = snapshot / (
            "check-"
            + venue
            + (".cc" if venue in ("icml", "iclr", "neurips") else ".org" if venue == "jmlr" else "")
        )
        if fetch:
            with urlopen(url, timeout=60) as f, path.open("xb") as dest:
                dest.write(f.read())
        raw = path.read_bytes()
        rows = list(titles(venue, raw.decode()))
        if not rows:
            raise ValueError(f"Check the current feed for {venue}")
        hits = Counter()
        seen = set()
        for title, link in rows:
            key = " ".join(unicodedata.normalize("NFKC", title).casefold().split())
            if key in seen:
                continue
            seen.add(key)
            simplified = re.sub(r"[\W_]+", " ", key)
            labels = [tag for tag, pattern in TAGS.items() if re.search(pattern, simplified)]
            if labels:
                hits.update([*labels, "union"])
                candidates.append((venue, ",".join(labels), link, key))
        index[venue] = dict(
            source=url,
            sha256=sha256(raw).hexdigest(),
            records=len(rows),
            unique_titles=len(seen),
            matches=dict(hits),
        )
    (out / "catalog.json").write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")
    # Persist links and classifications only. Title text belongs to the upstream catalogs.
    with (out / "shortlist.tsv").open("w") as f:
        print("venue\ttags\turl", file=f)
        for name, tags, link, title in sorted(candidates):
            print(name, tags, link, sep="\t", file=f)
            print(name, tags, link, title, sep="\t")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("snapshot", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--fetch", action="store_true")
    args = p.parse_args()
    screen(args.snapshot, args.out, args.fetch)
