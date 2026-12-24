"""BookBuddy citation check: did the model invent any links?

A link counts as verified if it is a URL we have actually seen (scraper.KNOWN_URLS,
which load_catalog() fills with all 1,000 book URLs) or the store's homepage.
"""

import re

from bookbuddy import scraper

LINK = re.compile(r"\]\((https?://[^)\s]+)\)")


def check_citations(markdown_text, known_urls=None, verbose=True):
    """Return the set of cited URLs that are NOT real. Empty set = every link is verified."""
    known = scraper.KNOWN_URLS if known_urls is None else known_urls
    cited = set(LINK.findall(markdown_text))
    real = {u for u in cited if u in known or u.rstrip("/") + "/" == scraper.BASE_URL}
    fake = cited - real
    if verbose:
        print(f"Links: {len(cited)} | verified: {len(real)} | not in the store: {len(fake)}")
        for u in sorted(fake):
            print("  ❌", u)
    return fake
