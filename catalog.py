"""BookBuddy catalogue: every book on books.toscrape.com as structured data.

Week 2 Day 9. Builds on scraper.py (Day 7): instead of clean TEXT for one page,
we collect clean RECORDS for all 1,000 books, with their category.

    scrape_catalog()          crawl the 50 category pages -> list of book dicts (about 1 minute)
    load_catalog()            load data/books.json, scraping it first if it doesn't exist
    keyword_search(q, books)  a first, very simple retrieval: books whose title/category share words with q

Each book: {"title", "price" (float, £), "rating" (1-5), "in_stock" (bool), "category", "url"}
"""

import json
import re
from pathlib import Path
from urllib.parse import urljoin

from bookbuddy import scraper

DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "books.json"


def parse_listing(url, soup):
    """All books on one listing page as dicts (no category yet)."""
    books = []
    for art in soup.select("article.product_pod"):
        a = art.select_one("h3 a")
        link = urljoin(url, a["href"])
        scraper.KNOWN_URLS.add(link)
        books.append({
            "title": a["title"],
            "price": float(art.select_one("p.price_color").get_text(strip=True).lstrip("£Â")),
            "rating": scraper.stars(art.select_one("p.star-rating")),
            "in_stock": "In stock" in art.select_one("p.instock.availability").get_text(),
            "url": link,
        })
    return books


def category_links():
    """{category name: first page URL} for the 50 categories in the sidebar."""
    home = scraper.get_soup(scraper.BASE_URL)
    return {a.get_text(strip=True): urljoin(scraper.BASE_URL, a["href"])
            for a in home.select("div.side_categories ul li ul li a")}


def scrape_catalog(verbose=True):
    """Crawl every category, following 'next' pages. About 75 polite requests."""
    books = []
    for category, url in category_links().items():
        while url:
            soup = scraper.get_soup(url)
            for book in parse_listing(url, soup):
                book["category"] = category
                books.append(book)
            nxt = soup.select_one("li.next a")
            url = urljoin(url, nxt["href"]) if nxt else None
        if verbose:
            print(f"  {category:<22} total so far: {len(books)}")
    return books


def load_catalog(refresh=False):
    """Load the saved catalogue; scrape and save it first if it's missing (or refresh=True)."""
    if refresh or not DATA_FILE.exists():
        print("Scraping the catalogue (about a minute)...")
        books = scrape_catalog()
        DATA_FILE.parent.mkdir(exist_ok=True)
        DATA_FILE.write_text(json.dumps(books, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"Saved {len(books)} books to {DATA_FILE}")
    books = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    scraper.KNOWN_URLS.update(b["url"] for b in books)
    return books


STOPWORDS = set("a an the and or of to for in on with my me i you your is are be it this that some any "
                "book books recommend want need like looking find show give please about something good "
                "great best read reading under over than more less can could would what which who".split())


def words(text):
    return {w for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 2 and w not in STOPWORDS}


def keyword_search(query, books, limit=8):
    """First look at retrieval: score each book by how many query words appear in its
    title or category (a category match counts double). Highest scores first; ties → better rated."""
    q = words(query)
    if not q:
        return []
    scored = []
    for b in books:
        score = 2 * len(q & words(b["category"])) + len(q & words(b["title"]))
        if score:
            scored.append((score, b["rating"], b))
    scored.sort(key=lambda s: (s[0], s[1]), reverse=True)
    return [b for _, _, b in scored[:limit]]


def book_line(b):
    """One book as a compact line for a prompt."""
    stock = "in stock" if b["in_stock"] else "out of stock"
    return f"- {b['title']} | £{b['price']:.2f} | {b['rating']}/5 stars | {b['category']} | {stock} | {b['url']}"


if __name__ == "__main__":
    books = load_catalog()
    print(len(books), "books,", len({b["category"] for b in books}), "categories")
    for b in keyword_search("a mystery for my dad", books, 3):
        print(book_line(b))
