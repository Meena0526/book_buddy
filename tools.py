"""BookBuddy tools: functions the model may ask us to run, and the agent loop that runs them.



The model NEVER runs code. It replies "please call search_books with these arguments";
OUR code runs the function and sends the result back; the model then writes the answer.

Tools (one per common use case):
    list_categories()      look up reference data
    search_books(...)      query our own data with filters
    get_book_details(t)    fetch live information from the web
    compare_books(ts)      compute something exactly (no mental arithmetic by the model)
    add_to_wishlist(t)     take an ACTION with a side effect (writes data/wishlist.json)

    TOOLS                  the JSON schemas we send to the model
    agent_steps(...)       generator: runs the tool loop, yields each step (used by the UI)
    run_agent(...)         runs the loop and returns the final answer (used in the notebook)
"""

import json
from datetime import datetime

from bookbuddy.llm import completion

from bookbuddy import catalog, scraper
from bookbuddy.config import format_cost

WISHLIST_FILE = catalog.DATA_FILE.parent / "wishlist.json"
_books = None


def books():
    global _books
    if _books is None:
        _books = catalog.load_catalog()
    return _books


def _public(b):
    return {k: b[k] for k in ("title", "price", "rating", "category", "in_stock", "url")}


def find_book(title):
    """Exact title match first, then 'contains' (case-insensitive)."""
    t = title.strip().lower()
    exact = [b for b in books() if b["title"].lower() == t]
    if exact:
        return exact[0]
    partial = [b for b in books() if t in b["title"].lower()]
    return partial[0] if partial else None


# ---------- the tools ----------

def list_categories():
    """All category names with how many books each has."""
    counts = {}
    for b in books():
        counts[b["category"]] = counts.get(b["category"], 0) + 1
    return counts


def search_books(query="", category="", max_price=None, min_rating=None, in_stock_only=True, limit=5):
    """Filter the catalogue, then rank by keyword match (if a query is given) or by rating and price."""
    found = books()
    if category:
        found = [b for b in found if b["category"].lower() == category.lower()]
    if max_price is not None:
        found = [b for b in found if b["price"] <= max_price]
    if min_rating is not None:
        found = [b for b in found if b["rating"] >= min_rating]
    if in_stock_only:
        found = [b for b in found if b["in_stock"]]
    if query:
        found = catalog.keyword_search(query, found, limit=limit)
    else:
        found = sorted(found, key=lambda b: (-b["rating"], b["price"]))[:limit]
    return [_public(b) for b in found]


def get_book_details(title):
    """Fetch the book's own page LIVE: description, exact stock count, UPC."""
    b = find_book(title)
    if not b:
        return {"error": f"No book titled '{title}' in the store."}
    return {"details": scraper.describe_book(b["url"], scraper.get_soup(b["url"]))}


def compare_books(titles):
    """Side-by-side facts for several books, plus the cheapest and the best rated."""
    rows, missing = [], []
    for t in titles:
        b = find_book(t)
        (rows.append(_public(b)) if b else missing.append(t))
    if not rows:
        return {"error": "None of those titles are in the store.", "missing": missing}
    return {"books": rows,
            "cheapest": min(rows, key=lambda r: r["price"])["title"],
            "best_rated": max(rows, key=lambda r: r["rating"])["title"],
            "price_difference_gbp": round(max(r["price"] for r in rows) - min(r["price"] for r in rows), 2),
            "missing": missing}


def add_to_wishlist(title):
    """ACTION: save a book to the customer's wishlist (data/wishlist.json)."""
    b = find_book(title)
    if not b:
        return {"error": f"No book titled '{title}' in the store."}
    wishlist = json.loads(WISHLIST_FILE.read_text(encoding="utf-8")) if WISHLIST_FILE.exists() else []
    if any(w["title"] == b["title"] for w in wishlist):
        return {"status": "already on the wishlist", "title": b["title"], "wishlist_size": len(wishlist)}
    wishlist.append({**_public(b), "added": datetime.now().isoformat(timespec="seconds")})
    WISHLIST_FILE.write_text(json.dumps(wishlist, indent=1, ensure_ascii=False), encoding="utf-8")
    return {"status": "added", "title": b["title"], "wishlist_size": len(wishlist)}


TOOL_FUNCTIONS = {f.__name__: f for f in
                  (list_categories, search_books, get_book_details, compare_books, add_to_wishlist)}

# ---------- the schemas the model sees ----------

def _tool(name, description, properties=None, required=()):
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties or {}, "required": list(required),
                       "additionalProperties": False}}}

TOOLS = [
    _tool("list_categories", "List every book category in the store with its number of books. "
          "Use it to map words like 'detective' or 'cooking' to a real category name."),
    _tool("search_books", "Search the store's catalogue. Combine a free-text query with filters. "
          "Returns up to `limit` books with title, price (GBP), rating (1-5), category, stock and URL.", {
        "query": {"type": "string", "description": "Words to match in titles or categories, e.g. 'cooking' or 'travel'"},
        "category": {"type": "string", "description": "Exact category name from list_categories, e.g. 'Mystery'"},
        "max_price": {"type": "number", "description": "Highest price in GBP"},
        "min_rating": {"type": "integer", "description": "Lowest star rating, 1-5"},
        "in_stock_only": {"type": "boolean", "description": "Only books in stock (default true)"},
        "limit": {"type": "integer", "description": "How many books to return (default 5)"}}),
    _tool("get_book_details", "Fetch a book's live page: its description, exact stock count and product details.", {
        "title": {"type": "string", "description": "The book's exact title"}}, ["title"]),
    _tool("compare_books", "Compare two or more books: prices, ratings, the cheapest and the best rated.", {
        "titles": {"type": "array", "items": {"type": "string"}, "description": "Exact book titles"}}, ["titles"]),
    _tool("add_to_wishlist", "Add a book to the customer's wishlist. Only when the customer asks for it.", {
        "title": {"type": "string", "description": "The book's exact title"}}, ["title"]),
]

# ---------- running tools ----------

def run_tool(name, arguments_json):
    """Run one tool call. Arguments arrive as a JSON STRING written by the model."""
    args = {}
    try:
        args = json.loads(arguments_json or "{}")
        result = TOOL_FUNCTIONS[name](**args)
    except Exception as e:                       # a bad call becomes a message the model can read
        result = {"error": f"{type(e).__name__}: {e}"}
    return args if isinstance(args, dict) else {}, json.dumps(result, ensure_ascii=False)


def assistant_message(msg):
    """The model's tool-calling message as a plain dict, so we can append it to `messages`."""
    return {"role": "assistant", "content": msg.content or "",
            "tool_calls": [{"id": tc.id, "type": "function",
                            "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                           for tc in msg.tool_calls]}


def agent_steps(messages, model="openai/gpt-6-luna", max_steps=6):
    """The agent loop. Yields ("tool", name, args, result) for each tool call,
    then ("answer", text, cost_summary). `messages` is extended in place."""
    total_in = total_out = 0
    for step in range(1, max_steps + 1):
        response = completion(model=model, messages=messages, tools=TOOLS,
                              reasoning_effort="none")        # GPT-6 + tools on Chat Completions needs this
        u = response.usage
        total_in, total_out = total_in + u.prompt_tokens, total_out + u.completion_tokens
        print(f"[step {step}] {format_cost(model, u.prompt_tokens, u.completion_tokens)}")
        msg = response.choices[0].message
        if not msg.tool_calls:                                # no more tools wanted: this is the answer
            summary = f"{step} model call(s), {format_cost(model, total_in, total_out)}"
            print(f"[total] {summary}")
            yield ("answer", msg.content, summary)
            return
        messages.append(assistant_message(msg))
        for tc in msg.tool_calls:
            args, result = run_tool(tc.function.name, tc.function.arguments)
            print(f"  [tool] {tc.function.name}({args}) -> {len(result)} chars")
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})
            yield ("tool", tc.function.name, args, result)
    yield ("answer", "Sorry, I couldn't finish that within my step limit. Could you narrow it down?",
           f"stopped after {max_steps} steps")


def run_agent(messages, model="openai/gpt-6-luna", max_steps=6):
    """Run the loop to the end and return the final answer text."""
    for event in agent_steps(messages, model, max_steps):
        if event[0] == "answer":
            return event[1]
