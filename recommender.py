"""
recommender.py  --  adapted for electronics_product.csv (real Amazon data)
Auto-categorises products by parsing product names.
"""
import pandas as pd
import numpy as np
import re

print("Loading data...")
raw_df = pd.read_csv("data/electronics_product.csv")

# -- Clean & normalise columns ------------------------------------------------
# Generate a stable product_id from the index
raw_df["product_id"] = raw_df.iloc[:, 0].apply(lambda x: f"P{int(x):06d}")

raw_df["name"] = raw_df["name"].fillna("Unknown Product").astype(str)

# Image
raw_df["image_url"] = raw_df["image"].fillna("").astype(str)

# Parse price strings like "Rs.10,999" -> float
def parse_price(val):
    if pd.isna(val) or str(val).strip() in ("", "nan"):
        return 0.0
    s = re.sub(r'[^\d.]', '', str(val))
    try:
        return float(s) if s else 0.0
    except ValueError:
        return 0.0

raw_df["discount_price_num"] = raw_df["discount_price"].apply(parse_price)
raw_df["actual_price_num"] = raw_df["actual_price"].apply(parse_price)
raw_df["price"] = raw_df["discount_price_num"].where(raw_df["discount_price_num"] > 0, raw_df["actual_price_num"])

# Rating (already a float like 4.3)
raw_df["avg_rating"] = pd.to_numeric(raw_df["ratings"], errors="coerce").fillna(0.0)

# Number of ratings - parse strings like "113,956"
def parse_count(val):
    if pd.isna(val) or str(val).strip() in ("", "nan"):
        return 0
    s = str(val).replace(",", "").strip()
    try:
        return int(float(s))
    except ValueError:
        return 0

raw_df["rating_count"] = raw_df["no_of_ratings"].apply(parse_count)

# -- Auto-categorise by product name ------------------------------------------
CATEGORY_RULES = [
    # Order matters - more specific patterns first
    ("Smartphones", [
        r'\b(?:5g|4g|lte)\b.*\b(?:ram|storage|gb)\b',
        r'\b(?:ram|storage)\b.*\b(?:5g|4g)\b',
        r'\bgalaxy [a-z]\d',
        r'\bredmi \d', r'\bredmi [a-z]\d',
        r'\brealme \w+\b.*\bram\b',
        r'\b(?:oneplus|oppo|vivo|iqoo|poco|nokia|motorola)\b.*\b(?:ram|storage|gb|5g)\b',
        r'\b(?:iphone|galaxy m|galaxy s|galaxy a|narzo|nord ce|nord \d)\b',
        r'\b(?:smartphone|mobile phone)\b',
    ]),
    ("Smartwatches", [
        r'\bsmart\s*watch\b', r'\bsmartwatch\b',
        r'\bwatch\b.*\b(?:bluetooth calling|sports mode|spo2|heart rate)\b',
        r'\b(?:fire-boltt|noise pulse|noise colorfit|hammer ace|wristio)\b.*\bwatch\b',
    ]),
    ("Laptops", [
        r'\blaptop\b', r'\bnotebook\b', r'\bchromebook\b',
        r'\b(?:macbook|thinkpad|ideapad|vivobook|inspiron|pavilion)\b',
    ]),
    ("Tablets", [
        r'\btablet\b', r'\bipad\b', r'\bfire\s*hd\b', r'\bgalaxy tab\b',
    ]),
    ("Earbuds & TWS", [
        r'\bearbuds?\b', r'\btrue wireless\b', r'\btws\b',
        r'\bairdopes\b', r'\bairpods\b', r'\bbuds\b(?!.*(trimmer|shaver))',
    ]),
    ("Headphones & Earphones", [
        r'\bheadphone\b', r'\bearphone\b', r'\bheadset\b',
        r'\bin[- ]ear\b.*\bwired\b', r'\bwired\b.*\bin[- ]ear\b',
        r'\bon[- ]ear\b', r'\bover[- ]ear\b',
        r'\bneckband\b',
        r'\bbassheads?\b', r'\brockerz\b(?!.*speaker)',
    ]),
    ("Speakers", [
        r'\bspeaker\b', r'\bsoundbar\b', r'\bsubwoofer\b',
        r'\bbluetooth.*portable.*audio\b',
    ]),
    ("Televisions", [
        r'\b(?:tv|television)\b', r'\bsmart\s*tv\b',
        r'\b(?:led|oled|qled)\b.*\b(?:inch|cm)\b',
        r'\bfire\s*tv\s*stick\b',
    ]),
    ("Cameras & Photography", [
        r'\bcamera\b', r'\bwebcam\b', r'\bcctv\b',
        r'\b(?:dslr|mirrorless|action cam)\b',
        r'\btripod\b', r'\bselfie\s*stick\b',
        r'\bring\s*light\b', r'\blavalier\b', r'\bmicrophone\b',
        r'\binstax\b',
    ]),
    ("Storage & Memory", [
        r'\b(?:pen\s*drive|flash\s*drive|usb\s*drive)\b',
        r'\b(?:memory\s*card|microsd|sdxc|sdhc)\b',
        r'\b(?:ssd|hard\s*drive|hdd)\b',
        r'\bexternal\s*hard\b',
    ]),
    ("Power Banks", [
        r'\bpower\s*bank\b', r'\b\d+mah\b.*\b(?:lithium|portable|charging)\b',
    ]),
    ("Cables & Chargers", [
        r'\bcharger\b', r'\badapter\b(?!.*(?:otg))',
        r'\bcable\b', r'\busb\b.*\b(?:type[- ]?c|lightning|micro)\b',
        r'\bpower\s*strip\b', r'\bextension\s*board\b',
        r'\b(?:charging|data)\s*cable\b',
    ]),
    ("Computer Accessories", [
        r'\bmouse\b(?!.*pad)', r'\bkeyboard\b',
        r'\bmonitor\b', r'\bprinter\b',
        r'\blaptop\s*stand\b', r'\bcooling\s*pad\b',
        r'\bmouse\s*pad\b', r'\bmousepad\b',
        r'\botg\b',
    ]),
    ("Home & Office", [
        r'\bwall\s*clock\b', r'\bwriting\s*pad\b', r'\btabletop\b',
        r'\bpaper\b.*\b(?:a4|gsm|ream)\b',
        r'\bpen\b.*\bpack\b', r'\bcopier\b',
        r'\bbatter(?:y|ies)\b',
        r'\bcable\s*protector\b', r'\bspiral\b.*\bprotect\b',
        r'\bcleaning\b.*\bkit\b',
        r'\bink\s*cartridge\b',
        r'\bacrylic\s*colour\b', r'\bpaint\b',
        r'\btape\b',
    ]),
    ("Smart Home & Networking", [
        r'\balexa\b', r'\becho\s*dot\b', r'\bsmart\s*home\b',
        r'\bwi-?fi\s*router\b', r'\brouter\b',
        r'\bsecurity\s*camera\b', r'\bhome\s*security\b',
        r'\bmini\s*ups\b',
    ]),
    ("Grooming & Personal Care", [
        r'\btrimmer\b', r'\bshaver\b', r'\bgrooming\b',
        r'\bbeard\b',
    ]),
]

def categorise(name):
    name_lower = str(name).lower()
    for cat_name, patterns in CATEGORY_RULES:
        for pat in patterns:
            if re.search(pat, name_lower):
                return cat_name
    return "Other Electronics"

raw_df["category"] = raw_df["name"].apply(categorise)

# Extract brand from product name
def extract_brand(name):
    known = [
        "Samsung", "Apple", "OnePlus", "Xiaomi", "Redmi", "Realme", "realme",
        "Oppo", "Vivo", "Motorola", "Nokia", "iQOO", "OPPO",
        "boAt", "boat", "JBL", "Sony", "Bose", "Noise", "pTron",
        "Fire-Boltt", "Hammer", "ZEBRONICS", "Portronics",
        "HP", "Dell", "Lenovo", "ASUS", "Acer", "MSI", "MI", "Mi",
        "Canon", "Nikon", "Fujifilm", "SanDisk", "Logitech",
        "Duracell", "Ambrane", "STRIFF", "TAGG", "GIZGA", "Syska",
        "Havells", "Sounce", "Wayona", "LAPSTER", "Lapster",
        "Classmate", "Panasonic", "Crucial", "Tygot", "WeCool",
        "Echo", "Amazon", "Oakter", "CP PLUS", "Storio", "Syvo",
        "GM", "Ajanta", "ELV", "PIDILITE", "Gizga", "Scotch",
        "Agaro", "WRISTIO", "Boult", "OneAssist",
        "Fire TV", "Oppo", "POCO", "Poco",
    ]
    name_str = str(name)
    for b in known:
        if name_str.lower().startswith(b.lower()):
            return b
    parts = name_str.split()
    return parts[0] if parts else "Unknown"

raw_df["brand"] = raw_df["name"].apply(extract_brand)

# Description (generate from available data)
raw_df["description"] = raw_df.apply(
    lambda r: f"{r['brand']} {r['category']}. "
              f"Rated {r['avg_rating']}/5 by {r['rating_count']:,} users."
              + (f" Original price: {r['actual_price']}" if pd.notna(r['actual_price']) and str(r['actual_price']).strip() not in ('', 'nan') else ''),
    axis=1
)

# Build final products dataframe
products_df = raw_df[["product_id", "name", "category", "price",
                       "description", "image_url", "brand", "avg_rating",
                       "rating_count", "discount_price", "actual_price"]].copy()

# Drop rows with no name
products_df = products_df[products_df["name"] != "Unknown Product"].reset_index(drop=True)

# Pre-build lowercase columns for faster searching
products_df["_name_lower"] = products_df["name"].str.lower()
products_df["_brand_lower"] = products_df["brand"].str.lower()
products_df["_cat_lower"] = products_df["category"].str.lower()

# Print category breakdown
cat_counts = products_df["category"].value_counts()
print(f"Ready: {len(products_df):,} products in {len(cat_counts)} categories")
for cat, cnt in cat_counts.items():
    print(f"  {cat}: {cnt:,}")

# -- Helper --------------------------------------------------------------------
def _to_dict(row):
    return {
        "product_id": str(row["product_id"]),
        "name": str(row["name"]),
        "category": str(row["category"]),
        "price": float(row["price"]) if row["price"] else 0,
        "description": str(row["description"]),
        "image_url": str(row["image_url"]),
        "brand": str(row.get("brand", "")),
        "avg_rating": float(row["avg_rating"]) if row["avg_rating"] else 0,
        "rating_count": int(row["rating_count"]) if row["rating_count"] else 0,
        "discount_price": str(row.get("discount_price", "")),
        "actual_price": str(row.get("actual_price", "")),
    }

def _rows(df):
    return [_to_dict(r) for _, r in df.iterrows()]


# -- 1. Popular ---------------------------------------------------------------
def get_popular_products(n=20):
    """Bayesian weighted popularity score using avg_rating and rating_count."""
    df = products_df[products_df["rating_count"] > 0].copy()
    if df.empty:
        return _rows(products_df.head(n))
    C = df["avg_rating"].mean()
    m = df["rating_count"].quantile(0.70)
    df["score"] = (df["rating_count"] * df["avg_rating"] + m * C) / (df["rating_count"] + m)
    top = df.sort_values("score", ascending=False).head(n)
    return _rows(top)


# -- 1b. Top products by category (for home page sections) --------------------
def get_top_by_category(cat, n=8):
    """Return top-rated products for a specific category."""
    df = products_df[(products_df["category"] == cat) & (products_df["rating_count"] > 0)].copy()
    if df.empty:
        df = products_df[products_df["category"] == cat].copy()
        return _rows(df.head(n))
    C = df["avg_rating"].mean()
    m = max(df["rating_count"].quantile(0.50), 10)
    df["score"] = (df["rating_count"] * df["avg_rating"] + m * C) / (df["rating_count"] + m)
    return _rows(df.sort_values("score", ascending=False).head(n))


# -- 2. Content-based ---------------------------------------------------------
def get_content_recommendations(product_id, n=8):
    """Find similar products by category and price range."""
    t = products_df[products_df["product_id"] == product_id]
    if t.empty:
        return []
    row = t.iloc[0]
    sim = products_df[
        (products_df["category"] == row["category"]) &
        (products_df["product_id"] != product_id)
    ].copy()
    if sim.empty:
        return []
    sim["price_diff"] = abs(sim["price"] - row["price"])
    max_diff = sim["price_diff"].max() or 1
    sim["price_sim"] = 1 - (sim["price_diff"] / max_diff)
    max_rc = sim["rating_count"].max() or 1
    sim["score"] = (sim["price_sim"] * 0.3 +
                    (sim["avg_rating"] / 5.0) * 0.4 +
                    (sim["rating_count"] / max_rc) * 0.3)
    return _rows(sim.sort_values("score", ascending=False).head(n))


# -- 3. "For You" recommendations ---------------------------------------------
def get_cf_recommendations(user_id, n=20):
    """Personalised picks seeded by user_id hash."""
    cats = products_df["category"].unique().tolist()
    if not cats:
        return get_popular_products(n)
    seed = hash(user_id) % 10000
    rng = np.random.RandomState(seed)
    n_cats = min(rng.randint(3, 6), len(cats))
    chosen_cats = rng.choice(cats, size=n_cats, replace=False).tolist()
    subset = products_df[
        (products_df["category"].isin(chosen_cats)) &
        (products_df["rating_count"] > 0)
    ].copy()
    if subset.empty:
        return get_popular_products(n)
    C = subset["avg_rating"].mean()
    m = 10
    subset["score"] = (subset["rating_count"] * subset["avg_rating"] + m * C) / (subset["rating_count"] + m)
    subset["score"] += rng.uniform(0, 0.3, size=len(subset))
    return _rows(subset.sort_values("score", ascending=False).head(n))


# -- 4. Search (improved) -----------------------------------------------------
def search_products(query, n=50):
    q = query.lower().strip()
    if not q:
        return []

    # Split query into individual words for multi-word matching
    words = q.split()

    # Score each product by how many query words match
    df = products_df.copy()
    df["_search_text"] = df["_name_lower"] + " " + df["_brand_lower"] + " " + df["_cat_lower"]

    # Full phrase match gets highest priority
    df["_full_match"] = df["_search_text"].str.contains(q, na=False, regex=False).astype(int) * 100

    # Individual word matches
    df["_word_score"] = 0
    for w in words:
        if len(w) < 2:
            continue
        # Name match is most important
        name_match = df["_name_lower"].str.contains(w, na=False, regex=False).astype(int) * 3
        # Brand match
        brand_match = df["_brand_lower"].str.contains(w, na=False, regex=False).astype(int) * 2
        # Category match
        cat_match = df["_cat_lower"].str.contains(w, na=False, regex=False).astype(int) * 1
        df["_word_score"] += name_match + brand_match + cat_match

    df["_total_score"] = df["_full_match"] + df["_word_score"]

    # Filter: at least one word must match
    results = df[df["_total_score"] > 0].copy()
    if results.empty:
        return []

    # Sort by relevance score, then by rating_count
    results = results.sort_values(
        ["_total_score", "rating_count"],
        ascending=[False, False]
    )
    return _rows(results.head(n))


# -- 5. Category --------------------------------------------------------------
def get_by_category(cat, n=24, page=0):
    df = products_df[products_df["category"] == cat]
    return _rows(df.iloc[page * n:(page + 1) * n])


def get_all_categories():
    return sorted(products_df["category"].unique().tolist())


def get_category_counts():
    """Return category names with product counts."""
    counts = products_df["category"].value_counts().to_dict()
    return {cat: int(cnt) for cat, cnt in sorted(counts.items())}


# -- 6. All (paginated) -------------------------------------------------------
def get_all_products(page=0, per_page=24):
    return _rows(products_df.iloc[page * per_page:(page + 1) * per_page])


# -- 7. Product detail --------------------------------------------------------
def get_product(pid):
    row = products_df[products_df["product_id"] == pid]
    if row.empty:
        return None
    return _to_dict(row.iloc[0])


# -- 8. Stats -----------------------------------------------------------------
def get_stats():
    return {
        "products": len(products_df),
        "ratings": int(products_df["rating_count"].sum()),
        "users": 0,
        "categories": len(get_all_categories()),
    }
