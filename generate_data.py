"""
generate_data.py  —  generates 500,000 synthetic products + ratings
Run once: python generate_data.py
"""
import pandas as pd
import numpy as np
import random, os, time
random.seed(42)
np.random.seed(42)
os.makedirs("data", exist_ok=True)

print("Generating 500,000 products...")

# ── Category definitions ──────────────────────────────────────────────────────
CATEGORIES = {
    "Smartphones":    {"brands":["Samsung","Apple","OnePlus","Xiaomi","Realme","Vivo","Oppo","Motorola","Nokia","iQOO"],
                       "models":["Pro Max","Ultra","Plus","5G","Neo","Lite","Edge","Note","Play","X"],
                       "price_range":(4999,149999)},
    "Laptops":        {"brands":["HP","Dell","Lenovo","ASUS","Acer","Apple","MSI","Razer","LG","Samsung"],
                       "models":["Pro","Gaming","Slim","UltraBook","Book","Studio","Flex","Chromebook","Air","Pavilion"],
                       "price_range":(25000,250000)},
    "Headphones":     {"brands":["Sony","JBL","boAt","Sennheiser","Bose","Audio-Technica","Skullcandy","Jabra","AKG","Beyerdynamic"],
                       "models":["WH","HD","Studio","Pro","Elite","Tune","Rockerz","QuietComfort","Momentum","DT"],
                       "price_range":(499,49999)},
    "Earbuds":        {"brands":["Apple","Samsung","boAt","Sony","JBL","Noise","realme","OnePlus","Jabra","Nothing"],
                       "models":["AirPods","Buds","Airdopes","WF","TWS","ColorBuds","Ear","Pods","Evolve","Buds2"],
                       "price_range":(299,29999)},
    "Smartwatches":   {"brands":["Apple","Samsung","Garmin","Amazfit","Noise","boAt","Fossil","Fitbit","Huawei","Honor"],
                       "models":["Watch","Band","Fit","Series","Galaxy","Versa","GTR","GTS","Wave","ColorFit"],
                       "price_range":(999,89999)},
    "Tablets":        {"brands":["Apple","Samsung","Lenovo","Xiaomi","Amazon","OnePlus","realme","HONOR","Huawei","TCL"],
                       "models":["iPad","Tab","Pad","Fire","MatePad","MediaPad","Smart","Pro","Plus","SE"],
                       "price_range":(7999,109999)},
    "Cameras":        {"brands":["Canon","Nikon","Sony","Fujifilm","Panasonic","Olympus","Leica","GoPro","DJI","Ricoh"],
                       "models":["EOS","Alpha","Z","X-T","G","OM","HERO","Osmo","Theta","Lumix"],
                       "price_range":(5999,349999)},
    "Televisions":    {"brands":["Samsung","LG","Sony","TCL","Hisense","Vu","Mi","OnePlus","Panasonic","Philips"],
                       "models":["Crystal","OLED","QLED","Bravia","4K","Smart","NanoCell","ULED","FHD","8K"],
                       "price_range":(8999,499999)},
    "Speakers":       {"brands":["JBL","Sony","Bose","boAt","Marshall","Harman","Ultimate Ears","Anker","Tribit","Zebronics"],
                       "models":["Charge","Flip","SRS","Stone","Acton","Xtreme","Boom","Soundcore","Motion","BT"],
                       "price_range":(399,39999)},
    "Gaming":         {"brands":["Sony","Microsoft","Nintendo","Razer","SteelSeries","Logitech","Corsair","HyperX","ASUS ROG","MSI"],
                       "models":["PlayStation","Xbox","Switch","DeathAdder","Apex","G502","K95","Cloud","Strix","Optix"],
                       "price_range":(999,149999)},
    "Laptops Accessories": {"brands":["Logitech","Dell","HP","Belkin","Anker","Ugreen","Targus","Kensington","Baseus","TP-Link"],
                       "models":["MX","Pro","Slim","Wireless","USB-C","Hub","Stand","Bag","Pad","Dock"],
                       "price_range":(299,19999)},
    "Monitors":       {"brands":["LG","Samsung","ASUS","BenQ","Dell","Acer","ViewSonic","AOC","MSI","Gigabyte"],
                       "models":["UltraSharp","Odyssey","ProArt","MOBIUZ","TUF","Predator","VP","24G","MAG","M27"],
                       "price_range":(7999,149999)},
    "Keyboards":      {"brands":["Logitech","Keychron","Razer","Corsair","SteelSeries","HyperX","ASUS","MSI","Ducky","Anne Pro"],
                       "models":["MX","K2","Huntsman","K95","Apex","Alloy","ROG","Vigor","One","2"],
                       "price_range":(399,24999)},
    "Mice":           {"brands":["Logitech","Razer","Corsair","SteelSeries","HyperX","ASUS","Glorious","Endgame Gear","Zowie","Roccat"],
                       "models":["MX Master","DeathAdder","M65","Rival","Pulsefire","ROG","Model O","XM1","EC","Kone"],
                       "price_range":(299,14999)},
    "Printers":       {"brands":["HP","Canon","Epson","Brother","Xerox","Samsung","Pantum","Ricoh","OKI","Lexmark"],
                       "models":["DeskJet","PIXMA","EcoTank","HL","Phaser","Xpress","P2500","SP","C532","B2236"],
                       "price_range":(2999,89999)},
    "Storage":        {"brands":["Samsung","WD","Seagate","Kingston","SanDisk","Crucial","Toshiba","ADATA","Transcend","PNY"],
                       "models":["870 EVO","Blue","Barracuda","A400","Ultra","MX500","X300","SU800","StoreJet","CS900"],
                       "price_range":(299,34999)},
    "Power Banks":    {"brands":["Anker","Mi","boAt","Realme","OnePlus","Ambrane","URBN","Syska","Portronics","Redmi"],
                       "models":["PowerCore","Power Bank","Energy","Blade","SUPERVOOC","Stylo","NANO","PB","Charge","Note"],
                       "price_range":(499,6999)},
    "Chargers":       {"brands":["Anker","Belkin","Apple","Samsung","OnePlus","Xiaomi","boAt","Spigen","Ugreen","Baseus"],
                       "models":["GaN","PD","SUPERVOOC","Warp","67W","65W","45W","MagSafe","Nano","PowerPort"],
                       "price_range":(299,8999)},
    "Smart Home":     {"brands":["Amazon","Google","Apple","TP-Link","Philips","Mi","Syska","Wipro","Havells","Anchor"],
                       "models":["Echo","Nest","HomePod","Tapo","Hue","Smart","LED","Bulb","Strip","Hub"],
                       "price_range":(299,49999)},
    "Networking":     {"brands":["TP-Link","Netgear","Asus","D-Link","Tenda","Cisco","Ubiquiti","Linksys","Xiaomi","Belkin"],
                       "models":["Archer","Nighthawk","RT","DIR","AC","RV","UniFi","WRT","AX","Velop"],
                       "price_range":(499,29999)},
}

FEATURES = [
    "5G enabled","4K display","Fast charging","Long battery life","Water resistant",
    "Noise cancelling","Wireless connectivity","Bluetooth 5.3","USB-C","Wi-Fi 6",
    "HDR support","AMOLED display","IPS panel","Mechanical switches","RGB lighting",
    "Voice assistant","Smart home compatible","Cloud storage","AI-powered","Foldable design"
]

ADJECTIVES = ["Premium","Ultra","Pro","Advanced","Smart","Elite","Compact","Portable","Wireless","Digital"]

def make_product(pid, cat, idx):
    info   = CATEGORIES[cat]
    brand  = random.choice(info["brands"])
    model  = random.choice(info["models"])
    adj    = random.choice(ADJECTIVES)
    suffix = random.randint(100,9999)
    name   = f"{brand} {model} {suffix} {adj}"[:60]
    lo, hi = info["price_range"]
    price  = random.randint(lo, hi)
    feats  = random.sample(FEATURES, 3)
    desc   = f"{brand} {cat} with {feats[0]}, {feats[1]} and {feats[2]}. Model {suffix}."

    # Use picsum for fast reliable placeholder images (unique per product)
    img_id = (idx % 1000) + 1
    image_url = f"https://picsum.photos/seed/{pid}/300/220"

    return [pid, name, cat, price, desc, image_url, brand]

print("  Building product list (this takes ~30 seconds)...")
t0 = time.time()
rows = []
cats = list(CATEGORIES.keys())
total = 500000
for i in range(total):
    cat = cats[i % len(cats)]
    pid = f"P{str(i+1).zfill(6)}"
    rows.append(make_product(pid, cat, i))
    if (i+1) % 100000 == 0:
        print(f"  {i+1:,} / {total:,} ({time.time()-t0:.0f}s)")

prod_df = pd.DataFrame(rows, columns=["product_id","name","category","price","description","image_url","brand"])
prod_df.to_csv("data/products.csv", index=False)
print(f"✅ products.csv saved: {len(prod_df):,} products in {time.time()-t0:.1f}s")

# ── Ratings (scaled for 500k products, 5000 users) ────────────────────────────
print("\nGenerating ratings (500k products, 5000 users)...")
t1 = time.time()
USERS = [f"U{str(i).zfill(5)}" for i in range(1, 5001)]
CAT_MAP = dict(zip(prod_df["product_id"], prod_df["category"]))
PIDS = prod_df["product_id"].tolist()

CLUSTERS = {
    "tech_lover":    ["Smartphones","Laptops","Tablets","Smartwatches","Monitors"],
    "audiophile":    ["Headphones","Earbuds","Speakers"],
    "gamer":         ["Gaming","Monitors","Keyboards","Mice"],
    "home_user":     ["Televisions","Smart Home","Printers","Networking"],
    "student":       ["Laptops","Tablets","Storage","Keyboards","Laptops Accessories"],
    "photographer":  ["Cameras","Storage","Chargers"],
    "budget_buyer":  ["Power Banks","Chargers","Earbuds","Smart Home"],
    "professional":  ["Laptops","Monitors","Mice","Keyboards","Chargers"],
}
CLUSTER_NAMES = list(CLUSTERS.keys())

# Sample 50k products for rating (performance)
rated_pids = random.sample(PIDS, 50000)
cat_to_pids = {}
for p in rated_pids:
    c = CAT_MAP[p]
    cat_to_pids.setdefault(c, []).append(p)

ratings = []
for user in USERS:
    cluster = random.choice(CLUSTER_NAMES)
    pref_cats = CLUSTERS[cluster]
    n = random.randint(10, 40)
    chosen = []
    for c in pref_cats:
        pool = cat_to_pids.get(c, [])
        if pool:
            chosen += random.sample(pool, min(5, len(pool)))
    # add random
    chosen += random.sample(rated_pids, min(10, len(rated_pids)))
    chosen = list(set(chosen))[:n]
    for pid in chosen:
        r = random.choices([3,4,4,5,5],k=1)[0] if CAT_MAP[pid] in pref_cats else random.choices([1,2,3,4],k=1)[0]
        ratings.append({"user_id":user,"product_id":pid,"rating":r})

rat_df = pd.DataFrame(ratings)
rat_df.to_csv("data/ratings.csv", index=False)
print(f"✅ ratings.csv saved: {len(rat_df):,} ratings | {len(USERS):,} users in {time.time()-t1:.1f}s")
print(f"\n🎉 Done! Total time: {time.time()-t0:.1f}s")
