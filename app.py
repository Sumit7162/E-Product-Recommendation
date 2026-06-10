from flask import Flask, jsonify, request, render_template
import recommender as rec

app = Flask(__name__)

@app.route("/")
def index(): return render_template("index.html")

@app.route("/api/stats")
def stats(): return jsonify(rec.get_stats())

@app.route("/api/products")
def all_products():
    page=int(request.args.get("page",0))
    return jsonify(rec.get_all_products(page=page))

@app.route("/api/popular")
def popular():
    return jsonify(rec.get_popular_products(int(request.args.get("n",20))))

@app.route("/api/categories")
def categories(): return jsonify(rec.get_all_categories())

@app.route("/api/category/<cat>")
def by_cat(cat):
    page=int(request.args.get("page",0))
    return jsonify(rec.get_by_category(cat,page=page))

@app.route("/api/product/<pid>")
def product(pid):
    p=rec.get_product(pid)
    return jsonify(p) if p else (jsonify({"error":"not found"}),404)

@app.route("/api/recommend/content/<pid>")
def content(pid): return jsonify(rec.get_content_recommendations(pid))

@app.route("/api/recommend/cf/<uid>")
def cf(uid): return jsonify(rec.get_cf_recommendations(uid))

@app.route("/api/top/<cat>")
def top_by_cat(cat):
    n=int(request.args.get("n",8))
    return jsonify(rec.get_top_by_category(cat,n))

@app.route("/api/category_counts")
def category_counts(): return jsonify(rec.get_category_counts())

@app.route("/api/search")
def search(): return jsonify(rec.search_products(request.args.get("q","").strip()))

if __name__=="__main__":
    print("\n"+"="*50)
    print("  Amazon Electronics Recommender")
    print("  http://127.0.0.1:5000")
    print("="*50+"\n")
    app.run(debug=True,port=5000)
