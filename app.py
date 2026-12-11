import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import xgboost as xgb

from inventory import inventory_policy

BASE = Path(__file__).parent
st.set_page_config(page_title="SmartStock", page_icon="📦", layout="wide")

MODEL_COLS = {
    "XGBoost (SmartStock)": "XGBoost_Tweedie",
    "Hybrid XGBoost + LSTM": "Hybrid_XGB_LSTM_perCat",
    "LSTM": "LSTM",
    "GRU": "GRU",
    "Random Forest": "RandomForest",
    "XGBoost (squared error)": "XGBoost_MSE",
    "Seasonal naive (4 weeks)": "SeasonalNaive",
    "28-day average": "Avg28",
}
SERVICE = {"90%": 1.28, "95%": 1.645, "97.5%": 1.96, "99%": 2.33}
STATUS_COLORS = {"Stock-out risk": "background-color:#f8d7da",
                 "Overstock": "background-color:#fff3cd",
                 "OK": "background-color:#d4edda"}


# ---------------------------------------------------------------- loading
@st.cache_data
def load_data():
    tf = pd.read_parquet(BASE / "data" / "test_frame.parquet")
    for c in ["id", "item_id", "store_id", "cat_id", "dept_id"]:
        tf[c] = tf[c].astype(str)
    tf = tf.sort_values(["id", "date"]).reset_index(drop=True)
    hist = pd.read_parquet(BASE / "data" / "history.parquet")
    for c in ["id", "item_id", "store_id", "cat_id", "dept_id"]:
        hist[c] = hist[c].astype(str)
    asis = pd.read_parquet(BASE / "data" / "asis_stock.parquet")
    asis["id"] = asis["id"].astype(str)
    sig = pd.read_parquet(BASE / "data" / "forecast_sigma.parquet")
    sig["id"] = sig["id"].astype(str)
    return tf, hist, asis, sig.set_index("id")


@st.cache_resource
def load_model():
    m = xgb.XGBRegressor()
    m.load_model(str(BASE / "models" / "XGBoost_Tweedie.json"))
    spec = json.load(open(BASE / "models" / "feature_spec.json"))
    return m, spec


tf, hist, asis, sig = load_data()
model, spec = load_model()
DATES = list(pd.to_datetime(np.sort(tf["date"].unique())).date)


# ---------------------------------------------------------------- helpers
def wape(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return np.abs(y - p).sum() / y.sum() if y.sum() > 0 else np.nan


def next_days(fc, dates, today, n):
    """Daily forecasts from tomorrow; beyond the 28-day window use the last week's mean."""
    f = fc[dates > np.datetime64(today)]
    if len(f) < n:
        f = np.concatenate([f, np.repeat(fc[-7:].mean(), n - len(f))])
    return f[:n]


def pick_item(key):
    c1, c2 = st.columns(2)
    stores = sorted(tf["store_id"].unique())
    store = c1.selectbox("Store", stores, key=f"{key}_store")
    items = sorted(tf.loc[tf["store_id"] == store, "item_id"].unique())
    item = c2.selectbox("Item", items, key=f"{key}_item")
    return tf.loc[(tf["store_id"] == store) & (tf["item_id"] == item), "id"].iloc[0]


def predict_scenario(g, pct):
    """Re-forecast one series with its price changed by pct % over the whole window."""
    X = g[spec["NUM"] + spec["CAT"]].copy().reset_index(drop=True)
    k = 1 + pct / 100
    X["sell_price"] = X["sell_price"] * k
    X["price_rel_max"] = np.minimum(1.0, X["price_rel_max"] * k)
    first_week = X.index < 7
    X.loc[first_week, "price_change_wk"] = (1 + X.loc[first_week, "price_change_wk"]) * k - 1
    X["price_rel_cat"] = X["price_rel_cat"] * k
    for c in spec["CAT"]:
        X[c] = pd.Categorical(X[c].astype(str), categories=spec["categories"][c])
    return np.clip(model.predict(X), 0, None)


# ---------------------------------------------------------------- sidebar
st.sidebar.title("📦 SmartStock")
st.sidebar.caption("AI-driven demand forecasting and inventory optimization for multi-branch retail")
page = st.sidebar.radio("Page", ["Inventory dashboard", "Item forecast & order",
                                 "What-if price simulator", "Model comparison", "Data insights"])
st.sidebar.markdown("---")
st.sidebar.subheader("Inventory policy")
svc = st.sidebar.selectbox("Target service level", list(SERVICE), index=1)
Z = SERVICE[svc]
LEAD = st.sidebar.slider("Supplier lead time (days)", 1, 14, 3)
REVIEW = st.sidebar.slider("Review period (days)", 1, 14, 7)
st.sidebar.caption("The M5 data contain no stock or lead-time records; "
                   "these defaults are assumptions and can be changed.")


# ---------------------------------------------------------------- pages
def page_dashboard():
    st.title("Inventory dashboard")
    st.caption("Current stock levels are those produced by traditional 28-day-average ordering "
               "(simulated). SmartStock flags risks and recommends order quantities.")
    c1, c2, c3 = st.columns(3)
    stores = sorted(tf["store_id"].unique())
    cats = sorted(tf["cat_id"].unique())
    sel_s = c1.multiselect("Store", stores, default=stores)
    sel_c = c2.multiselect("Category", cats, default=cats)
    day = c3.select_slider("Today", options=DATES, value=DATES[0])
    upload = st.file_uploader("Optional: upload your current stock (CSV with columns id, on_hand)",
                              type="csv")
    today = pd.Timestamp(day)

    sub = tf[tf["store_id"].isin(sel_s) & tf["cat_id"].isin(sel_c)]
    if sub.empty:
        st.info("Select at least one store and one category.")
        return
    stock = asis[asis["date"] == today].set_index("id")
    if upload is not None:
        up = pd.read_csv(upload).astype({"id": str}).set_index("id")
        common = stock.index.intersection(up.index)
        stock.loc[common, "on_hand"] = up.loc[common, "on_hand"]
        st.success(f"Uploaded stock applied to {len(common)} item-store series.")

    rows = []
    for sid, g in sub.groupby("id", sort=False):
        f = next_days(g["XGBoost_Tweedie"].to_numpy(), g["date"].to_numpy(), today, LEAD + REVIEW)
        oh, oo = float(stock.at[sid, "on_hand"]), float(stock.at[sid, "on_order"])
        pol = inventory_policy(f, float(sig.at[sid, "sigma_XGBoost_Tweedie"]), oh, oo, Z, LEAD, REVIEW)
        r = g.iloc[0]
        rows.append({"item": r["item_id"], "store": r["store_id"], "category": r["cat_id"],
                     "on_hand": int(oh), "on_order": int(oo),
                     "forecast_next_7d": round(float(f[:7].sum()), 1),
                     "safety_stock": round(pol["safety_stock"], 1),
                     "reorder_point": round(pol["reorder_point"], 1),
                     "order_up_to": round(pol["order_up_to"], 1),
                     "order_qty": int(pol["order_qty"]), "status": pol["status"]})
    res = pd.DataFrame(rows)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Item-store series", len(res))
    k2.metric("Stock-out risk", int((res["status"] == "Stock-out risk").sum()))
    k3.metric("Overstock", int((res["status"] == "Overstock").sum()))
    k4.metric("Units to order", f"{int(res['order_qty'].sum()):,}")

    show = st.multiselect("Show status", list(STATUS_COLORS), default=["Stock-out risk", "Overstock"])
    view = res[res["status"].isin(show)].sort_values(["status", "order_qty"], ascending=[True, False])
    st.dataframe(view.style.map(lambda v: STATUS_COLORS.get(v, ""), subset=["status"]),
                 use_container_width=True, hide_index=True, height=450)
    st.download_button("Download order list (CSV)", res[res["order_qty"] > 0].to_csv(index=False),
                       "smartstock_orders.csv", "text/csv")


def page_item():
    st.title("Item forecast & order recommendation")
    sid = pick_item("item")
    g = tf[tf["id"] == sid]
    h = hist[hist["id"] == sid]

    models = st.multiselect("Forecasts to show", list(MODEL_COLS),
                            default=["XGBoost (SmartStock)", "28-day average"])
    fig = go.Figure()
    fig.add_vrect(x0=str(g["date"].min()), x1=str(g["date"].max()),
                  fillcolor="lightblue", opacity=0.15, line_width=0)
    fig.add_trace(go.Scatter(x=h["date"], y=h["sales"], name="Actual (history)",
                             line=dict(color="gray")))
    fig.add_trace(go.Scatter(x=g["date"], y=g["sales"], name="Actual (forecast window)",
                             line=dict(color="black")))
    for m in models:
        fig.add_trace(go.Scatter(x=g["date"], y=g[MODEL_COLS[m]], name=m, line=dict(dash="dash")))
    fig.update_layout(height=420, yaxis_title="Units sold per day",
                      legend=dict(orientation="h", y=-0.15), margin=dict(t=20))
    st.plotly_chart(fig, use_container_width=True)

    if models:
        acc = pd.DataFrame({m: {"WAPE (this item)": wape(g["sales"], g[MODEL_COLS[m]]),
                                "Forecast 28-day total": g[MODEL_COLS[m]].sum()} for m in models}).T
        st.write(f"Actual 28-day total: **{g['sales'].sum():.0f} units**")
        st.dataframe(acc.round(3), use_container_width=True)

    st.subheader("Order recommendation")
    c1, c2, c3 = st.columns(3)
    day = c1.select_slider("Today", options=DATES, value=DATES[0], key="item_day")
    today = pd.Timestamp(day)
    row = asis[(asis["id"] == sid) & (asis["date"] == today)].iloc[0]
    oh = c2.number_input("Units on hand", min_value=0, value=int(row["on_hand"]), key=f"oh_{sid}_{day}")
    oo = c3.number_input("Units on order", min_value=0, value=int(row["on_order"]), key=f"oo_{sid}_{day}")
    f = next_days(g["XGBoost_Tweedie"].to_numpy(), g["date"].to_numpy(), today, LEAD + REVIEW)
    pol = inventory_policy(f, float(sig.at[sid, "sigma_XGBoost_Tweedie"]), oh, oo, Z, LEAD, REVIEW)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(f"Forecast demand, next {LEAD} days", f"{f[:LEAD].sum():.1f}")
    m2.metric("Safety stock", f"{pol['safety_stock']:.1f}")
    m3.metric("Reorder point", f"{pol['reorder_point']:.1f}")
    m4.metric("Recommended order", f"{int(pol['order_qty'])} units")
    msg = {"Stock-out risk": st.error, "Overstock": st.warning, "OK": st.success}[pol["status"]]
    msg(f"Status: {pol['status']}")
    st.caption(f"Order-up-to level = forecast demand over lead time + review period "
               f"({LEAD + REVIEW} days) + safety stock ({svc} service level). "
               f"Order quantity = order-up-to level − (on hand + on order).")


def page_whatif():
    st.title("What-if price simulator")
    st.caption("Change the price over the next 28 days and see how forecast demand and the order change. "
               "Recent sales history is kept fixed.")
    sid = pick_item("whatif")
    g = tf[tf["id"] == sid].reset_index(drop=True)
    if g["cat_id"].iloc[0] != "FOODS":
        st.warning("Price effects were validated in the data analysis for Foods only. "
                   "For other categories, treat the result as indicative.")
    pct = st.slider("Price change (%)", -50, 30, -10, step=5)

    base_fc = predict_scenario(g, 0)
    new_fc = predict_scenario(g, pct)
    price = g["sell_price"].to_numpy()
    base_u, new_u = base_fc.sum(), new_fc.sum()
    base_rev, new_rev = (base_fc * price).sum(), (new_fc * price * (1 + pct / 100)).sum()

    c1, c2, c3 = st.columns(3)
    c1.metric("Current price", f"${price.mean():.2f}", f"{pct:+d}%" if pct else None)
    c2.metric("Forecast units (28 days)", f"{new_u:.0f}",
              f"{(new_u / base_u - 1) * 100:+.1f}%" if base_u > 0 else None)
    c3.metric("Forecast revenue (28 days)", f"${new_rev:,.0f}",
              f"{(new_rev / base_rev - 1) * 100:+.1f}%" if base_rev > 0 else None)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=g["date"], y=base_fc, name="Forecast at current price"))
    fig.add_trace(go.Scatter(x=g["date"], y=new_fc, name=f"Forecast at {pct:+d}% price"))
    fig.update_layout(height=380, yaxis_title="Units per day",
                      legend=dict(orientation="h", y=-0.15), margin=dict(t=20))
    st.plotly_chart(fig, use_container_width=True)

    row = asis[(asis["id"] == sid) & (asis["date"] == pd.Timestamp(DATES[0]))].iloc[0]
    s = float(sig.at[sid, "sigma_XGBoost_Tweedie"])
    d = g["date"].to_numpy()
    today = pd.Timestamp(DATES[0])
    p0 = inventory_policy(next_days(base_fc, d, today, LEAD + REVIEW), s,
                          row["on_hand"], row["on_order"], Z, LEAD, REVIEW)
    p1 = inventory_policy(next_days(new_fc, d, today, LEAD + REVIEW), s,
                          row["on_hand"], row["on_order"], Z, LEAD, REVIEW)
    st.info(f"Order on {DATES[0]}: **{int(p0['order_qty'])} units** at the current price → "
            f"**{int(p1['order_qty'])} units** with the price change.")


def page_models():
    st.title("Model comparison")
    fc = pd.read_csv(BASE / "data" / "final_comparison.csv")
    st.subheader("Accuracy on the test period (25 Apr – 22 May 2016)")
    fig = go.Figure()
    for col, label in [("WAPE_daily", "Daily"), ("WAPE_daily_in_stock", "Daily, excl. likely stock-outs"),
                       ("WAPE_weekly", "Weekly")]:
        fig.add_trace(go.Bar(y=fc["model"], x=fc[col], name=label, orientation="h"))
    fig.update_layout(barmode="group", height=480, xaxis_title="WAPE (lower is better)",
                      yaxis=dict(autorange="reversed"), legend=dict(orientation="h", y=-0.12),
                      margin=dict(t=20))
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(fc.round(4), use_container_width=True, hide_index=True)

    st.subheader("Retraining on new data")
    gen = pd.read_csv(BASE / "data" / "generalization_retraining.csv")
    fig = go.Figure()
    for col, label in [("WAPE_naive", "Seasonal naive"), ("WAPE_static", "XGBoost, trained once"),
                       ("WAPE_retrained", "XGBoost, retrained each period")]:
        fig.add_trace(go.Scatter(x=gen["window"], y=gen[col], name=label, mode="lines+markers"))
    fig.update_layout(height=360, yaxis_title="WAPE", legend=dict(orientation="h", y=-0.25),
                      margin=dict(t=20))
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("From forecast accuracy to inventory outcomes")
    sim = pd.read_csv(BASE / "data" / "inventory_simulation.csv")
    a = sim[(sim["forecast"] == "Avg28") & np.isclose(sim["z"], 1.645)].iloc[0]
    x = sim[(sim["forecast"] == "XGBoost_Tweedie") & np.isclose(sim["z"], 1.645)].iloc[0]

    def inv_for(f, target=0.95):
        s = sim[sim["forecast"] == f].sort_values("fill_rate")
        return np.interp(target, s["fill_rate"], s["avg_inventory"])

    c1, c2, c3 = st.columns(3)
    c1.metric("Fill rate at the same stock level", f"{x['fill_rate']:.1%}",
              f"{(x['fill_rate'] - a['fill_rate']) * 100:+.1f} pts vs 28-day average")
    c2.metric("Lost sales at the same stock level", f"{x['lost_units']:,.0f} units",
              f"{(x['lost_units'] / a['lost_units'] - 1) * 100:+.0f}%", delta_color="inverse")
    c3.metric("Stock needed for a 95% fill rate", f"{inv_for('XGBoost_Tweedie'):.1f} units",
              f"{(inv_for('XGBoost_Tweedie') / inv_for('Avg28') - 1) * 100:+.0f}%",
              delta_color="inverse")
    fig = go.Figure()
    for f, label in [("Avg28", "28-day average"), ("SeasonalNaive", "Seasonal naive"),
                     ("XGBoost_Tweedie", "SmartStock (XGBoost)")]:
        s = sim[sim["forecast"] == f]
        fig.add_trace(go.Scatter(x=s["avg_inventory"], y=s["fill_rate"], name=label,
                                 mode="lines+markers"))
    fig.update_layout(height=380, xaxis_title="Average units on hand per item-store",
                      yaxis_title="Fill rate", yaxis_tickformat=".0%",
                      legend=dict(orientation="h", y=-0.2), margin=dict(t=20))
    st.plotly_chart(fig, use_container_width=True)
    with st.expander("Full results log"):
        st.dataframe(pd.read_csv(BASE / "data" / "model_results.csv").round(4),
                     use_container_width=True, hide_index=True)


INSIGHTS = [
    ("01_total_daily_sales.png", "No long-term trend; demand peaks in summer and dips in winter. "
     "Stores are closed on Christmas Day."),
    ("03_weekly_seasonality.png", "Weekends sell about 50% more than mid-week; weekly seasonality "
     "is the strongest pattern."),
    ("10_event_effect.png", "Customers stock up the day before major events "
     "(Independence Day +62%, Thanksgiving +31%)."),
    ("09_snap_effect.png", "SNAP days lift Foods sales by 6–13% depending on the state."),
    ("11_price_effect.png", "In Foods, discounts over 10% raise sales to 1.45× normal."),
    ("08_zero_runs.png", "Long zero-sales runs reveal stock-outs: recorded sales understate true demand."),
    ("06_zero_sales.png", "23.6% of days have zero sales; Hobbies is the most intermittent category."),
    ("12_xgb_importance.png", "Recent sales level and weekly pattern drive most of the forecast."),
]


def page_insights():
    st.title("Data insights")
    cols = st.columns(2)
    for i, (fname, text) in enumerate(INSIGHTS):
        with cols[i % 2]:
            st.image(str(BASE / "assets" / fname), use_container_width=True)
            st.caption(text)


{"Inventory dashboard": page_dashboard, "Item forecast & order": page_item,
 "What-if price simulator": page_whatif, "Model comparison": page_models,
 "Data insights": page_insights}[page]()
