import datetime as dt
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from fpdf import FPDF
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

st.set_page_config(page_title="Water Delivery Dashboard", page_icon="💧", layout="wide")
AREAS = [f"Purok {i}" for i in range(1, 7)]
CHANNELS = ["Online", "Call", "Text", "Walk-in"]
STATUSES = ["Pending", "Out for delivery", "Delivered", "Cancelled"]
PRICE = 30  # sample price per gallon (PHP)
COLS = ["order_id", "order_date", "delivery_date", "customer", "area", "gallons",
        "channel", "status", "paid", "amount"]


@st.cache_data
def sample_orders(today):
    rng = np.random.default_rng(7)
    rows = []
    for day in pd.date_range(end=today, periods=240):
        busy = {0: 1.35, 5: 1.25, 6: 0.7}.get(day.dayofweek, 1.0)
        hot = 1.2 if day.month in (3, 4, 5) else 1.0
        for _ in range(rng.poisson(14 * busy * hot)):
            gallons = int(rng.integers(1, 6))
            recent = (pd.Timestamp(today) - day).days < 2
            status = rng.choice(["Pending", "Out for delivery", "Delivered"]) if recent else \
                rng.choice(["Delivered", "Cancelled"], p=[0.96, 0.04])
            rows.append([len(rows) + 1, day, day, f"Customer {rng.integers(1, 121)}",
                         rng.choice(AREAS, p=[.28, .22, .18, .14, .1, .08]), gallons,
                         rng.choice(CHANNELS), status,
                         status == "Delivered" and rng.random() > .08, gallons * PRICE])
    df = pd.DataFrame(rows, columns=COLS)
    for col in ("area", "amount"):  # deliberate gaps for missing-value analysis
        df.loc[df.sample(frac=.015, random_state=len(col)).index, col] = np.nan
    return df


def daily_demand(df):
    d = df[df.status != "Cancelled"].groupby("order_date").gallons.sum()
    d = d[d.index < pd.Timestamp(dt.date.today())]  # today is not finished yet
    return d.asfreq("D", fill_value=0)


def features(s):
    f = pd.DataFrame({"weekday": s.index.dayofweek, "month": s.index.month}, index=s.index)
    f["previous_day"] = s.shift(1)
    f["avg_7_days"] = s.shift(1).rolling(7).mean()
    return f


@st.cache_data
def mine(s):
    """Time-based split: train on the first 80% of days, test on the last 20%."""
    X = features(s).dropna()
    y = s.loc[X.index]
    cut = int(len(X) * .8)
    models = {"Linear Regression": LinearRegression(),
              "Random Forest": RandomForestRegressor(n_estimators=200, min_samples_leaf=3, random_state=1)}
    preds = {"Moving Average (7 days)": X.avg_7_days.iloc[cut:].to_numpy()}
    for name, m in models.items():
        preds[name] = m.fit(X.iloc[:cut], y.iloc[:cut]).predict(X.iloc[cut:])
    scores = pd.DataFrame([{"Model": n, "MAE": mean_absolute_error(y.iloc[cut:], p),
                            "RMSE": mean_squared_error(y.iloc[cut:], p) ** .5}
                           for n, p in preds.items()]).round(2)
    best = scores.loc[scores.MAE.idxmin(), "Model"]
    # next-day forecast (today), using the best model refitted on all days
    nxt = pd.concat([s, pd.Series([0], index=[s.index[-1] + pd.Timedelta(days=1)])])
    row = features(nxt).iloc[[-1]]
    if best in models:
        forecast = models[best].fit(X, y).predict(row)[0]
    else:
        forecast = row.avg_7_days.iloc[0]
    importance = pd.Series(models["Random Forest"].fit(X, y).feature_importances_, index=X.columns)
    test = pd.DataFrame(preds, index=y.index[cut:]).assign(Actual=y.iloc[cut:])
    return scores, best, float(forecast), importance.sort_values(), test


def pdf_report(lines):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", size=11)
    for line in lines:
        pdf.multi_cell(0, 7, line.encode("latin-1", "replace").decode("latin-1"),
                       new_x="LMARGIN", new_y="NEXT")
    return bytes(pdf.output())


today = dt.date.today()
if "orders" not in st.session_state:
    try:
        demo = pd.read_csv("data/sample_orders.csv", parse_dates=["order_date", "delivery_date"])[COLS]
        shift = pd.Timestamp(today) - demo.order_date.max()  # keep the demo current
        demo["order_date"] += shift
        demo["delivery_date"] += shift
    except FileNotFoundError:
        demo = sample_orders(today)
    st.session_state.orders = demo
    st.session_state.demo = True

with st.sidebar:
    st.header("Data")
    up = st.file_uploader("Load a saved orders CSV", type="csv")
    if up and st.button("Use this file"):
        try:
            new = pd.read_csv(up, parse_dates=["order_date", "delivery_date"])
            new = new[COLS]
            new["paid"] = new.paid.astype(str).str.lower().eq("true")
            st.session_state.orders, st.session_state.demo = new, False
        except (KeyError, ValueError):
            st.error("The file needs these columns: " + ", ".join(COLS))
    st.header("Filters")
    orders = st.session_state.orders
    span = st.date_input("Order dates", (orders.order_date.min().date(), today))
    f_area = st.multiselect("Area", AREAS)
    f_status = st.multiselect("Status", STATUSES)

view = orders.copy()
if len(span) == 2:
    view = view[view.order_date.between(pd.Timestamp(span[0]), pd.Timestamp(span[1]))]
if f_area:
    view = view[view.area.isin(f_area)]
if f_status:
    view = view[view.status.isin(f_status)]

st.title("💧 Water gallon delivery and demand")
if st.session_state.demo:
    st.info("Demo mode: these are made-up sample records, not real station data.")

# Forecast always uses all orders, so filters do not distort it
series = daily_demand(orders)
ready = len(series) >= 60
if ready:
    scores, best, forecast, importance, test = mine(series)
    same_day = series[series.index.dayofweek == today.weekday()].tail(8).mean()

active = view[view.status != "Cancelled"]
open_orders = orders[orders.status.isin(["Pending", "Out for delivery"])]
overdue = open_orders[open_orders.delivery_date < pd.Timestamp(today)]
a, b, c, d = st.columns(4)
a.metric("Gallons ordered", f"{int(active.gallons.sum()):,}")
b.metric("Open orders", len(open_orders))
c.metric("Paid sales (PHP)", f"{active[active.paid].amount.sum():,.0f}")
d.metric("Forecast gallons today", f"{forecast:.0f}" if ready else "n/a")

tabs = st.tabs(["Orders", "Data exploration", "Data mining", "Visualization",
                "Insights", "Decision support", "Reporting"])

with tabs[0]:
    st.subheader("New order")
    with st.form("order", clear_on_submit=True):
        x, y = st.columns(2)
        name = x.text_input("Customer name")
        area = y.selectbox("Area", AREAS)
        gallons = x.number_input("Gallons", 1, 100, 1)
        channel = y.selectbox("Order channel", CHANNELS)
        when = x.date_input("Delivery date", today, min_value=today)
        if st.form_submit_button("Save order"):
            if not name.strip():
                st.error("Enter the customer name, then save again.")
            else:
                oid = int(orders.order_id.max()) + 1 if len(orders) else 1
                row = pd.DataFrame([[oid, pd.Timestamp(today), pd.Timestamp(when), name.strip(), area,
                                     gallons, channel, "Pending", False, gallons * PRICE]], columns=COLS)
                st.session_state.orders = pd.concat([orders, row], ignore_index=True)
                st.session_state.flash = f"Order {oid} saved."
                st.rerun()
    if "flash" in st.session_state:
        st.success(st.session_state.pop("flash"))
    st.subheader("Open orders")
    st.caption("Change the status or tick Paid, then save.")
    edited = st.data_editor(
        open_orders, hide_index=True, width="stretch",
        disabled=[k for k in COLS if k not in ("status", "paid")],
        column_config={"status": st.column_config.SelectboxColumn(options=STATUSES, required=True)})
    if st.button("Save changes"):
        st.session_state.orders.loc[edited.index, ["status", "paid"]] = edited[["status", "paid"]]
        st.rerun()

with tabs[1]:
    st.subheader("Dataset")
    st.dataframe(view, hide_index=True, width="stretch")
    st.write(f"**{len(view):,}** records, **{view.customer.nunique()}** customers")
    st.dataframe(view[["gallons", "amount"]].describe().round(2), width="stretch")
    st.plotly_chart(px.histogram(view, x="gallons", title="Gallons per order"), width="stretch")
    st.plotly_chart(px.line(active.groupby("order_date").gallons.sum(), title="Daily demand trend"),
                    width="stretch")
    st.write("Missing values")
    st.dataframe(view.isna().sum().rename("missing"), width="stretch")

with tabs[2]:
    if not ready:
        st.warning("At least 60 days of orders are needed to train the models.")
    else:
        st.write(f"Lowest error on the latest 20% of days: **{best}**")
        st.dataframe(scores, hide_index=True)
        st.plotly_chart(px.line(test, title="Actual and predicted gallons per day"), width="stretch")
        st.plotly_chart(px.bar(importance, orientation="h", title="Feature importance (Random Forest)"),
                        width="stretch")

with tabs[3]:
    by_area = active.groupby("area").gallons.sum().reset_index()
    st.plotly_chart(px.bar(by_area, x="area", y="gallons", title="Demand by area"), width="stretch")
    st.subheader("Drill down: month, then day, then orders")
    months = sorted(active.order_date.dt.strftime("%Y-%m").unique(), reverse=True)
    if months:
        m = st.selectbox("Month", months)
        in_month = active[active.order_date.dt.strftime("%Y-%m") == m]
        st.plotly_chart(px.bar(in_month.groupby("order_date").gallons.sum()), width="stretch")
        day = st.selectbox("Day", sorted(in_month.order_date.dt.date.unique(), reverse=True))
        st.dataframe(in_month[in_month.order_date.dt.date == day], hide_index=True, width="stretch")
        compare = active.groupby([active.order_date.dt.strftime("%Y-%m"), "area"]).gallons.sum().reset_index()
        st.plotly_chart(px.line(compare, x="order_date", y="gallons", color="area",
                                title="Monthly comparison by area"), width="stretch")
    else:
        st.write("No orders match the filters. Widen the date range or clear a filter.")

insights = []
if len(active):
    by_day = series.groupby(series.index.day_name()).mean()
    insights.append(f"Busiest weekday: {by_day.idxmax()} (about {by_day.max():.0f} gallons).")
    totals = active.groupby("area").gallons.sum()
    if len(totals):
        insights.append(f"Highest-demand area in this view: {totals.idxmax()} "
                        f"({totals.max() / totals.sum():.0%} of gallons with a known area).")
if ready:
    insights.append(f"{best} forecasts about {forecast:.0f} gallons today; the usual "
                    f"{today:%A} level is {same_day:.0f}.")
    insights.append(f"Most influential feature in the Random Forest: {importance.idxmax()}.")

actions = []
if len(overdue):
    actions.append(("High", f"Deliver {len(overdue)} overdue order(s) first and notify the customers."))
if ready and forecast > same_day * 1.1:
    actions.append(("High", "Demand is above usual: prepare extra filled containers and add a rider."))
elif ready and forecast < same_day * .9:
    actions.append(("Low", "Demand is below usual: fill fewer containers and schedule cleaning."))
elif ready:
    actions.append(("Normal", "Demand is near usual: keep the regular stock and riders."))
if len(active) and len(totals):
    actions.append(("Medium", f"Set a regular delivery schedule for {totals.idxmax()}."))

with tabs[4]:
    for text in insights:
        st.write("• " + text)
    st.caption("Forecasts are estimates and show patterns, not causes.")

with tabs[5]:
    for level, text in actions:
        show = {"High": st.error, "Medium": st.warning}.get(level, st.info)
        show(f"{level} priority: {text}")

with tabs[6]:
    lines = ["Water Delivery Demand Report", f"Date: {today}",
             "NOTE: Demo data, not real records." if st.session_state.demo else "",
             f"Orders in view: {len(view)}", f"Gallons: {int(active.gallons.sum())}",
             f"Paid sales: PHP {active[active.paid].amount.sum():,.0f}", "", "Insights", *insights,
             "", "Recommended actions", *[f"{lv}: {t}" for lv, t in actions]]
    st.download_button("Download PDF report", pdf_report(lines), "demand_report.pdf", "application/pdf")
    st.download_button("Download filtered CSV", view.to_csv(index=False), "filtered_orders.csv", "text/csv")
    st.download_button("Download all orders (backup)", orders.to_csv(index=False), "orders.csv", "text/csv")
