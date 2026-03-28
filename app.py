"""
Azure AI Real-Time Sentiment Analysis Dashboard
Resume Project #1 — Sai Bharghava Kumar Yidupuganti
Stack: Python, Plotly Dash, Pandas, Simulated Azure Text Analytics
"""

import dash
from dash import dcc, html, Input, Output, dash_table
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

# ── Simulate Azure Text Analytics Results ──────────────────────────────────────
random.seed(42)
np.random.seed(42)

CATEGORIES = ["Product Review", "Customer Support", "Social Media", "Survey Response", "Email Feedback"]
SAMPLE_TEXTS = {
    "positive": [
        "Absolutely love this product! It exceeded all my expectations.",
        "The customer service team was incredibly helpful and responsive.",
        "Best purchase I've made this year. Highly recommend to everyone!",
        "Seamless experience from start to finish. Very impressed.",
        "The quality is outstanding and delivery was super fast.",
    ],
    "negative": [
        "Terrible experience. The product broke after just two days.",
        "Customer support was unhelpful and kept me on hold for hours.",
        "Very disappointed. Not worth the money at all.",
        "Product doesn't match the description. Requesting a full refund.",
        "The worst service I have ever encountered. Never coming back.",
    ],
    "neutral": [
        "Product arrived as described. Standard quality for the price.",
        "Delivery took the expected time. Nothing special to mention.",
        "The item is okay. Does what it's supposed to do.",
        "Average performance. Neither impressed nor disappointed.",
        "Received the order. Will update after more use.",
    ],
}
KEYWORDS = {
    "positive": ["great", "excellent", "love", "outstanding", "helpful", "fast", "best", "amazing"],
    "negative": ["terrible", "broken", "disappointed", "refund", "horrible", "worst", "bad", "unhelpful"],
    "neutral":  ["okay", "average", "standard", "expected", "normal", "received", "arrived"],
}


def generate_records(n=10_000):
    """Generate simulated records similar to Azure Text Analytics output."""
    start = datetime(2024, 1, 1)
    end   = datetime(2024, 12, 31)
    records = []
    for i in range(n):
        label = random.choices(["positive", "negative", "neutral"], weights=[0.45, 0.30, 0.25])[0]
        score = (
            round(random.uniform(0.70, 0.99), 4) if label == "positive" else
            round(random.uniform(0.01, 0.30), 4) if label == "negative" else
            round(random.uniform(0.35, 0.65), 4)
        )
        ts = start + timedelta(seconds=random.randint(0, int((end - start).total_seconds())))
        records.append({
            "id":          i + 1,
            "timestamp":   ts,
            "date":        ts.date(),
            "month":       ts.strftime("%b %Y"),
            "category":    random.choice(CATEGORIES),
            "sentiment":   label,
            "score":       score,
            "text":        random.choice(SAMPLE_TEXTS[label]),
            "key_phrases": ", ".join(random.sample(KEYWORDS[label], k=min(3, len(KEYWORDS[label])))),
        })
    return pd.DataFrame(records)


df = generate_records(10_000)
df["month_dt"] = pd.to_datetime(df["month"], format="%b %Y")
months_sorted = df.sort_values("month_dt")["month"].unique().tolist()

# ── Dash App ───────────────────────────────────────────────────────────────────
app = dash.Dash(__name__, title="Sentiment Analysis Dashboard")

COLORS = {
    "positive": "#10b981",
    "negative": "#ef4444",
    "neutral":  "#f59e0b",
    "bg":       "#0f172a",
    "card":     "#1e293b",
    "text":     "#f1f5f9",
    "muted":    "#94a3b8",
    "accent":   "#3b82f6",
}

card_style = {
    "background": COLORS["card"],
    "borderRadius": "12px",
    "padding": "20px",
    "marginBottom": "16px",
    "border": "1px solid #334155",
}

app.layout = html.Div(
    style={"background": COLORS["bg"], "minHeight": "100vh", "fontFamily": "Segoe UI, sans-serif", "color": COLORS["text"], "padding": "24px"},
    children=[
        # Header
        html.Div([
            html.H1("Azure AI · Sentiment Analysis Dashboard", style={"fontSize": "26px", "fontWeight": "700", "margin": "0", "color": "#e2e8f0"}),
            html.P("Real-time pipeline · 10,000 records · Azure Text Analytics (simulated)", style={"color": COLORS["muted"], "margin": "4px 0 0 0", "fontSize": "13px"}),
        ], style={**card_style, "marginBottom": "20px"}),

        # Filters Row
        html.Div([
            html.Div([
                html.Label("Category", style={"color": COLORS["muted"], "fontSize": "12px", "fontWeight": "600", "marginBottom": "6px", "display": "block"}),
                dcc.Dropdown(
                    id="category-filter",
                    options=[{"label": "All Categories", "value": "ALL"}] + [{"label": c, "value": c} for c in CATEGORIES],
                    value="ALL",
                    clearable=False,
                    style={"background": "#0f172a", "color": "#000"},
                ),
            ], style={"flex": "1", "marginRight": "16px"}),
            html.Div([
                html.Label("Sentiment", style={"color": COLORS["muted"], "fontSize": "12px", "fontWeight": "600", "marginBottom": "6px", "display": "block"}),
                dcc.Dropdown(
                    id="sentiment-filter",
                    options=[{"label": "All", "value": "ALL"}, {"label": "Positive", "value": "positive"},
                             {"label": "Negative", "value": "negative"}, {"label": "Neutral", "value": "neutral"}],
                    value="ALL",
                    clearable=False,
                    style={"background": "#0f172a"},
                ),
            ], style={"flex": "1", "marginRight": "16px"}),
            html.Div([
                html.Label("Month Range", style={"color": COLORS["muted"], "fontSize": "12px", "fontWeight": "600", "marginBottom": "6px", "display": "block"}),
                dcc.RangeSlider(
                    id="month-slider",
                    min=0, max=len(months_sorted) - 1,
                    value=[0, len(months_sorted) - 1],
                    marks={i: {"label": months_sorted[i][:3], "style": {"color": COLORS["muted"], "fontSize": "10px"}}
                           for i in range(0, len(months_sorted), 2)},
                    tooltip={"placement": "bottom"},
                ),
            ], style={"flex": "3"}),
        ], style={**card_style, "display": "flex", "alignItems": "center"}),

        # KPI Cards
        html.Div(id="kpi-cards", style={"display": "grid", "gridTemplateColumns": "repeat(4,1fr)", "gap": "16px", "marginBottom": "16px"}),

        # Charts Row 1
        html.Div([
            html.Div([dcc.Graph(id="trend-chart", config={"displayModeBar": False})],
                     style={**card_style, "flex": "2", "marginRight": "16px", "marginBottom": "0"}),
            html.Div([dcc.Graph(id="donut-chart", config={"displayModeBar": False})],
                     style={**card_style, "flex": "1", "marginBottom": "0"}),
        ], style={"display": "flex", "marginBottom": "16px"}),

        # Charts Row 2
        html.Div([
            html.Div([dcc.Graph(id="score-hist", config={"displayModeBar": False})],
                     style={**card_style, "flex": "1", "marginRight": "16px", "marginBottom": "0"}),
            html.Div([dcc.Graph(id="category-bar", config={"displayModeBar": False})],
                     style={**card_style, "flex": "1", "marginBottom": "0"}),
        ], style={"display": "flex", "marginBottom": "16px"}),

        # Sample Records Table
        html.Div([
            html.H3("Sample Records", style={"marginTop": "0", "marginBottom": "12px", "fontSize": "15px", "color": COLORS["muted"]}),
            html.Div(id="records-table"),
        ], style=card_style),
    ],
)


def filter_df(category, sentiment, month_range):
    sel_months = months_sorted[month_range[0]: month_range[1] + 1]
    d = df[df["month"].isin(sel_months)]
    if category != "ALL":
        d = d[d["category"] == category]
    if sentiment != "ALL":
        d = d[d["sentiment"] == sentiment]
    return d


@app.callback(
    Output("kpi-cards", "children"),
    Output("trend-chart", "figure"),
    Output("donut-chart", "figure"),
    Output("score-hist", "figure"),
    Output("category-bar", "figure"),
    Output("records-table", "children"),
    Input("category-filter", "value"),
    Input("sentiment-filter", "value"),
    Input("month-slider", "value"),
)
def update_all(category, sentiment, month_range):
    d = filter_df(category, sentiment, month_range)
    total    = len(d)
    pos_pct  = round(len(d[d["sentiment"] == "positive"]) / max(total, 1) * 100, 1)
    neg_pct  = round(len(d[d["sentiment"] == "negative"]) / max(total, 1) * 100, 1)
    avg_sc   = round(d["score"].mean(), 3) if total else 0

    def kpi(label, value, color):
        return html.Div([
            html.P(label, style={"color": COLORS["muted"], "fontSize": "12px", "margin": "0 0 6px 0", "fontWeight": "600"}),
            html.H2(str(value), style={"margin": "0", "fontSize": "28px", "fontWeight": "700", "color": color}),
        ], style={**card_style, "marginBottom": "0"})

    kpis = [
        kpi("Total Records", f"{total:,}", COLORS["accent"]),
        kpi("Positive %",    f"{pos_pct}%", COLORS["positive"]),
        kpi("Negative %",    f"{neg_pct}%", COLORS["negative"]),
        kpi("Avg Score",     avg_sc, COLORS["neutral"]),
    ]

    # Trend chart
    trend = d.groupby(["month_dt", "month", "sentiment"]).size().reset_index(name="count")
    trend = trend.sort_values("month_dt")
    trend_fig = go.Figure()
    for sent, col in [("positive", COLORS["positive"]), ("negative", COLORS["negative"]), ("neutral", COLORS["neutral"])]:
        sub = trend[trend["sentiment"] == sent]
        trend_fig.add_trace(go.Scatter(x=sub["month"], y=sub["count"], name=sent.capitalize(),
                                       mode="lines+markers", line=dict(color=col, width=2),
                                       marker=dict(size=5)))
    trend_fig.update_layout(title="Monthly Sentiment Trend", plot_bgcolor=COLORS["card"],
                            paper_bgcolor=COLORS["card"], font_color=COLORS["text"],
                            legend=dict(bgcolor="rgba(0,0,0,0)"), margin=dict(l=40, r=20, t=40, b=40),
                            xaxis=dict(gridcolor="#334155"), yaxis=dict(gridcolor="#334155"))

    # Donut
    counts = d["sentiment"].value_counts()
    donut_fig = go.Figure(go.Pie(
        labels=counts.index.str.capitalize(), values=counts.values,
        hole=0.6,
        marker=dict(colors=[COLORS.get(l.lower(), "#888") for l in counts.index]),
    ))
    donut_fig.update_layout(title="Distribution", plot_bgcolor=COLORS["card"],
                            paper_bgcolor=COLORS["card"], font_color=COLORS["text"],
                            showlegend=True, legend=dict(bgcolor="rgba(0,0,0,0)"),
                            margin=dict(l=10, r=10, t=40, b=10))

    # Score histogram
    hist_fig = px.histogram(d, x="score", nbins=40, color="sentiment",
                            color_discrete_map={"positive": COLORS["positive"],
                                                "negative": COLORS["negative"],
                                                "neutral":  COLORS["neutral"]},
                            title="Score Distribution")
    hist_fig.update_layout(plot_bgcolor=COLORS["card"], paper_bgcolor=COLORS["card"],
                           font_color=COLORS["text"], margin=dict(l=40, r=20, t=40, b=40),
                           xaxis=dict(gridcolor="#334155"), yaxis=dict(gridcolor="#334155"),
                           bargap=0.05)

    # Category bar
    cat_sent = d.groupby(["category", "sentiment"]).size().reset_index(name="count")
    bar_fig = px.bar(cat_sent, x="category", y="count", color="sentiment",
                     color_discrete_map={"positive": COLORS["positive"],
                                         "negative": COLORS["negative"],
                                         "neutral":  COLORS["neutral"]},
                     barmode="stack", title="Sentiment by Category")
    bar_fig.update_layout(plot_bgcolor=COLORS["card"], paper_bgcolor=COLORS["card"],
                          font_color=COLORS["text"], margin=dict(l=40, r=20, t=40, b=80),
                          xaxis=dict(gridcolor="#334155", tickangle=-20),
                          yaxis=dict(gridcolor="#334155"))

    # Table
    sample = d.sample(min(50, total))[["id", "timestamp", "category", "sentiment", "score", "text", "key_phrases"]].copy()
    sample["timestamp"] = sample["timestamp"].dt.strftime("%Y-%m-%d %H:%M")
    sample["score"] = sample["score"].round(4)
    sample = sample.sort_values("timestamp", ascending=False)

    table = dash_table.DataTable(
        data=sample.to_dict("records"),
        columns=[{"name": c.replace("_", " ").title(), "id": c} for c in sample.columns],
        style_table={"overflowX": "auto"},
        style_header={"backgroundColor": "#0f172a", "color": COLORS["muted"], "fontWeight": "600", "fontSize": "12px", "border": "1px solid #334155"},
        style_cell={"backgroundColor": COLORS["card"], "color": COLORS["text"], "fontSize": "12px",
                    "padding": "8px 12px", "border": "1px solid #1e293b", "textAlign": "left"},
        style_data_conditional=[
            {"if": {"filter_query": '{sentiment} = "positive"', "column_id": "sentiment"}, "color": COLORS["positive"]},
            {"if": {"filter_query": '{sentiment} = "negative"', "column_id": "sentiment"}, "color": COLORS["negative"]},
            {"if": {"filter_query": '{sentiment} = "neutral"',  "column_id": "sentiment"}, "color": COLORS["neutral"]},
        ],
        page_size=10,
    )
    return kpis, trend_fig, donut_fig, hist_fig, bar_fig, table


if __name__ == "__main__":
    app.run(debug=True, port=8050)
