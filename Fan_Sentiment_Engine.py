# ============================================================
# ⚽ FOOTBALL FAN SENTIMENT & SOCIAL LISTENING ENGINE
#    Al Ahly SC Match — Complete Single-Cell Colab Script
# ============================================================

# ── 0. INSTALL & IMPORT ─────────────────────────────────────
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "nltk", "plotly", "--quiet"])

import re, random, string
import pandas as pd
import numpy as np
import nltk
import plotly.graph_objects as go
from plotly.subplots import make_subplots

nltk.download("vader_lexicon", quiet=True)
from nltk.sentiment.vader import SentimentIntensityAnalyzer

random.seed(42)
np.random.seed(42)

# ── STEP 1 ─────────────────────────────────────────────────
# SIMULATE SOCIAL MEDIA DATA
# ───────────────────────────────────────────────────────────

TOPICS = ["Coach", "Referee", "Players", "Tactics"]

# Seed sentences per topic × sentiment bucket
TEMPLATES = {
    "Coach": {
        "positive": [
            "Mosimane is a genius, that substitution changed the entire game! 🔴⚫ #AlAhly",
            "The coach's game plan was absolutely brilliant tonight! Well done #AlAhly",
            "What a tactical masterclass from the boss. Pure class! 🏆 @AlAhlyEng",
            "Coach read the game perfectly, best decision to bring on the second striker #AlAhlyWin",
            "Incredible coaching, the team was so well drilled today! #CAFChampions",
        ],
        "negative": [
            "Why did he substitute our best striker at 70 mins?? Terrible call #AlAhly 😡",
            "The coach has NO idea what he's doing with these formations. Awful tactics tonight",
            "Another bad lineup choice. Starting lineup looked like a training session @AlAhlyEng",
            "I'm done defending this coach. Three bad games in a row. #AlAhly #Disappointed",
            "The substitutions were way too late, we nearly lost because of that #AlAhly",
        ],
        "neutral": [
            "Coach held his post-match press conference, defending the 4-3-3 formation #AlAhly",
            "Pre-match report: coach hinted at rotation for key players tonight #AlAhly",
            "The manager confirmed lineup an hour before kickoff via official channels #AlAhly",
        ],
    },
    "Referee": {
        "positive": [
            "Fair officiating tonight, ref let the game flow — that's how football should be played #AlAhly",
            "No complaints about the referee tonight, clean and consistent calls #AlAhly",
            "VAR actually worked correctly today for once. Justice served! #AlAhly ✅",
        ],
        "negative": [
            "That penalty call was ROBBERY. Clear dive and the ref fell for it 😤 #AlAhly",
            "How is that not a red card?! Their defender elbowed our player right in the face #AlAhly",
            "The referee is clearly biased. Three offside calls were wrong, check the replays #AlAhly",
            "Absolutely scandalous officiating. CAF needs to sort this out NOW #AlAhly #Corrupt",
            "That disallowed goal was 100% legal. Ref stole 2 points from us tonight 😡 #AlAhly",
            "No VAR review for that blatant handball in the box? Unacceptable #AlAhly",
            "Referee gave them 6 minutes of stoppage time when 3 was shown. Total fix #AlAhly",
            "I've never seen refereeing this bad in a #CAFChampions match. Disgraceful",
            "How many fouls on our players before someone gets booked?? #AlAhly #Frustrated",
            "The referee cost us this match. Pure and simple. #AlAhly 😠",
        ],
        "neutral": [
            "Referee shown a yellow card to two players from both sides — game is tense #AlAhly",
            "VAR is being checked for the penalty incident, waiting on the decision #AlAhly",
            "Referee blows for half time with the score still level #AlAhly",
        ],
    },
    "Players": {
        "positive": [
            "Salah is in the form of his life right now! That goal was STUNNING 🔴⚫🏆 #AlAhly",
            "Taher Mohamed Taher absolutely bossed the midfield tonight. What a player! #AlAhly",
            "Striker scored from an impossible angle. Pure instinct, world class! #AlAhly ⚽",
            "Our captain played with the heart of a lion tonight! So proud #AlAhly 🦁",
            "Every single player gave 100% today. Team effort at its finest! #AlAhlyFamily",
            "The keeper made 4 world-class saves. He's the real MVP tonight #AlAhly 🧤",
            "Back-to-back goals from the striker — this guy is ELITE #AlAhly 🔥",
            "The young winger was unplayable tonight. Future of African football right there #AlAhly",
            "Ali Maaloul bombing down the left flank all game — endless energy! #AlAhly",
            "Hossam Hassan's passing range is something else. Incredible vision #AlAhly 💫",
        ],
        "negative": [
            "Our striker wasted 3 one-on-one chances tonight. Shocking finishing 😤 #AlAhly",
            "The defensive line was all over the place in the second half. Very worrying #AlAhly",
            "Why does our midfielder give the ball away every 5 minutes?! #AlAhly",
            "The winger disappeared completely after the 30th minute #AlAhly #Frustrating",
            "Worst performance of the season from our number 9. Needs to be dropped #AlAhly",
        ],
        "neutral": [
            "Player ratings after tonight: keeper 8/10, defense 6/10, midfield 7/10 #AlAhly",
            "Confirmed: three first-team players are carrying knocks ahead of next fixture #AlAhly",
            "Lineup announced — two changes from last week's starting eleven #AlAhly",
        ],
    },
    "Tactics": {
        "positive": [
            "The high press was suffocating for the opposition tonight. Brilliant gameplan #AlAhly 🏆",
            "Switching to a back three in the second half was genius, completely changed the game #AlAhly",
            "The counter-attack strategy worked to perfection — three goals from transitions #AlAhly 🔥",
            "Set piece routine from a corner was beautifully rehearsed. Clinical execution #AlAhly",
            "Our pressing trap caught them offguard every time. Tactically perfect #AlAhly ⚽",
        ],
        "negative": [
            "Playing a high line against their pacy forwards was suicidal tactics 😡 #AlAhly",
            "Why are we playing long ball when we have quality passing players?! #AlAhly",
            "The 4-3-3 is not working. We've been overrun in midfield for three games now #AlAhly",
            "No width in our attack at all tonight, kept running into a packed box #AlAhly",
            "Our defensive shape in the second half was an absolute disaster #AlAhly 😤",
        ],
        "neutral": [
            "Expected formation tonight is 4-2-3-1 based on training reports #AlAhly",
            "Al Ahly switching to a more compact defensive shape after conceding #AlAhly",
            "Tactical analysis thread: how Al Ahly set up in the defensive third tonight 🧵 #AlAhly",
            "Formation stats: 57% possession, 14 shots, 6 on target for #AlAhly tonight",
        ],
    },
}

# Sentiment weights to create realistic distribution
SENTIMENT_WEIGHTS = {
    "Coach":   {"positive": 0.38, "negative": 0.38, "neutral": 0.24},
    "Referee": {"positive": 0.12, "negative": 0.68, "neutral": 0.20},
    "Players": {"positive": 0.55, "negative": 0.28, "neutral": 0.17},
    "Tactics": {"positive": 0.40, "negative": 0.42, "neutral": 0.18},
}

TWEET_COUNTS = {"Coach": 115, "Referee": 145, "Players": 155, "Tactics": 85}

def _mutate(text: str) -> str:
    """Add minor noise so repeated templates look like distinct tweets."""
    noise_prefixes = [
        "Just saw the replay — ", "Honestly, ", "Hot take: ",
        "Can't believe it but ", "Everyone's saying ", "My friend thinks ",
        "BREAKING: ", "Thread 🧵 ", "Live reaction: ", "",
    ]
    noise_suffixes = [
        " 😂", " 🤦", " 🙌", " 🔴⚫", " 💯", " smh", " lol",
        " facts.", " no cap.", " absolute scenes.", " 🏆", "",
    ]
    hashtag_extras = [
        " #CAFChampions", " #EgyptianPL", " #AlAhlyFC",
        " #Football", " #AfricanFootball", "",
    ]
    return (
        random.choice(noise_prefixes)
        + text
        + random.choice(noise_suffixes)
        + random.choice(hashtag_extras)
    )

rows = []
tweet_id = 1000
for topic, count in TWEET_COUNTS.items():
    weights = SENTIMENT_WEIGHTS[topic]
    buckets = random.choices(
        ["positive", "negative", "neutral"],
        weights=[weights["positive"], weights["negative"], weights["neutral"]],
        k=count,
    )
    for bucket in buckets:
        pool = TEMPLATES[topic][bucket]
        text = _mutate(random.choice(pool))
        likes = max(0, int(np.random.exponential(scale=80 if bucket == "negative" else 50)))
        rts   = max(0, int(np.random.exponential(scale=30 if bucket == "negative" else 18)))
        rows.append({
            "Tweet_ID":  tweet_id,
            "Text":      text,
            "Likes":     likes,
            "Retweets":  rts,
            "Topic_Tag": topic,
        })
        tweet_id += 1

df = pd.DataFrame(rows).sample(frac=1, random_state=42).reset_index(drop=True)
print(f"✅ Step 1 complete — {len(df)} tweets generated across {df['Topic_Tag'].nunique()} topics.")

# ── STEP 2 ─────────────────────────────────────────────────
# NLP PIPELINE
# ───────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    text = re.sub(r"http\S+|www\.\S+", "", text)          # URLs
    text = re.sub(r"@\w+", "", text)                       # @mentions
    text = re.sub(r"#\w+", "", text)                       # #hashtags
    text = re.sub(r"[^\w\s]", " ", text)                   # special chars
    text = re.sub(r"\s+", " ", text).strip()               # extra spaces
    return text.lower()

sia = SentimentIntensityAnalyzer()

df["Clean_Text"]       = df["Text"].apply(clean_text)
df["Compound_Score"]   = df["Clean_Text"].apply(lambda t: sia.polarity_scores(t)["compound"])
df["Sentiment_Label"]  = df["Compound_Score"].apply(
    lambda s: "Positive" if s > 0.05 else ("Negative" if s < -0.05 else "Neutral")
)

print(f"✅ Step 2 complete — Sentiment distribution:\n{df['Sentiment_Label'].value_counts().to_string()}")

# ── STEP 3 ─────────────────────────────────────────────────
# PLOTLY VISUALIZATIONS
# ───────────────────────────────────────────────────────────

COLORS = {
    "Positive": "#22c55e",   # emerald green
    "Negative": "#ef4444",   # vivid red
    "Neutral":  "#94a3b8",   # slate
    "bg":       "rgba(0,0,0,0)",
    "grid":     "rgba(148,163,184,0.12)",
    "text":     "#e2e8f0",
    "subtext":  "#94a3b8",
}
FONT_FAMILY = "IBM Plex Sans, sans-serif"

BASE_LAYOUT = dict(
    paper_bgcolor=COLORS["bg"],
    plot_bgcolor=COLORS["bg"],
    font_family=FONT_FAMILY,
    font_color=COLORS["text"],
    margin=dict(l=20, r=20, t=50, b=20),
    legend=dict(
        bgcolor="rgba(15,23,42,0.6)",
        bordercolor="rgba(148,163,184,0.2)",
        borderwidth=1,
        font_size=12,
    ),
)

# ── Fig 1: Sentiment Donut ──────────────────────────────────
sentiment_counts = df["Sentiment_Label"].value_counts()
labels_order = ["Positive", "Negative", "Neutral"]
values_order = [sentiment_counts.get(l, 0) for l in labels_order]
colors_order = [COLORS[l] for l in labels_order]

fig_donut = go.Figure(go.Pie(
    labels=labels_order,
    values=values_order,
    hole=0.62,
    marker_colors=colors_order,
    textinfo="percent+label",
    textfont_size=13,
    hovertemplate="<b>%{label}</b><br>Tweets: %{value}<br>Share: %{percent}<extra></extra>",
    pull=[0.04, 0.04, 0],
))
fig_donut.update_layout(
    **BASE_LAYOUT,
    title=dict(text="Overall Match Sentiment Split", font_size=16, x=0.5, xanchor="center"),
    annotations=[dict(
        text=f"<b>{len(df)}</b><br><span style='font-size:11px'>tweets</span>",
        font_size=18, font_color=COLORS["text"],
        showarrow=False, x=0.5, y=0.5, xanchor="center", yanchor="middle",
    )],
)

# ── Fig 2: Avg Sentiment by Topic ──────────────────────────
topic_sent = (
    df.groupby(["Topic_Tag", "Sentiment_Label"])
    .size()
    .reset_index(name="Count")
)
all_topics = df["Topic_Tag"].unique()

fig_bar = go.Figure()
for label in ["Positive", "Negative", "Neutral"]:
    sub = topic_sent[topic_sent["Sentiment_Label"] == label]
    topic_map = dict(zip(sub["Topic_Tag"], sub["Count"]))
    fig_bar.add_trace(go.Bar(
        name=label,
        x=all_topics,
        y=[topic_map.get(t, 0) for t in all_topics],
        marker_color=COLORS[label],
        hovertemplate="<b>%{x}</b> — " + label + "<br>Tweets: %{y}<extra></extra>",
    ))
fig_bar.update_layout(
    **BASE_LAYOUT,
    title=dict(text="Tweet Volume by Topic & Sentiment", font_size=16, x=0.5, xanchor="center"),
    barmode="group",
    bargap=0.25,
    bargroupgap=0.08,
    xaxis=dict(gridcolor=COLORS["grid"], title="Topic"),
    yaxis=dict(gridcolor=COLORS["grid"], title="Number of Tweets"),
)

# ── Fig 3: Engagement vs. Sentiment Scatter ────────────────
label_color_map = df["Sentiment_Label"].map(COLORS)

fig_scatter = go.Figure()
for label in ["Positive", "Negative", "Neutral"]:
    mask = df["Sentiment_Label"] == label
    sub  = df[mask]
    fig_scatter.add_trace(go.Scatter(
        x=sub["Compound_Score"],
        y=sub["Likes"],
        mode="markers",
        name=label,
        marker=dict(
            size=np.clip(sub["Retweets"] / 3 + 5, 5, 40),
            color=COLORS[label],
            opacity=0.72,
            line=dict(width=0.5, color="rgba(255,255,255,0.2)"),
        ),
        customdata=np.stack([sub["Retweets"], sub["Topic_Tag"]], axis=-1),
        hovertemplate=(
            "<b>%{customdata[1]}</b><br>"
            "Sentiment Score: %{x:.3f}<br>"
            "Likes: %{y}<br>"
            "Retweets: %{customdata[0]}<extra></extra>"
        ),
    ))
fig_scatter.update_layout(
    **BASE_LAYOUT,
    title=dict(text="Engagement vs. Sentiment  (bubble size = Retweets)", font_size=16, x=0.5, xanchor="center"),
    xaxis=dict(
        title="Sentiment Score", range=[-1.05, 1.05],
        gridcolor=COLORS["grid"], zeroline=True,
        zerolinecolor="rgba(148,163,184,0.35)", zerolinewidth=1.5,
    ),
    yaxis=dict(title="Likes", gridcolor=COLORS["grid"]),
)

print("✅ Step 3 complete — 3 Plotly figures built.")

# ── STEP 4 ─────────────────────────────────────────────────
# ASSEMBLE DASHBOARD HTML & DOWNLOAD
# ───────────────────────────────────────────────────────────

# ── KPI Calculations ───────────────────────────────────────
total_tweets     = len(df)
avg_compound     = df["Compound_Score"].mean()
pos_pct          = (df["Sentiment_Label"] == "Positive").mean() * 100
neg_pct          = (df["Sentiment_Label"] == "Negative").mean() * 100

if avg_compound >= 0.35:
    overall_label, overall_color = "🔥 Highly Positive", "#22c55e"
elif avg_compound >= 0.05:
    overall_label, overall_color = "😊 Mildly Positive", "#86efac"
elif avg_compound <= -0.35:
    overall_label, overall_color = "😡 Highly Negative", "#ef4444"
elif avg_compound <= -0.05:
    overall_label, overall_color = "😞 Mildly Negative", "#fca5a5"
else:
    overall_label, overall_color = "😐 Neutral", "#94a3b8"

# Most controversial = topic with highest share of Negative tweets
controversy = (
    df[df["Sentiment_Label"] == "Negative"]
    .groupby("Topic_Tag").size()
    / df.groupby("Topic_Tag").size()
).sort_values(ascending=False)
most_controversial_topic = controversy.idxmax()
controversy_pct = controversy.max() * 100

# Highest engagement tweet
top_tweet_row = df.loc[df["Likes"].idxmax()]
top_tweet_text = top_tweet_row["Text"][:110] + ("…" if len(top_tweet_row["Text"]) > 110 else "")
top_tweet_likes = int(top_tweet_row["Likes"])
top_tweet_rts   = int(top_tweet_row["Retweets"])

# ── Plotly → HTML fragments ────────────────────────────────
plotly_cdn = '<script src="https://cdn.plot.ly/plotly-latest.min.js"></script>'

html_donut   = fig_donut.to_html(full_html=False, include_plotlyjs=False)
html_bar     = fig_bar.to_html(full_html=False, include_plotlyjs=False)
html_scatter = fig_scatter.to_html(full_html=False, include_plotlyjs=False)

# ── Full Dashboard HTML ────────────────────────────────────
dashboard_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>Al Ahly SC — Fan Sentiment Dashboard</title>
{plotly_cdn}
<link rel="preconnect" href="https://fonts.googleapis.com"/>
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@300;400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap" rel="stylesheet"/>
<style>
  *, *::before, *::after {{ box-sizing: border-box; margin: 0; padding: 0; }}

  :root {{
    --bg-deep:    #040d1a;
    --bg-panel:   #0b1628;
    --bg-card:    #0f1e36;
    --border:     rgba(148,163,184,0.14);
    --accent:     #3b82f6;
    --accent-glow:rgba(59,130,246,0.25);
    --text:       #e2e8f0;
    --subtext:    #94a3b8;
    --green:      #22c55e;
    --red:        #ef4444;
    --slate:      #94a3b8;
    --font:       'IBM Plex Sans', sans-serif;
    --mono:       'IBM Plex Mono', monospace;
  }}

  body {{
    background: var(--bg-deep);
    color: var(--text);
    font-family: var(--font);
    min-height: 100vh;
    overflow-x: hidden;
  }}

  /* ── Starfield bg ── */
  body::before {{
    content: '';
    position: fixed; inset: 0; z-index: 0; pointer-events: none;
    background:
      radial-gradient(ellipse 80% 60% at 10% 0%, rgba(59,130,246,0.10) 0%, transparent 60%),
      radial-gradient(ellipse 60% 50% at 90% 100%, rgba(34,197,94,0.07) 0%, transparent 55%),
      radial-gradient(ellipse 40% 40% at 50% 50%, rgba(239,68,68,0.04) 0%, transparent 60%);
  }}

  /* ── Layout ── */
  .page {{ position: relative; z-index: 1; max-width: 1280px; margin: 0 auto; padding: 32px 24px 64px; }}

  /* ── Header ── */
  header {{
    display: flex; align-items: center; justify-content: space-between;
    margin-bottom: 36px; padding-bottom: 20px;
    border-bottom: 1px solid var(--border);
  }}
  .header-left h1 {{
    font-size: 1.55rem; font-weight: 700; letter-spacing: -0.02em;
    background: linear-gradient(90deg, #e2e8f0 0%, #94a3b8 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  }}
  .header-left .subtitle {{
    font-size: 0.8rem; color: var(--subtext); margin-top: 4px;
    font-family: var(--mono);
  }}
  .badge {{
    display: inline-flex; align-items: center; gap: 6px;
    background: rgba(59,130,246,0.12); border: 1px solid rgba(59,130,246,0.3);
    color: #93c5fd; font-size: 0.75rem; font-family: var(--mono);
    padding: 5px 12px; border-radius: 20px;
  }}
  .badge::before {{ content: '●'; color: var(--green); animation: pulse 2s infinite; }}
  @keyframes pulse {{ 0%,100%{{opacity:1}} 50%{{opacity:0.3}} }}

  /* ── KPI Row ── */
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 16px; margin-bottom: 28px;
  }}
  .kpi-card {{
    background: linear-gradient(135deg, var(--bg-card) 0%, rgba(15,30,54,0.7) 100%);
    border: 1px solid var(--border);
    border-radius: 14px; padding: 20px 22px;
    backdrop-filter: blur(12px);
    transition: border-color .25s, transform .2s;
    position: relative; overflow: hidden;
  }}
  .kpi-card::after {{
    content: '';
    position: absolute; top: 0; left: 0; right: 0; height: 2px;
    background: var(--kpi-accent, var(--accent));
    border-radius: 14px 14px 0 0;
    opacity: 0.85;
  }}
  .kpi-card:hover {{ transform: translateY(-3px); border-color: rgba(148,163,184,0.28); }}
  .kpi-label {{ font-size: 0.72rem; color: var(--subtext); text-transform: uppercase; letter-spacing: 0.08em; font-weight: 500; }}
  .kpi-value {{ font-size: 1.9rem; font-weight: 700; margin: 8px 0 4px; color: var(--kpi-accent, var(--text)); line-height: 1; }}
  .kpi-sub   {{ font-size: 0.75rem; color: var(--subtext); font-family: var(--mono); }}

  /* ── Top Tweet ── */
  .top-tweet {{
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-left: 3px solid var(--accent);
    border-radius: 12px; padding: 16px 20px;
    margin-bottom: 28px;
    display: flex; gap: 16px; align-items: flex-start;
  }}
  .tweet-icon {{ font-size: 1.4rem; margin-top: 2px; flex-shrink: 0; }}
  .tweet-meta {{ font-size: 0.72rem; color: var(--subtext); margin-top: 6px; font-family: var(--mono); }}
  .tweet-text {{ font-size: 0.9rem; line-height: 1.55; color: var(--text); }}

  /* ── Charts Grid ── */
  .charts-grid {{
    display: grid;
    grid-template-columns: 1fr 1.6fr;
    gap: 20px; margin-bottom: 20px;
  }}
  .chart-full {{ grid-column: 1 / -1; }}
  .chart-card {{
    background: linear-gradient(145deg, var(--bg-card) 0%, rgba(11,22,40,0.85) 100%);
    border: 1px solid var(--border);
    border-radius: 16px; padding: 20px 16px 10px;
    backdrop-filter: blur(10px);
    transition: border-color .25s;
  }}
  .chart-card:hover {{ border-color: rgba(148,163,184,0.25); }}
  .chart-title {{
    font-size: 0.8rem; font-weight: 600; color: var(--subtext);
    text-transform: uppercase; letter-spacing: 0.07em; margin-bottom: 12px;
    padding-left: 4px;
  }}
  .chart-card > div {{ width: 100% !important; }}

  /* ── Divider ── */
  hr {{ border: none; border-top: 1px solid var(--border); margin: 8px 0 20px; }}

  /* ── Footer ── */
  footer {{
    text-align: center; padding-top: 24px;
    border-top: 1px solid var(--border);
    font-size: 0.72rem; color: var(--subtext); font-family: var(--mono);
  }}

  /* ── Scrollbar ── */
  ::-webkit-scrollbar {{ width: 6px; }}
  ::-webkit-scrollbar-track {{ background: var(--bg-deep); }}
  ::-webkit-scrollbar-thumb {{ background: rgba(148,163,184,0.25); border-radius: 3px; }}
</style>
</head>
<body>
<div class="page">

  <!-- HEADER -->
  <header>
    <div class="header-left">
      <h1>⚽ Al Ahly SC — Fan Sentiment Engine</h1>
      <div class="subtitle">Social Listening · NLP Analysis · VADER Sentiment · {total_tweets} Tweets Processed</div>
    </div>
    <div class="badge">LIVE ANALYSIS</div>
  </header>

  <!-- KPI CARDS -->
  <div class="kpi-grid">

    <div class="kpi-card" style="--kpi-accent:#3b82f6">
      <div class="kpi-label">Tweets Analyzed</div>
      <div class="kpi-value" style="color:#93c5fd">{total_tweets:,}</div>
      <div class="kpi-sub">across 4 topics</div>
    </div>

    <div class="kpi-card" style="--kpi-accent:{overall_color}">
      <div class="kpi-label">Overall Match Sentiment</div>
      <div class="kpi-value" style="color:{overall_color};font-size:1.35rem">{overall_label}</div>
      <div class="kpi-sub">avg compound score: {avg_compound:+.3f}</div>
    </div>

    <div class="kpi-card" style="--kpi-accent:#ef4444">
      <div class="kpi-label">Most Controversial Topic</div>
      <div class="kpi-value" style="color:#fca5a5;font-size:1.45rem">🔥 {most_controversial_topic}</div>
      <div class="kpi-sub">{controversy_pct:.0f}% negative tweet share</div>
    </div>

    <div class="kpi-card" style="--kpi-accent:#22c55e">
      <div class="kpi-label">Positive vs Negative</div>
      <div class="kpi-value" style="color:#22c55e;font-size:1.45rem">{pos_pct:.0f}% / {neg_pct:.0f}%</div>
      <div class="kpi-sub">positive / negative ratio</div>
    </div>

  </div>

  <!-- TOP TWEET -->
  <div class="top-tweet">
    <div class="tweet-icon">🔥</div>
    <div>
      <div class="tweet-text">"{top_tweet_text}"</div>
      <div class="tweet-meta">Most Engaged Tweet &nbsp;·&nbsp; ❤️ {top_tweet_likes:,} likes &nbsp;·&nbsp; 🔁 {top_tweet_rts:,} retweets</div>
    </div>
  </div>

  <!-- CHARTS ROW 1 -->
  <div class="charts-grid">

    <div class="chart-card">
      <div class="chart-title">Sentiment Distribution</div>
      {html_donut}
    </div>

    <div class="chart-card">
      <div class="chart-title">Sentiment by Topic</div>
      {html_bar}
    </div>

  </div>

  <!-- CHARTS ROW 2 -->
  <div class="charts-grid">
    <div class="chart-card chart-full">
      <div class="chart-title">Engagement vs. Sentiment (bubble size = Retweets)</div>
      {html_scatter}
    </div>
  </div>

  <!-- FOOTER -->
  <footer>
    Built with Python · VADER NLP · Plotly &nbsp;|&nbsp; Al Ahly SC Social Listening Engine &nbsp;|&nbsp;
    Data: synthetic simulation of {total_tweets} fan tweets
  </footer>

</div>
</body>
</html>
"""

# ── Save & Download ────────────────────────────────────────
output_path = "Fan_Sentiment_Dashboard.html"
with open(output_path, "w", encoding="utf-8") as f:
    f.write(dashboard_html)

print(f"✅ Step 4 complete — Dashboard saved as '{output_path}'")
print(f"   File size: {len(dashboard_html) / 1024:.1f} KB")

# Auto-download in Google Colab
try:
    from google.colab import files
    files.download(output_path)
    print("⬇️  Download triggered — check your browser's download bar.")
except ImportError:
    print("ℹ️  Not running in Colab — open 'Fan_Sentiment_Dashboard.html' locally.")

print("\n" + "="*60)
print("🏆  Al Ahly Fan Sentiment Engine — Pipeline Complete!")
print("="*60)
print(f"  Total Tweets   : {total_tweets}")
print(f"  Avg Sentiment  : {avg_compound:+.4f}  →  {overall_label}")
print(f"  Hot Topic      : {most_controversial_topic} ({controversy_pct:.1f}% negative)")
print(f"  Positive Share : {pos_pct:.1f}%")
print(f"  Negative Share : {neg_pct:.1f}%")
print("="*60)
