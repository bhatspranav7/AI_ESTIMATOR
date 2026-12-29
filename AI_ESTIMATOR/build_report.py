import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
                                PageBreak, Image)

import os
F = os.path.join(matplotlib.get_data_path(), "fonts", "ttf") + os.sep   # DejaVu fonts bundled with matplotlib
pdfmetrics.registerFont(TTFont("DV", F + "DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("DVB", F + "DejaVuSans-Bold.ttf"))
pdfmetrics.registerFont(TTFont("DVM", F + "DejaVuSansMono.ttf"))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DVB", italic="DV", boldItalic="DVB")
INK, MUTED, BLUE, RULE, TINT = "#191919", "#666666", "#257de0", "#d9d9d9", "#f3f6fb"

# ------------------------------------------------------------------ results from the run
res = {r["question"][:2] if False else r["question"]: r for r in csv.DictReader(open("wakefit_results_empirical.csv"))}
order = sorted(res.values(), key=lambda r: int(r["demand_rank"]))
short = {"Which is the best mattress in India?": "Q1  Best mattress in India",
         "Which mattress is good for back pain?": "Q2  Good for back pain",
         "Is Wakefit better than Sleepwell?": "Q3  Wakefit vs Sleepwell",
         "Which mattress should I buy under Rs 20,000?": "Q4  Under Rs 20,000"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})
fig, ax = plt.subplots(figsize=(7.0, 1.7), dpi=220)
y = range(len(order))
sh = [float(r["estimated_demand_share_pct"]) for r in order]
lo = [float(r["share_p05"]) for r in order]; hi = [float(r["share_p95"]) for r in order]
ax.barh(y, sh, height=0.5, color=BLUE, zorder=2)
ax.hlines(y, lo, hi, color=INK, lw=1.0, zorder=3)
for i in y:
    ax.vlines([lo[i], hi[i]], i - 0.12, i + 0.12, color=INK, lw=1.0, zorder=3)
    ax.text(hi[i] + 1.2, i, f"{sh[i]:.1f}%", va="center", color=INK, fontsize=8)
ax.set_yticks(list(y)); ax.set_yticklabels([short[r["question"]] for r in order], color=INK)
ax.invert_yaxis(); ax.set_xlim(0, 75)
ax.set_xlabel("Share of search interest within the set (%); line = 90% interval (measurement noise)", color=MUTED)
ax.xaxis.grid(True, color="#e6e6e6", lw=0.6, zorder=0); ax.set_axisbelow(True)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(RULE)
ax.tick_params(axis="both", length=0, colors=MUTED)
ax.set_title("Google Trends, India, 12 months to 27 Dec 2026. Search proxy, not AI prompt counts.",
             loc="left", x=-0.28, fontsize=8.2, color=INK, fontweight="bold")
fig.tight_layout(pad=0.4)
fig.savefig("chart_empirical.png")

# ------------------------------------------------------------------ styles
def st(name, **kw):
    base = dict(fontName="DV", fontSize=8.2, leading=10.4, textColor=colors.HexColor(INK))
    base.update(kw)
    return ParagraphStyle(name, **base)

BODY = st("body", spaceAfter=2.5)
BUL = st("bul", leftIndent=9, bulletIndent=1, spaceAfter=1.1)
H = st("h", fontName="DVB", fontSize=9.6, leading=12, textColor=colors.HexColor("#0f4a96"),
       spaceBefore=5, spaceAfter=2.5)
TITLE = st("title", fontName="DVB", fontSize=15, leading=18)
SUB = st("sub", fontSize=8.3, textColor=colors.HexColor(MUTED), spaceAfter=3)
CELL = st("cell", fontSize=7.4, leading=9.1)
CELLB = st("cellb", fontName="DVB", fontSize=7.4, leading=9.1)
MONO = st("mono", fontName="DVM", fontSize=7.5, leading=10)
REF = st("ref", fontSize=6.6, leading=8.2, textColor=colors.HexColor(MUTED))
BOX = st("box", fontSize=7.2, leading=8.8, alignment=1)
NOTE = st("note", fontSize=7.4, leading=9.3, textColor=colors.HexColor(MUTED), spaceAfter=2)
P = Paragraph

def bullets(items):
    return [P(t, BUL, bulletText="\u2022") for t in items]

def grid(data, widths):
    rows = [[P(c, CELLB if i == 0 else CELL) for c in r] for i, r in enumerate(data)]
    t = Table(rows, colWidths=widths)
    t.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LINEBELOW", (0, 0), (-1, 0), 0.7, colors.HexColor(INK)),
        ("LINEBELOW", (0, 1), (-1, -1), 0.3, colors.HexColor(RULE)),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(TINT)),
        ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2),
        ("LEFTPADDING", (0, 0), (-1, -1), 3), ("RIGHTPADDING", (0, 0), (-1, -1), 3)]))
    return t

W = A4[0] - 30 * mm
s = []

# ================================================================== PAGE 1
s += [P("Estimating Relative AI Query Demand for Wakefit in India", TITLE),
      P("Technical assignment report \u00b7 Pranav S Bhat \u00b7 29 December 2026", SUB)]

s += [P("1. Problem statement", H),
      P("Wakefit wants to know how often people in India ask AI assistants such as ChatGPT, Gemini and Perplexity "
        "four mattress-buying questions each month. None of these platforms publishes prompt-level volumes, so "
        "absolute counts cannot be observed. This report presents the <b>AI Query Demand Estimator (AQDE)</b>, a "
        "reusable system that estimates the <b>relative</b> demand for any list of questions from search-based "
        "proxies. Every share in this report is a share of Google search interest, used as a proxy. None is a count "
        "of AI prompts, and the link between the two is an assumption that has not been tested here.", BODY)]

s += [P("2. Research and data sources", H),
      grid([
          ["Source", "Role in AQDE", "Status in this report"],
          ["Google Trends, India, web search [1]",
           "Relative search interest per question. Three batches of weekly data, 28 Dec 2025 to 27 Dec 2026, "
           "retrieved 29 Dec 2026",
           "<b>Observed.</b> The only signal behind the results. One retrieval; Trends is a sampled index."],
          ["Google Keyword Planner, India", "Monthly search-volume range per query",
           "<b>Not obtained</b> (needs a Google Ads account). No absolute volumes are reported."],
          ["Semrush India keyword database [2]",
           "Context for scale: \u201cmattress\u201d 246,000 to 301,000 and \u201cwakefit mattress\u201d 135,000 monthly "
           "searches (Oct and Nov 2025 snapshots)",
           "<b>Observed</b> third-party estimates for head terms. Not used in the scores."],
          ["OpenAI / NBER usage study [3]",
           "Finds that information-seeking use of ChatGPT is a close substitute for web search",
           "<b>Observed</b>, global and topic level. The basis for using search as a proxy."],
          ["Ahrefs AI prompt-volume method [4]", "Industry precedent for anchoring prompts to Google keyword volume",
           "Method reference only."],
          ["Platform disclosures [5][6]",
           "India had 100 million weekly ChatGPT users (Feb 2026); Gemini passed 1 billion monthly users worldwide (Aug 2026)",
           "<b>Observed</b> context. Not used in the scores."],
      ], [W * 0.22, W * 0.44, W * 0.34])]

s += [P("3. Proposed methodology", H)]
s += bullets([
    "<b>Expand.</b> Each question is mapped to equivalent search queries. This step was done by hand for this report; "
    "it is an input to the code, not automated by it.",
    "<b>Deduplicate.</b> Near-identical queries collapse into one group. A group listed under several questions is "
    "split between them by similarity, so no search is counted twice.",
    "<b>Measure.</b> Each group takes a Keyword Planner volume and/or a Trends value. Trends compares at most five "
    "terms and rescales every request, so all four questions were measured in one batch with broad-match terms "
    "that capture every phrasing containing the key words.",
    "<b>Combine.</b> Where both signals exist they are averaged in log space, weighted by the inverse of their error "
    "variance. In this report only Trends was available.",
    "<b>Normalise.</b> Shares are scaled to 100% within the set. A 10,000-draw simulation gives intervals and confidence.",
])

s += [P("4. System architecture", H)]
steps = ["Question list", "Expand (manual input)", "Deduplicate and assign", "Volume and Trends signals",
         "Combine (weights 1/\u03c3\u00b2)", "Normalise and simulate", "Score, share, rank, confidence"]
cells, widths = [], []
for i, t in enumerate(steps):
    cells.append(P(t, BOX)); widths.append((W - 6 * 5 * mm) / 7)
    if i < len(steps) - 1:
        cells.append(P("\u2192", BOX)); widths.append(5 * mm)
arch = Table([cells], colWidths=widths)
ts = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("TOPPADDING", (0, 0), (-1, -1), 4),
      ("BOTTOMPADDING", (0, 0), (-1, -1), 4), ("LEFTPADDING", (0, 0), (-1, -1), 2),
      ("RIGHTPADDING", (0, 0), (-1, -1), 2)]
for i in range(0, 13, 2):
    ts += [("BOX", (i, 0), (i, 0), 0.6, colors.HexColor(BLUE)), ("BACKGROUND", (i, 0), (i, 0), colors.HexColor(TINT))]
arch.setStyle(TableStyle(ts))
s += [arch, Spacer(1, 2),
      P("Code and data: github.com/bhatspranav7/AI_ESTIMATOR. aqde.py (estimator), run_wakefit.py (this analysis), test_aqde.py (8 unit tests), data/ (weekly Trends series).", NOTE)]

s += [P("5. Scoring formula", H)]
frows = [
    ("Group estimate", "v(g) = exp[ (w<sub>V</sub>\u00b7ln V(g) + w<sub>T</sub>\u00b7ln(\u03ba\u00b7T(g))) / (w<sub>V</sub> + w<sub>T</sub>) ],   w = 1/\u03c3\u00b2"),
    ("Search proxy", "D(q) = \u03a3<sub>g</sub> a(g,q) \u00b7 v(g)      [a = share of group g assigned to question q]"),
    ("Demand share", "S(q) = 100 \u00b7 D(q) / \u03a3 D      [sums to 100% by construction]"),
    ("Demand score", "R(q) = 100 \u00b7 D(q) / max D"),
]
formula = Table([[P(k, CELLB), P(v, MONO)] for k, v in frows], colWidths=[W * 0.16, W * 0.84])
formula.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(TINT)),
                             ("LEFTPADDING", (0, 0), (-1, -1), 6), ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                             ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
s += [formula, Spacer(1, 3)]
s += bullets([
    "<b>V</b> is search volume (geometric midpoint of a Keyword Planner range). <b>T</b> is the mean weekly Trends index. "
    "<b>\u03ba</b> converts Trends units to volume units; with no volume data \u03ba = 1 and it cancels out of the shares.",
    "<b>Error used here (\u03c3, log scale):</b> block-bootstrap standard error of each weekly series, plus 0.10 assumed for "
    "Trends' sampling variation. A term that Trends reports as 0 is set to half the detection limit with \u03c3 = 1.0.",
    "<b>Defaults when a series is not available (assumptions):</b> Keyword Planner range ln(high/low)/3.92; third-party "
    "volume 0.35; Trends 0.50; no data 1.00, with the set median as the prior.",
    "<b>Confidence.</b> High: the rank holds in at least 80% of draws, \u03c3 \u2264 0.35 and two independent signals. Medium: at "
    "least 60% and \u03c3 \u2264 0.60. Low: otherwise, below the detection limit, or the share changes more than threefold "
    "between term definitions.",
    "<b>Intent multipliers</b> (for example 1.3 for brand comparisons) are unmeasured assumptions. They are off in the "
    "headline results and appear only as a sensitivity scenario.",
])

s.append(PageBreak())

# ================================================================== PAGE 2
term = {"Which is the best mattress in India?": ("best mattress india", "51.4"),
        "Which mattress is good for back pain?": ("mattress back pain", "27.8"),
        "Is Wakefit better than Sleepwell?": ("wakefit sleepwell", "9.5"),
        "Which mattress should I buy under Rs 20,000?": ("mattress under 20000", "0 (below detection limit)")}
table = [["Question", "Trends term (broad match)", "Observed: mean weekly index",
          "Estimate: share (90% interval)", "Score", "Rank", "Confidence"]]
for r in order:
    qtext = r["question"].replace("Rs 20,000", "\u20b920,000")
    table.append([f"Q{list(term).index(r['question']) + 1}  {qtext}", term[r["question"]][0], term[r["question"]][1],
                  f"{float(r['estimated_demand_share_pct']):.1f}% ({float(r['share_p05']):.1f}\u2013{float(r['share_p95']):.1f})",
                  ("<1" if float(r['relative_demand_score_0_100']) < 1 else f"{int(float(r['relative_demand_score_0_100']) + 0.5)}"), r["demand_rank"], r["confidence"]])
s += [P("6. Comparative results for the four questions", H),
      grid(table, [W * 0.28, W * 0.15, W * 0.16, W * 0.17, W * 0.06, W * 0.06, W * 0.12]),
      Spacer(1, 2),
      P("The index column is observed data. Share, score, rank and confidence are estimates. Intervals cover measurement "
        "noise only; they do not cover the unverified assumption that search interest tracks AI query demand.", NOTE)]

s += [P("7. Demand visualization", H),
      Image("chart_empirical.png", width=W, height=W * 1.7 / 7.0)]

s += [P("8. Business insights for Wakefit", H)]
s += bullets([
    "<b>Category-level advice dominates.</b> The generic and back-pain questions hold about 89% of measured interest. "
    "Being the brand that AI answers recommend for these two is the larger opportunity.",
    "<b>Back pain is the steadier demand.</b> Interest in \u201cbest mattress India\u201d was 54% lower in the last 27 weeks "
    "than in the first 26, while back-pain interest fell 9%. Twelve months of data cannot separate seasonality from "
    "a lasting shift, so this is an observation, not an explanation.",
    "<b>The Sleepwell comparison is uncertain.</b> Its share is 10.7% on broad-match terms but 0.4% on the exact "
    "phrase. Wakefit should size it with its own Search Console data before investing.",
    "<b>The \u20b920,000 phrasing is too rare for Trends to measure.</b> Other price points were not tested.",
])

s += [P("9. Validation results", H),
      grid([
          ["Scenario (share %)", "Q1", "Q2", "Q3", "Q4", "Ranking"],
          ["Headline: broad-match terms, 12 months", "57.8", "31.2", "10.7", "0.3", "Q1 > Q2 > Q3 > Q4"],
          ["Exact phrases, 12 months", "75.7", "23.6", "0.4", "0.4", "Q1 > Q2; Q3 and Q4 both below detection"],
          ["Broad match, first 26 weeks", "65.0", "26.7", "8.1", "0.2", "unchanged"],
          ["Broad match, last 27 weeks", "46.9", "38.1", "14.6", "0.4", "unchanged"],
          ["With assumed intent multipliers", "55.9", "30.2", "13.4", "0.4", "unchanged"],
      ], [W * 0.36, W * 0.08, W * 0.08, W * 0.08, W * 0.08, W * 0.32]),
      Spacer(1, 2)]
s += bullets([
    "<b>Data integrity.</b> Averages recomputed from the 53 weekly rows match the averages Google displays for all "
    "14 series. The same pair of terms measured in two batches gave ratios of 0.00370 and 0.00367.",
    "<b>Code.</b> 8 unit tests pass (shares sum to 100%, scale invariance, duplicate removal, split of shared queries, "
    "missing and censored data). The code also ran unchanged on five electric-scooter questions; that test used "
    "synthetic inputs and shows only that the pipeline is reusable.",
    "<b>Not validated.</b> No comparison with AI-platform data, AI-referral traffic or a second Trends retrieval was made.",
])

s += [P("10. Limitations and future improvements", H)]
s += bullets([
    "<b>Proxy validity is untested.</b> People may ask AI assistants different questions than they type into Google.",
    "<b>One source, one retrieval.</b> There is no Keyword Planner volume, so results are relative and confidence is capped at Medium.",
    "<b>Broad-match terms overlap.</b> A search such as \u201cbest mattress for back pain in India\u201d counts toward both Q1 and Q2. "
    "Trends cannot remove this.",
    "<b>English only.</b> Hindi and Hinglish phrasings were not measured.",
    "<b>Next steps:</b> add Keyword Planner volumes, repeat the Trends retrieval on several days, automate query expansion, "
    "and calibrate against Wakefit's Search Console impressions and AI-referral sessions.",
])

s += [Spacer(1, 2), P("<b>References</b> (accessed 29 December 2026)", st("rh", fontSize=7.1, leading=8.8)),
      P("[1] Google Trends, Explore, geo=IN, past 12 months, web search: trends.google.com/trends/explore; weekly values "
        "and exact terms in data/ in the repository. Data notes: support.google.com/trends/answer/4365533 \u00a0\u00a0"
        "[2] Semrush, wakefit.co overview, updated 11 Oct and 12 Nov 2025: semrush.com/website/wakefit.co/overview \u00a0\u00a0"
        "[3] Chatterji et al., \u201cHow People Use ChatGPT\u201d, NBER Working Paper 34255 (2025): nber.org/papers/w34255 \u00a0\u00a0"
        "[4] Ahrefs, \u201cAI prompt volume\u201d: ahrefs.com/blog/ai-prompt-volume \u00a0\u00a0"
        "[5] TechCrunch, 15 Feb 2026: techcrunch.com/2026/02/15/india-has-100m-weekly-active-chatgpt-users-sam-altman-says \u00a0\u00a0"
        "[6] SiliconANGLE, 11 Aug 2026: siliconangle.com/2026/08/11/googles-gemini-ai-app-passes-1-billion-monthly-active-users", REF)]

doc = SimpleDocTemplate("Wakefit_AI_Query_Demand_Report.pdf", pagesize=A4,
                        leftMargin=15 * mm, rightMargin=15 * mm, topMargin=13 * mm, bottomMargin=12 * mm,
                        title="Estimating Relative AI Query Demand for Wakefit in India", author="Pranav S Bhat")
doc.build(s)
