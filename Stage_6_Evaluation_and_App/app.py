"""Sentiment Analysis Using DAAF - Streamlit frontend.

Run from the project root:  streamlit run Stage_6_Evaluation_and_App/app.py
(or from this folder:  streamlit run app.py)

The page uses the shared ``daaf.inference.DAAFInference`` pipeline (loaded once
per process with ``st.cache_resource``). It never stores user text and never
shows local file paths.
"""

from __future__ import annotations

import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]  # project root: holds the six stage folders and core/
if str(ROOT / "core" / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "core" / "src"))

from daaf.config import CLASS_NAMES, load_config  # noqa: E402
from daaf.inference import DAAFInference, InputValidationError  # noqa: E402

# Validated palettes: diverging pair for sentiment polarity, categorical order for engines.
SENTIMENT_COLORS = {"Negative": "#ec4647", "Neutral": "#9a9a9a", "Positive": "#257de0"}
ENGINE_COLORS = {"VADER": "#257de0", "DistilBERT": "#f47230", "Emoji": "#00b894", "DAAF (fused)": "#f2a600"}
ENGINE_NAMES = {"vader": "VADER", "distilbert": "DistilBERT", "emoji": "Emoji"}
EXAMPLES = [
    "I absolutely love this product! 😍",
    "This is the worst experience I have ever had.",
    "The package arrived yesterday.",
    "I expected better, but the result was disappointing.",
    "Not bad at all! 😊",
]

st.set_page_config(page_title="Sentiment Analysis Using DAAF", page_icon="💬", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1250px;}
.daaf-title {font-size: 2.1rem; font-weight: 700; margin-bottom: 0;}
.daaf-subtitle {font-size: 1.05rem; color: #6b7280; margin-top: .1rem;}
.card {border: 1px solid rgba(128,128,128,.25); border-radius: 12px; padding: 1rem 1.1rem; height: 100%;}
.card h4 {margin: 0 0 .4rem 0; font-size: 1.05rem;}
.muted {color: #6b7280; font-size: .85rem;}
.result-label {font-size: 2.3rem; font-weight: 750; line-height: 1.1;}
.pill {display: inline-block; padding: .1rem .6rem; border-radius: 999px; font-size: .8rem; font-weight: 600;
       border: 1px solid rgba(128,128,128,.35); margin-right: .3rem;}
.metric-row {display: flex; justify-content: space-between; font-size: .9rem; padding: .12rem 0;
             border-bottom: 1px dashed rgba(128,128,128,.18);}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading the sentiment engines (once per session)…")
def load_engine() -> DAAFInference:
    return DAAFInference()


def friendly_load_error(exc: Exception) -> str:
    if isinstance(exc, FileNotFoundError):
        return ("Trained model artefacts are missing. Run the six stage notebooks in order "
                "(see README → *Notebook execution order*) and restart the app.")
    return f"The sentiment engines could not be loaded ({type(exc).__name__}). See the terminal log for details."


def prob_chart(probs: dict[str, float], height: int = 120) -> alt.Chart:
    df = pd.DataFrame({"Sentiment": CLASS_NAMES, "Probability": [probs[c.lower()] for c in CLASS_NAMES]})
    base = alt.Chart(df).encode(
        y=alt.Y("Sentiment:N", sort=list(CLASS_NAMES), title=None),
        x=alt.X("Probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%", grid=False), title=None),
        tooltip=["Sentiment", alt.Tooltip("Probability:Q", format=".3f")])
    bars = base.mark_bar(cornerRadiusEnd=4, height=18).encode(
        color=alt.Color("Sentiment:N", scale=alt.Scale(domain=list(SENTIMENT_COLORS), range=list(SENTIMENT_COLORS.values())),
                        legend=None))
    text = base.mark_text(align="left", dx=4, fontSize=11).encode(text=alt.Text("Probability:Q", format=".1%"))
    return (bars + text).properties(height=height)


def row(label: str, value: str) -> str:
    return f'<div class="metric-row"><span>{label}</span><b>{value}</b></div>'


def fmt(x: float | None, digits: int = 3) -> str:
    return "–" if x is None else f"{x:.{digits}f}"


# --------------------------------------------------------------------------- #
# Header and input
# --------------------------------------------------------------------------- #
st.markdown('<p class="daaf-title">Sentiment Analysis Using DAAF</p>', unsafe_allow_html=True)
st.markdown('<p class="daaf-subtitle">Dynamic Adaptive Aggregation Fusion</p>', unsafe_allow_html=True)
st.write("Type or paste any text — a sentence, a social-media post with hashtags, mentions or emojis. Three "
         "independent engines (VADER lexicon, a fine-tuned DistilBERT transformer and an emoji sentiment model) "
         "analyse it. A fuzzy-logic system estimates how reliable each engine is **for this particular text**, and "
         "DAAF combines them with matching weights into one **Negative / Neutral / Positive** result.")

try:
    engine = load_engine()
except Exception as exc:  # shown without internal paths
    st.error(friendly_load_error(exc))
    st.stop()

max_chars = int(load_config("project")["app"]["max_input_characters"])
if "text_input" not in st.session_state:
    st.session_state.text_input = ""
if "result" not in st.session_state:
    st.session_state.result = None


def set_example(text: str) -> None:
    st.session_state.text_input = text
    st.session_state.run_now = True


def clear() -> None:
    st.session_state.text_input = ""
    st.session_state.result = None
    st.session_state.error = None


st.caption("Examples (each is analysed live by the real pipeline):")
ex_cols = st.columns(len(EXAMPLES))
for col, ex in zip(ex_cols, EXAMPLES):
    col.button(ex if len(ex) < 34 else ex[:31] + "…", key=f"ex_{ex}", on_click=set_example, args=(ex,),
               use_container_width=True, help=ex)

st.text_area("Text to analyse", key="text_input", height=110, max_chars=max_chars,
             placeholder="e.g. Not bad at all! 😊 #weekend")
b1, b2, _ = st.columns([1.3, 1, 5])
analyse_clicked = b1.button("Analyse Sentiment", type="primary", use_container_width=True)
b2.button("Clear", on_click=clear, use_container_width=True)

if analyse_clicked or st.session_state.pop("run_now", False):
    st.session_state.error = None
    try:
        with st.spinner("Running VADER, DistilBERT, emoji analysis and DAAF fusion…"):
            st.session_state.result = engine.analyse(st.session_state.text_input)
    except InputValidationError as exc:
        st.session_state.result = None
        st.session_state.error = str(exc)
    except Exception as exc:  # never expose internals
        st.session_state.result = None
        st.session_state.error = f"Analysis failed ({type(exc).__name__}). Please try a different input."

if st.session_state.get("error"):
    st.warning(st.session_state.error)

res = st.session_state.result
if res is None:
    st.info("Enter text and press **Analyse Sentiment**. Your text is processed in memory only and is not stored.")
    st.stop()

# --------------------------------------------------------------------------- #
# Final result
# --------------------------------------------------------------------------- #
st.divider()
left, right = st.columns([1, 1.6])
with left:
    color = SENTIMENT_COLORS[res.final_sentiment]
    conf = res.final_probabilities[res.final_sentiment.lower()]
    st.markdown(f"""
    <div class="card">
      <div class="muted">DAAF final sentiment</div>
      <div class="result-label" style="color:{color}">{res.final_sentiment}</div>
      <div style="margin-top:.4rem">
        <span class="pill">Fused probability {conf:.1%}</span>
        <span class="pill">Emoji evidence: {"used" if res.emoji_evidence_available else "none"}</span>
      </div>
      <div class="muted" style="margin-top:.6rem">Analysed in {res.timings_ms.get("total_ms", 0):.0f} ms.
      The fused probability expresses the combined engines' confidence; it is not a guarantee of correctness.</div>
    </div>""", unsafe_allow_html=True)
with right:
    st.markdown("**Final fused probability distribution**")
    st.altair_chart(prob_chart(res.final_probabilities, 130), use_container_width=True)

# --------------------------------------------------------------------------- #
# Individual engines
# --------------------------------------------------------------------------- #
st.subheader("Individual engine results")
c1, c2, c3 = st.columns(3)
v, b, e = res.branches["vader"], res.branches["distilbert"], res.branches["emoji"]

with c1:
    raw = v.details["raw_scores"]
    st.markdown(f"""<div class="card"><h4>VADER <span class="muted">· lexicon rules</span></h4>
      <div class="result-label" style="font-size:1.5rem;color:{SENTIMENT_COLORS[v.predicted_label]}">{v.predicted_label}</div>
      <div class="muted" style="margin:.4rem 0 .2rem">Raw VADER scores (not probabilities)</div>
      {row("Positive score", fmt(raw["positive"]))}{row("Negative score", fmt(raw["negative"]))}
      {row("Neutral score", fmt(raw["neutral"]))}{row("Compound score", fmt(raw["compound"]))}
      <div class="muted" style="margin:.5rem 0 .2rem">Fusion</div>
      {row("Reliability", fmt(v.reliability))}{row("Dynamic weight", f"{v.weight:.1%}")}
      </div>""", unsafe_allow_html=True)
    st.caption("Mapped class probabilities (train-fitted calibration of the raw scores)")
    st.altair_chart(prob_chart(v.probabilities), use_container_width=True)

with c2:
    st.markdown(f"""<div class="card"><h4>DistilBERT <span class="muted">· contextual transformer</span></h4>
      <div class="result-label" style="font-size:1.5rem;color:{SENTIMENT_COLORS[b.predicted_label]}">{b.predicted_label}</div>
      <div class="muted" style="margin:.4rem 0 .2rem">Model output</div>
      {row("Negative probability", fmt(b.probabilities["negative"]))}{row("Neutral probability", fmt(b.probabilities["neutral"]))}
      {row("Positive probability", fmt(b.probabilities["positive"]))}{row("Confidence", f"{b.confidence:.1%}")}
      {row("Entropy (nats)", fmt(b.details["entropy"]))}
      <div class="muted" style="margin:.5rem 0 .2rem">Fusion</div>
      {row("Reliability", fmt(b.reliability))}{row("Dynamic weight", f"{b.weight:.1%}")}
      </div>""", unsafe_allow_html=True)
    st.caption("Class probabilities")
    st.altair_chart(prob_chart(b.probabilities), use_container_width=True)

with c3:
    d = e.details
    detected = " ".join(d["detected_emojis"]) or "none"
    label_html = (f'<div class="result-label" style="font-size:1.5rem;color:{SENTIMENT_COLORS[e.predicted_label]}">{e.predicted_label}</div>'
                  if e.available else '<div class="result-label" style="font-size:1.5rem;color:#9a9a9a">Unavailable</div>')
    st.markdown(f"""<div class="card"><h4>Emoji <span class="muted">· emoji sentiment model</span></h4>
      {label_html}
      <div class="muted" style="margin:.4rem 0 .2rem">Emoji evidence</div>
      {row("Detected emojis", detected)}{row("Emoji count", str(d["emoji_count"]))}
      {row("Recognised / unknown", f'{d["recognized_emoji_count"]} / {d["unknown_emoji_count"]}')}
      {row("Positive / negative / neutral emojis", f'{d["positive_emoji_count"]} / {d["negative_emoji_count"]} / {d["neutral_emoji_count"]}')}
      {row("Mean lexicon p(pos) / p(neg) / p(neu)", f'{d["positive_emoji_score"]:.2f} / {d["negative_emoji_score"]:.2f} / {d["neutral_emoji_score"]:.2f}')}
      <div class="muted" style="margin:.5rem 0 .2rem">Fusion</div>
      {row("Reliability", fmt(e.reliability))}{row("Dynamic weight", f"{e.weight:.1%}")}
      </div>""", unsafe_allow_html=True)
    if e.available:
        st.caption("Class probabilities")
        st.altair_chart(prob_chart(e.probabilities), use_container_width=True)
    else:
        st.info(e.status_message)
    if d["lexicon_entries"]:
        with st.expander("Emoji identities"):
            st.dataframe(pd.DataFrame(d["lexicon_entries"]).rename(columns={
                "emoji": "Emoji", "recognized": "In lexicon", "p_negative": "p(neg)", "p_neutral": "p(neu)",
                "p_positive": "p(pos)", "score": "Score", "polarity": "Polarity"}).round(3),
                hide_index=True, use_container_width=True)

# --------------------------------------------------------------------------- #
# Fusion section
# --------------------------------------------------------------------------- #
st.subheader("DAAF fusion")
st.write("Dynamic weights show how much each **available** engine contributed to the final result for this text. "
         "They are the fuzzy reliability scores normalised over the available engines, so they always sum to 100 %; "
         "an engine without evidence receives 0 %.")
fusion_df = pd.DataFrame([{"Engine": ENGINE_NAMES[k], "Available": "yes" if br.available else "no",
                           "Reliability": round(br.reliability, 4), "Dynamic weight": round(br.weight, 4)}
                          for k, br in res.branches.items()])
f1, f2 = st.columns([1, 1.3])
with f1:
    st.dataframe(fusion_df.style.format({"Reliability": "{:.3f}", "Dynamic weight": "{:.1%}"}),
                 hide_index=True, use_container_width=True)
    wchart = alt.Chart(fusion_df).encode(
        y=alt.Y("Engine:N", sort=list(ENGINE_NAMES.values()), title=None),
        x=alt.X("Dynamic weight:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title="Dynamic weight"),
        tooltip=["Engine", "Available", alt.Tooltip("Reliability:Q", format=".3f"), alt.Tooltip("Dynamic weight:Q", format=".1%")])
    st.altair_chart((wchart.mark_bar(cornerRadiusEnd=4, height=20, color="#257de0")
                     + wchart.mark_text(align="left", dx=4).encode(text=alt.Text("Dynamic weight:Q", format=".1%")))
                    .properties(height=130, title="Dynamic weight per engine"), use_container_width=True)
with f2:
    comp = [{"Source": ENGINE_NAMES[k], "Sentiment": c, "Probability": br.probabilities[c.lower()]}
            for k, br in res.branches.items() if br.available for c in CLASS_NAMES]
    comp += [{"Source": "DAAF (fused)", "Sentiment": c, "Probability": res.final_probabilities[c.lower()]} for c in CLASS_NAMES]
    cdf = pd.DataFrame(comp)
    sources = [s for s in ENGINE_COLORS if s in set(cdf["Source"])]
    chart = alt.Chart(cdf).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("Sentiment:N", sort=list(CLASS_NAMES), title=None),
        xOffset=alt.XOffset("Source:N", sort=sources),
        y=alt.Y("Probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title="Probability"),
        color=alt.Color("Source:N", sort=sources, scale=alt.Scale(domain=sources, range=[ENGINE_COLORS[s] for s in sources]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=["Source", "Sentiment", alt.Tooltip("Probability:Q", format=".3f")],
    ).properties(height=260, title="Engine probabilities vs. fused result")
    st.altair_chart(chart, use_container_width=True)

# --------------------------------------------------------------------------- #
# Technical details
# --------------------------------------------------------------------------- #
with st.expander("Technical details (fuzzy inference, features and aggregation)"):
    st.markdown("**Preprocessed text** (URLs → `http`, mentions → `@user`, Unicode-safe cleaning; emojis, case and punctuation kept)")
    st.code(res.processed_text, language=None)
    cfg = engine.fusion.fusion_config
    st.markdown("**Aggregation formula**")
    st.latex(r"w_i=\frac{a_i\,\pi_i\,r_i^{\gamma}}{\sum_j a_j\,\pi_j\,r_j^{\gamma}+\epsilon},\qquad "
             r"P_{DAAF}=w_v P_v+w_b P_b+w_e P_e,\qquad \hat{y}=\arg\max P_{DAAF}")
    st.markdown(f"Frozen settings: fuzzy variant `{cfg['fuzzy_variant']}`, γ = {cfg['reliability_exponent']}, "
                f"priors π = {cfg['branch_priors']}, a_i = availability. Fallback used: **{res.fallback_used}** "
                f"(equal weights over available engines when every reliability is negligible).")
    trace = engine.explain_fuzzy(res)
    tabs = st.tabs([ENGINE_NAMES[k] for k in trace])
    for tab, (k, t) in zip(tabs, trace.items()):
        with tab:
            a, bcol = st.columns([1, 2])
            a.markdown("**Fuzzy inputs** (scaled to [0, 1])")
            a.dataframe(pd.Series(t["inputs"], name="value").round(3), use_container_width=True)
            a.metric("Defuzzified reliability (centroid)", f"{t['reliability']:.3f}")
            bcol.markdown("**Rule firing strengths** (AND = min, implication = min, aggregation = max)")
            bcol.dataframe(pd.DataFrame(t["rules"]).round(3), hide_index=True, use_container_width=True)
    if not res.emoji_evidence_available:
        st.caption("The emoji engine has no fuzzy trace for this input because it was unavailable (weight 0).")
    st.markdown("**Per-stage latency (ms)**")
    st.json({k: round(v, 1) for k, v in res.timings_ms.items()})

st.caption("Privacy: input text is analysed in memory and is not logged or stored. "
           "Model outputs are estimates and can be wrong — especially for sarcasm, irony and mixed sentiment.")
