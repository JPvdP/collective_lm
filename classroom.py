"""
Classroom edition of the next-word prediction demo.

Students submit their guesses for the next word. The teacher sees the class's
distribution live, can compare it to the LLM's distribution, then picks a word
to extend the sentence and starts the next round.

Run:
    streamlit run classroom.py

URLs:
    Student URL:  http://<host>:8501/
    Teacher URL:  http://<host>:8501/?role=teacher   (password required)

Deploy to Streamlit Community Cloud to share one URL with the whole class.
"""

import threading
from collections import Counter

import streamlit as st
import pandas as pd
import altair as alt
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from streamlit_autorefresh import st_autorefresh


# ==================== CONFIG ====================
MODEL_NAME = "distilgpt2"
TEACHER_PASSWORD = "teach"          # Change this before your lecture
STARTING_PREFIX = "The best way to learn is"


# ==================== MODEL ====================
@st.cache_resource(show_spinner="Loading language model...")
def load_model(name):
    tok = AutoTokenizer.from_pretrained(name)
    mdl = AutoModelForCausalLM.from_pretrained(name)
    mdl.eval()
    return tok, mdl


def get_next_token_probs(prefix, tokenizer, model, temperature=1.0):
    ids = tokenizer.encode(prefix, return_tensors="pt")
    with torch.no_grad():
        logits = model(ids).logits[0, -1, :]
    return F.softmax(logits / max(temperature, 1e-6), dim=-1)


def model_top_k_df(probs, tokenizer, k):
    top_p, top_i = torch.topk(probs, k)
    words = [tokenizer.decode([i]).strip().lower() for i in top_i]
    return pd.DataFrame({"word": words, "probability": top_p.numpy()})


# ==================== SHARED CLASSROOM STATE ====================
# @st.cache_resource returns the SAME object across all user sessions —
# this is how we share state between teacher and students.
@st.cache_resource
def classroom_state():
    return {
        "prefix": STARTING_PREFIX,
        "submissions": [],        # list of words for the current round
        "round": 1,
        "accepting": True,
        "history": [],            # completed rounds
        "lock": threading.Lock(),
    }


# ==================== STUDENT VIEW ====================
def student_view(state):
    st_autorefresh(interval=2500, key="student_refresh")

    st.title("🎯 Guess the next word")
    st.caption(f"Round {state['round']}")

    st.markdown("### The sentence so far:")
    st.markdown(
        f"<div style='font-size: 1.4em; padding: 1em; background: #f4f4f4; "
        f"border-radius: 8px; border-left: 4px solid #FF6B6B;'>"
        f"<i>{state['prefix']}</i> <b>&nbsp;____?____</b></div>",
        unsafe_allow_html=True,
    )
    st.write("")

    round_key = f"submitted_r{state['round']}"

    if not state["accepting"]:
        st.info("⏸️ Submissions are closed. Waiting for the teacher to open the next round…")
        return

    if round_key in st.session_state:
        st.success(f"✅ You submitted: **{st.session_state[round_key]}**")
        st.caption("One guess per round. Waiting for the next round…")
        return

    with st.form(f"submit_{state['round']}", clear_on_submit=True):
        word = st.text_input(
            "What word do you think comes next?",
            max_chars=30,
            placeholder="Type one word…",
        )
        if st.form_submit_button("Submit my guess"):
            w = word.strip().lower()
            if w:
                with state["lock"]:
                    state["submissions"].append(w)
                st.session_state[round_key] = w
                st.rerun()


# ==================== TEACHER VIEW ====================
def teacher_view(state):
    st_autorefresh(interval=2000, key="teacher_refresh")
    tokenizer, model = load_model(MODEL_NAME)

    st.title("🎓 Teacher console")

    # --- Prefix setup ---
    with st.expander("⚙️ Setup: starting sentence", expanded=(state["round"] == 1 and not state["submissions"])):
        new_prefix = st.text_area("Prefix", value=state["prefix"], key="prefix_edit")
        c1, c2 = st.columns(2)
        if c1.button("🔄 Set new prefix & restart", use_container_width=True):
            with state["lock"]:
                state["prefix"] = new_prefix.strip()
                state["submissions"] = []
                state["round"] = 1
                state["accepting"] = True
                state["history"] = []
            st.rerun()
        if c2.button("✏️ Fix prefix text only", use_container_width=True):
            state["prefix"] = new_prefix.strip()
            st.rerun()

    # --- Status row ---
    c1, c2, c3 = st.columns(3)
    c1.metric("Round", state["round"])
    c2.metric("Submissions", len(state["submissions"]))
    c3.metric("Status", "🟢 Open" if state["accepting"] else "🔴 Closed")

    if state["accepting"]:
        if st.button("🛑 Close submissions", type="primary", use_container_width=True):
            state["accepting"] = False
            st.rerun()
    else:
        if st.button("✅ Open submissions", type="primary", use_container_width=True):
            state["accepting"] = True
            st.rerun()

    st.divider()

    # --- Current prompt ---
    st.markdown(
        f"<div style='font-size: 1.3em; padding: 0.8em; background: #f4f4f4; "
        f"border-radius: 8px;'><i>{state['prefix']}</i> <b>&nbsp;____?____</b></div>",
        unsafe_allow_html=True,
    )
    st.write("")

    # --- Distributions ---
    show_model = st.checkbox("🤖 Show the model's distribution alongside", value=False)

    col1, col2 = st.columns(2) if show_model else (st.container(), None)

    with col1:
        st.subheader(f"👥 The class  ({len(state['submissions'])} guesses)")
        if state["submissions"]:
            counts = Counter(state["submissions"])
            student_df = pd.DataFrame(
                [{"word": w, "count": c} for w, c in counts.most_common(15)]
            )
            student_df["probability"] = student_df["count"] / len(state["submissions"])
            chart = (
                alt.Chart(student_df)
                .mark_bar(color="#FF6B6B")
                .encode(
                    x=alt.X("probability:Q", title="Probability", scale=alt.Scale(domain=[0, 1])),
                    y=alt.Y("word:N", sort="-x", title=""),
                    tooltip=["word", "count", alt.Tooltip("probability:Q", format=".2f")],
                )
                .properties(height=400)
            )
            st.altair_chart(chart, use_container_width=True)
        else:
            st.info("No submissions yet — share the student URL with the class.")

    if show_model and col2 is not None:
        with col2:
            st.subheader(f"🤖 {MODEL_NAME}")
            probs = get_next_token_probs(state["prefix"], tokenizer, model)
            model_df = model_top_k_df(probs, tokenizer, 15)
            chart = (
                alt.Chart(model_df)
                .mark_bar(color="#4ECDC4")
                .encode(
                    x=alt.X("probability:Q", title="Probability", scale=alt.Scale(domain=[0, 1])),
                    y=alt.Y("word:N", sort="-x", title=""),
                    tooltip=["word", alt.Tooltip("probability:Q", format=".3f")],
                )
                .properties(height=400)
            )
            st.altair_chart(chart, use_container_width=True)
            st.caption(
                "Note: the model outputs *tokens* (sometimes subwords), while students "
                "type words. Small mismatches are expected."
            )

    st.divider()

    # --- Extend ---
    st.subheader("▶️ Continue the sentence")

    candidates = []
    if state["submissions"]:
        candidates.extend([w for w, _ in Counter(state["submissions"]).most_common(5)])
    if show_model:
        probs = get_next_token_probs(state["prefix"], tokenizer, model)
        for w in model_top_k_df(probs, tokenizer, 5)["word"].tolist():
            if w and w not in candidates:
                candidates.append(w)

    chosen = None
    if candidates:
        chosen = st.radio("Pick a word to add:", options=candidates, horizontal=True)
    custom = st.text_input("…or type any word:")

    if st.button("➕ Add word and start next round", type="primary", use_container_width=True):
        word_to_add = custom.strip() if custom.strip() else chosen
        if word_to_add:
            with state["lock"]:
                state["history"].append({
                    "prefix": state["prefix"],
                    "submissions": list(state["submissions"]),
                    "chosen": word_to_add,
                })
                state["prefix"] = state["prefix"].rstrip() + " " + word_to_add
                state["submissions"] = []
                state["round"] += 1
                state["accepting"] = True
            st.rerun()

    # --- History ---
    if state["history"]:
        with st.expander(f"📜 Round history ({len(state['history'])} rounds)"):
            for i, h in enumerate(state["history"], 1):
                st.markdown(
                    f"**Round {i}:** _{h['prefix']}_ → **{h['chosen']}** "
                    f"(from {len(h['submissions'])} submissions)"
                )


# ==================== MAIN ====================
st.set_page_config(page_title="Classroom LLM demo", layout="wide")
state = classroom_state()

is_teacher = st.query_params.get("role") == "teacher"

if is_teacher:
    if not st.session_state.get("authed", False):
        st.title("🔒 Teacher login")
        pw = st.text_input("Password", type="password")
        if st.button("Enter"):
            if pw == TEACHER_PASSWORD:
                st.session_state.authed = True
                st.rerun()
            else:
                st.error("Wrong password")
        st.stop()
    teacher_view(state)
else:
    student_view(state)
