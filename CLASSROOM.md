# Classroom Mode — How It Works

A second app, `classroom.py`, turns the demo into a live classroom game: students submit their guesses for the next word, the teacher sees the class's probability distribution live and can compare it to the model's distribution, then picks a word to extend the sentence.

## One-time setup

```bash
pip install -r requirements.txt
```

(The new dependency is `streamlit-autorefresh` — students and teacher see updates live without clicking refresh.)

## Change the teacher password

Open `classroom.py` and change the line:

```python
TEACHER_PASSWORD = "teach"
```

## Running the demo

### Option A — Deploy to Streamlit Community Cloud (recommended for real lectures)

1. Push the folder to a public GitHub repo.
2. On [share.streamlit.io](https://share.streamlit.io), deploy with `classroom.py` as the main file.
3. You get a URL like `https://your-app.streamlit.app`.
4. Students visit `https://your-app.streamlit.app/`.
5. You (teacher) visit `https://your-app.streamlit.app/?role=teacher`.

### Option B — Run locally, tunnel to the internet

```bash
streamlit run classroom.py
# In a second terminal:
ngrok http 8501
```

Share the ngrok URL with students; you go to `<ngrok-url>/?role=teacher`.

### Option C — Everyone on the same Wi-Fi

```bash
streamlit run classroom.py --server.address 0.0.0.0
```

Students use `http://<your-laptop-ip>:8501/`; you use the same URL with `?role=teacher`.

## Lecture flow

1. **Before class**: deploy the app, confirm the student URL works on your phone.
2. **Open**: put the student URL on a slide. Let students open it.
3. **Set a prefix** in the teacher console (e.g. *"The best way to learn is"*) and click **Set new prefix & restart**.
4. **Click "Open submissions"** and tell students to guess.
5. Watch the submission counter climb live. After ~30 seconds, **close submissions**.
6. The class's distribution appears on the teacher screen — mirror it to the projector.
7. Discussion: which words dominate? Is the class confident or split?
8. **Tick "Show the model's distribution"** — side-by-side comparison. Discuss overlap and divergence.
9. Pick a word to extend (top class vote, model's top pick, or your own) — click **Add word and start next round**.
10. Repeat for 3–5 rounds. The sentence the class collectively wrote is in the history panel.

## Pedagogical moments

- **Round 1 usually has high agreement** for common prefixes ("The capital of France is" → almost everyone says "Paris"). The class behaves like a confident model.
- **A few rounds in, the distribution flattens** — students disagree because the prefix has drifted into territory where many continuations work. Exactly what happens to the LLM with increased uncertainty.
- **Compare the class to the model**: the model usually has sharper distributions (it has seen much more text). The class often has more diversity (students bring different associations).
- **Sampling vs. greedy**: after seeing the distributions, ask students "if we always pick the most popular word, what sentence do we get? What if we sampled? What feels more human?" — this is the temperature discussion in disguise.
- **The punchline**: "You just did what a language model does. The model is better at this because it has read more, but the task is the same — predict the next token given context."

## Caveats

- Shared state is **server memory only** — if Streamlit Cloud restarts the app (inactivity sleep, redeploy), history is lost. Not a problem during an active lecture.
- The model outputs *tokens* (sometimes subwords), students type *words*. For common words they match; occasionally you'll see a token like `"un"` in the model's top list that has no clean student equivalent. Mention this to students — it's itself a teaching moment about tokenization.
- Free Streamlit Cloud tier can handle ~50–100 concurrent users comfortably. For larger classes, consider a paid tier or local network hosting.
