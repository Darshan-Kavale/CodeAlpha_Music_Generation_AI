"""MelodyAI: Streamlit interface over prepare_data.py, train.py and generate.py."""
import base64
import csv
import io
import json
import os
import pickle
import shutil
import subprocess
import sys
import time
from pathlib import Path

import streamlit as st

import generate as gen
import synth

ROOT = Path(__file__).parent
MODELS, DATA, OUTPUT = gen.MODELS_DIR, gen.DATA_DIR, gen.OUTPUT_DIR

st.set_page_config(page_title="MelodyAI", page_icon=str(ROOT / "assets/logo.svg"), layout="wide")
st.html(f"<style>{(ROOT / 'assets/style.css').read_text(encoding='utf-8')}</style>")


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


@st.cache_resource(show_spinner="Loading model...")
def load_model(stamp):  # stamp: reload after retraining
    return gen.load_model_and_vocab()


def get_model():
    try:
        stamp = tuple((MODELS / n).stat().st_mtime_ns for n in ("music_lstm.pt", "vocab.pkl"))
        return load_model(stamp), None
    except Exception as e:
        return None, str(e)


def dataset():
    try:
        with open(DATA / "sequences.pkl", "rb") as f:
            seqs = pickle.load(f)
        return len(seqs), sum(map(len, seqs)), len({t for s in seqs for t in s})
    except Exception:
        return None


@st.cache_resource
def jobs():  # training process, shared across reruns
    return {}


def training_running():
    proc = jobs().get("train")
    if proc and proc.poll() is None:
        return True
    s = read_json(MODELS / "training_status.json")  # started elsewhere
    return not proc and s.get("state") == "running" and time.time() - s.get("updated", 0) < 90


def library():
    return sorted(OUTPUT.glob("*.mid"), key=lambda p: p.stat().st_mtime, reverse=True)


def piano_roll(notes, opening_beats=0):
    if not notes:
        return
    end = max(s + d for s, d, _ in notes)
    low, high = min(n[2] for n in notes), max(n[2] for n in notes)
    bars = "".join(
        f'<rect x="{s / end * 1000:.1f}" y="{(high - p) * 160 / (high - low + 1) + 10:.1f}" '
        f'width="{max(d / end * 1000 - 1, 1):.1f}" height="{max(160 / (high - low + 1) - 1, 3):.1f}" '
        f'rx="2" fill="{"#5b6190" if s < opening_beats - .01 else "#8b7bff"}"/>'
        for s, d, p in notes)
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 180" '
           f'preserveAspectRatio="none">{bars}</svg>')
    src = base64.b64encode(svg.encode()).decode()
    st.html(f'<img class="roll" height="180" alt="Piano roll of {len(notes)} notes" '
            f'src="data:image/svg+xml;base64,{src}">')


@st.cache_data(show_spinner="Rendering audio...")
def audio_for(path, mtime, instrument):
    path = Path(path)
    wav = path.with_suffix(".wav")
    try:
        if wav.exists() or gen.midi_to_audio(path, wav):
            return wav.read_bytes(), "FluidSynth"
    except (OSError, subprocess.SubprocessError):
        pass
    return synth.preview_wav(path, instrument), "built-in preview synth"


def show_track(path):
    meta = read_json(path.with_suffix(".json"))
    st.subheader(path.name)
    try:
        notes, bpm = synth.read_notes(path)
        piano_roll(notes, meta.get("opening_beats", 0))
        audio, engine = audio_for(str(path), path.stat().st_mtime_ns, meta.get("instrument", "Piano"))
    except Exception as e:
        st.error(f"Could not read this file: {e}")
        return
    if meta.get("opening_beats"):
        st.caption("Grey notes are the Bach excerpt used to prompt the model. Purple notes are generated.")
    st.audio(audio, format="audio/wav")
    st.caption(f"Audio: {engine}. " + ("" if engine == "FluidSynth" else
               "It approximates the instrument. For soundfont quality, install FluidSynth (see About)."))
    a, b = st.columns(2)
    a.download_button("Download MIDI", path.read_bytes(), path.name, "audio/midi", width="stretch")
    b.download_button("Download WAV", audio, path.stem + ".wav", "audio/wav", width="stretch")
    if meta:
        with st.expander("Generation settings"):
            st.json(meta)
    else:
        st.caption(f"{bpm:.0f} BPM. Settings were not recorded for this file.")


PAGES = ["Dashboard", "Compose", "Library", "Training", "About"]


def go(page):
    st.session_state.page = page


st.sidebar.image(str(ROOT / "assets/logo.svg"), width=56)
st.sidebar.title("MelodyAI")
page = st.sidebar.radio("Go to", PAGES, key="page")
bundle, model_error = get_model()
data = dataset()

if page == "Dashboard":
    st.html('<div class="hero"><h1>MelodyAI – Intelligent Music Generator</h1><p>A two-layer LSTM '
            'learned which note and duration tend to follow which in Bach chorale soprano lines. '
            'It writes new melodies one note at a time.</p></div>')
    a, b, c, d = st.columns(4)
    a.metric("Model status", "Trained" if bundle else "Not trained")
    b.metric("Training pieces", data[0] if data else "None")
    c.metric("Vocabulary", len(bundle[1]) if bundle else "None")
    d.metric("Generated files", len(library()))
    if model_error:
        st.error(f"Model could not be loaded: {model_error}")
    if data:
        st.write(f"**Dataset:** {data[1]:,} note and rest events from {data[0]} chorales "
                 "(music21 corpus, soprano part).")
    st.write("**Architecture:** embedding (128) → LSTM (2 layers, 256 units, dropout 0.3) → "
             "dropout → linear layer over the vocabulary.")
    for col, (label, target) in zip(st.columns(3), [("Compose music", "Compose"),
                                    ("Open library", "Library"), ("View training", "Training")]):
        col.button(label, on_click=go, args=(target,), width="stretch",
                   type="primary" if target == "Compose" else "secondary")
    if library():
        st.write("Latest composition")
        piano_roll(synth.read_notes(library()[0])[0],
                   read_json(library()[0].with_suffix(".json")).get("opening_beats", 0))

elif page == "Compose":
    st.header("Compose")
    if not bundle:
        st.warning(f"No usable model. Train one on the Training page. {model_error}")
    a, b = st.columns(2)
    length = a.slider("Length (new notes and rests)", 25, 500, 150, 25)
    temperature = b.slider("Temperature", .2, 2.0, .9, .1,
                           help="Low values are safer and repetitive. High values are more surprising.")
    bpm = a.slider("Tempo (BPM)", 40, 200, 96)
    instrument = b.selectbox("Instrument", list(gen.INSTRUMENTS),
                             help="Sets the MIDI program and the preview sound.")
    seed_text = a.text_input("Seed (optional)", help="A whole number repeats the same melody "
                             "with the same settings and model.")
    opening = b.checkbox("Start with the Bach excerpt", True,
                         help="The model is prompted with 24 events from the training data. "
                              "Untick to keep only generated notes.")
    if st.button("Generate music", type="primary", disabled=not (bundle and data)):
        try:
            seed = int(seed_text) if seed_text.strip() else None
            if seed is not None and not 0 <= seed < 2**63:
                raise ValueError("out of range")
        except ValueError:
            st.error("Seed must be a whole number, 0 or higher.")
        else:
            try:
                with st.spinner("Generating..."):
                    path = gen.compose(bundle, length, temperature, bpm, instrument, seed, opening)
                st.session_state.latest = path.name
                st.success(f"Generated {path.name}")
            except Exception as e:
                st.error(f"Generation failed: {e}")
    latest = OUTPUT / st.session_state.get("latest", "")
    if latest.is_file():
        show_track(latest)
        st.caption("Change any setting and select Generate music for another composition.")

elif page == "Library":
    st.header("Library")
    files = library()
    if not files:
        st.info("No compositions yet. Create one on the Compose page.")
    else:
        show_track(st.selectbox("Composition", files, format_func=lambda p: p.name))
        rows = [read_json(p.with_suffix(".json")) or {"file": p.name} for p in files]
        fields = list(dict.fromkeys(k for r in rows for k in r))
        out = io.StringIO()
        writer = csv.DictWriter(out, fields)
        writer.writeheader()
        writer.writerows(rows)
        st.dataframe(rows, width="stretch")
        st.download_button("Download history (CSV)", out.getvalue(), "melodyai_history.csv", "text/csv")
        with st.expander("Clear history"):
            st.write("Permanently deletes compositions made by this app or `generate.py`. "
                     "Files without saved settings, such as `generated.mid`, are kept.")
            sure = st.checkbox("I understand this cannot be undone")
            if st.button("Delete compositions", disabled=not sure):
                for p in files:
                    if p.with_suffix(".json").exists():
                        for suffix in (".mid", ".wav", ".json"):
                            p.with_suffix(suffix).unlink(missing_ok=True)
                audio_for.clear()
                st.rerun()

elif page == "Training":
    st.header("Training")
    a, b, c = st.columns(3)
    a.metric("Preprocessing", "Done" if data else "Not done")
    b.metric("Usable sequences", data[0] if data else 0)
    c.metric("Data vocabulary", data[2] if data else 0)
    if data and bundle and data[2] != len(bundle[1]):
        st.warning("The data no longer matches the model. Retrain to use it.")
    busy = training_running()
    pieces = st.number_input("Chorales to preprocess", 5, 433, 40)
    if st.button("Preprocess data", disabled=busy, help="The previous data file is backed up."):
        with st.spinner("Parsing chorales..."):
            r = subprocess.run([sys.executable, "prepare_data.py", "--pieces", str(pieces)], cwd=ROOT,
                               capture_output=True, text=True, encoding="utf-8", errors="replace",
                               env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        if r.returncode:
            st.error(r.stderr[-1500:] or r.stdout[-1500:])
        else:
            st.success("Preprocessing finished. " + r.stdout.split("Total tokens")[0].strip().splitlines()[-1])
    epochs = st.number_input("Epochs", 1, 500, 60)
    sure = st.checkbox("Replace the current model when training finishes (a backup is kept)")
    if st.button("Start training", type="primary", disabled=busy or not (data and sure)):
        with open(MODELS / "training.log", "w", encoding="utf-8") as log:
            jobs()["train"] = subprocess.Popen(
                [sys.executable, "train.py", "--epochs", str(epochs)], cwd=ROOT, stdout=log,
                stderr=subprocess.STDOUT, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        st.rerun()

    @st.fragment(run_every=2 if busy else None)
    def progress():
        status = read_json(MODELS / "training_status.json")
        proc = jobs().get("train")
        running = training_running()
        if running:
            done, total = len(status.get("losses", [])), status.get("epochs") or epochs
            if status.get("state") != "running":
                done = 0
            st.progress(min(done / total, 1.0), f"Epoch {done} of {total}")
            if st.button("Stop training") and proc:
                proc.terminate()
                proc.wait()
                st.rerun()
        elif busy:
            st.rerun()  # refresh the whole page once training ends
        elif proc and proc.returncode:
            st.error("Training stopped before finishing. The saved model was not replaced. "
                     "Details are in models/training.log.")
        shown = status if status.get("losses") else read_json(MODELS / "training_history.json")
        if shown.get("losses"):
            st.write(f"Last recorded run: {len(shown['losses'])} of {shown['epochs']} epochs "
                     f"({'running' if running else shown['state'] if shown['state'] == 'completed' else 'not finished'}), "
                     f"final loss {shown['losses'][-1]:.4f}")
            st.line_chart({"Training loss": shown["losses"]}, x_label="Epoch", y_label="Loss")
        else:
            st.info("No loss history is recorded. The supplied model was trained before history was "
                    "saved, so its epoch count and loss curve are unknown.")

    progress()

else:
    st.header("About")
    st.write("MelodyAI is a CodeAlpha AI Internship, Task 03 project. It generates single-line "
             "melodies, not harmony, and a model this small can reproduce phrases from its training data.")
    st.subheader("Technology")
    st.write("Python, PyTorch (LSTM), music21 (corpus and MIDI), NumPy (preview audio), "
             "Streamlit (interface), FluidSynth (optional soundfont audio).")
    st.subheader("First-time setup")
    st.code("py -3.12 -m venv .venv\n.venv\\Scripts\\activate\npip install -r requirements.txt\n"
            "streamlit run app.py", language="bat")
    st.subheader("FluidSynth (optional)")
    st.write("Add the FluidSynth `bin` folder to PATH and put a General MIDI `.sf2` file in "
             "`assets/soundfonts/`, then restart the app.")
    st.write("Status: " + ("ready" if shutil.which("fluidsynth") and gen.find_soundfont()
                           else "not available, using the built-in preview synth"))
