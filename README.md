# MelodyAI – Intelligent Music Generator

A PyTorch LSTM trained on Bach chorale melodies, with a Streamlit studio for composing,
playing and downloading new music. Built for **CodeAlpha AI Internship, Task 03**.

## Features
- Compose with length, temperature, tempo, instrument, seed and Bach-opening controls
- Piano roll, playback, MIDI and WAV download
- Library with unique filenames, CSV history and confirmed clearing
- Preprocessing and training from the UI, with a real loss chart and model backups

## Screenshots
_Add `dashboard.png`, `compose.png` and `training.png` here._

## Architecture and workflow
`music21 corpus → prepare_data.py → data/sequences.pkl → train.py → models/ → generate.py → output/`

- Each note or rest is one token, such as `C4_1.0` (soprano part only).
- `model.py`: embedding (128) → 2-layer LSTM (256) → dropout → linear.
- Training uses sliding windows of 24 tokens and cross-entropy loss.
- Generation prompts the model with a 24-token excerpt, then samples one token at a time.

| File | Purpose |
|---|---|
| `app.py` | Streamlit interface |
| `synth.py` | MIDI reader and built-in preview audio |
| `prepare_data.py`, `model.py`, `train.py`, `generate.py` | AI pipeline |

## Technologies
Python 3.12, PyTorch, music21, NumPy, Streamlit, FluidSynth (optional).

## Installation (Windows)
Install Python 3.12, then in the project folder (Command Prompt):

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Preprocess and train
A trained model is included, so these are optional.

```bat
python prepare_data.py --pieces 40
python train.py --epochs 60
```
Both back up what they replace (`data/sequences.backup.pkl`, `models/backups/`).

## Launch
```bat
streamlit run app.py
```

## Generate and download
In the app, open **Compose**, choose settings, select **Generate music**, then download MIDI or WAV.
From the command line:

```bat
python generate.py --length 150 --temperature 0.9 --bpm 96 --instrument Flute --seed 42
```
Files are saved in `output/`.

## Audio
Without FluidSynth, the app plays a simple built-in synth rendering of the MIDI notes.
For soundfont quality, download FluidSynth from https://github.com/FluidSynth/fluidsynth/releases,
add its `bin` folder to PATH, and put a General MIDI `.sf2` file in `assets/soundfonts/`
(or set `SOUNDFONT_PATH`). On Linux: `sudo apt-get install fluidsynth fluid-soundfont-gm`.

## Limitations
Melodies are monophonic. The dataset is small, so output can repeat training phrases.

## Acknowledgement
Completed as Task 03 of the CodeAlpha Artificial Intelligence Internship.
Chorale data comes from the music21 corpus.
