"""
Step 5: Generate new music with the trained model, then convert the
generated token sequence back into a real MIDI file using music21.

Generation works by seeding the model with a short random snippet from the
training data, then repeatedly sampling the next token from the model's
predicted probability distribution (temperature-controlled) and feeding it
back in — the standard autoregressive generation loop.
"""

import argparse
import json
import os
import pickle
import random
import shutil
import subprocess
import uuid
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from music21 import chord, instrument, note, stream, tempo

from model import MusicLSTM

DATA_DIR = Path(__file__).parent / "data"
MODELS_DIR = Path(__file__).parent / "models"
OUTPUT_DIR = Path(__file__).parent / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

INSTRUMENTS = {
    "Piano": instrument.Piano, "Harpsichord": instrument.Harpsichord,
    "Church organ": instrument.Organ, "Acoustic guitar": instrument.AcousticGuitar,
    "Violin": instrument.Violin, "Flute": instrument.Flute,
    "Clarinet": instrument.Clarinet, "Trumpet": instrument.Trumpet,
}


def load_model_and_vocab():
    with open(MODELS_DIR / "vocab.pkl", "rb") as f:
        vocab = pickle.load(f)
    token_to_idx = vocab["token_to_idx"]
    idx_to_token = vocab["idx_to_token"]
    seq_len = vocab["seq_len"]

    model = MusicLSTM(vocab_size=len(token_to_idx))
    model.load_state_dict(torch.load(MODELS_DIR / "music_lstm.pt", map_location="cpu", weights_only=True))
    model.eval()

    return model, token_to_idx, idx_to_token, seq_len


def sample_next_token(logits, temperature: float, generator=None):
    """
    temperature < 1.0 -> more conservative/predictable
    temperature > 1.0 -> more random/experimental
    """
    logits = logits / max(temperature, 1e-6)
    probs = F.softmax(logits, dim=-1)
    idx = torch.multinomial(probs, num_samples=1, generator=generator).item()
    return idx


def generate_sequence(model, token_to_idx, idx_to_token, seq_len: int,
                       length: int = 150, temperature: float = 0.9, seed=None,
                      include_seed: bool = True):
    with open(DATA_DIR / "sequences.pkl", "rb") as f:
        sequences = pickle.load(f)

    rng = random.Random(seed)
    # Skip pieces with unknown tokens (data re-preprocessed but not yet retrained).
    seed_seq = rng.choice([s for s in sequences
                           if len(s) >= seq_len and all(t in token_to_idx for t in s)])
    generator = None if seed is None else torch.Generator().manual_seed(seed)
    start = rng.randint(0, len(seed_seq) - seq_len)
    current = [token_to_idx[t] for t in seed_seq[start:start + seq_len]]

    generated = list(current)

    hidden = None
    input_tensor = torch.tensor([current], dtype=torch.long)

    with torch.no_grad():
        # Warm up hidden state on the seed
        logits, hidden = model(input_tensor, hidden)
        next_logits = logits[0, -1, :]

        for _ in range(length):
            next_idx = sample_next_token(next_logits, temperature, generator)
            generated.append(next_idx)

            step_input = torch.tensor([[next_idx]], dtype=torch.long)
            logits, hidden = model(step_input, hidden)
            next_logits = logits[0, -1, :]

    tokens = [idx_to_token[i] for i in generated[0 if include_seed else seq_len:]]
    return tokens


def tokens_to_midi(tokens: list, output_path: Path, bpm: int = 96, instrument_name: str = "Piano"):
    """Converts note/duration tokens back into a music21 Stream and writes MIDI."""
    s = stream.Stream()
    s.append(INSTRUMENTS[instrument_name]())
    s.append(tempo.MetronomeMark(number=bpm))

    for tok in tokens:
        try:
            pitch_part, dur_part = tok.rsplit("_", 1)
            dur = float(dur_part)
        except ValueError:
            continue

        if pitch_part == "R":
            el = note.Rest()
        elif "." in pitch_part:
            el = chord.Chord(pitch_part.split("."))
        else:
            el = note.Note(pitch_part)

        el.quarterLength = dur
        s.append(el)

    s.write("midi", fp=str(output_path))
    return output_path


def find_soundfont():
    """SOUNDFONT_PATH, then assets/soundfonts/*.sf2, then common Linux paths."""
    local = sorted((Path(__file__).parent / "assets" / "soundfonts").glob("*.sf2"))
    candidates = [os.environ.get("SOUNDFONT_PATH"), *local,
                  "/usr/share/sounds/sf2/FluidR3_GM.sf2",
                  "/usr/share/sounds/sf2/default-GM.sf2",
                  "/usr/share/sounds/sf2/TimGM6mb.sf2"]
    return next((str(p) for p in candidates if p and Path(p).is_file()), None)


def midi_to_audio(midi_path: Path, wav_path: Path) -> bool:
    """MIDI -> WAV with FluidSynth + a General MIDI soundfont. True on success."""
    soundfont = find_soundfont()
    if shutil.which("fluidsynth") is None or soundfont is None:
        return False
    # Options must precede the file arguments (required by Windows builds).
    result = subprocess.run(
        ["fluidsynth", "-ni", "-F", str(wav_path), "-r", "44100", soundfont, str(midi_path)],
        capture_output=True, text=True, timeout=180,
    )
    return result.returncode == 0 and wav_path.exists()


def compose(model_bundle, length=150, temperature=0.9, bpm=96, instrument_name="Piano",
            seed=None, include_seed=True, out=None) -> Path:
    """Generate, write MIDI, and save the settings beside it as <name>.json."""
    model, token_to_idx, idx_to_token, seq_len = model_bundle
    tokens = generate_sequence(model, token_to_idx, idx_to_token, seq_len,
                               length, temperature, seed, include_seed)
    name = out or f"melody_{datetime.now():%Y%m%d-%H%M%S}_{uuid.uuid4().hex[:4]}.mid"
    path = OUTPUT_DIR / Path(name).name
    tokens_to_midi(tokens, path, bpm, instrument_name)
    path.with_suffix(".json").write_text(json.dumps({
        "file": path.name, "created": datetime.now().isoformat(timespec="seconds"),
        "new_events": length, "total_events": len(tokens), "temperature": temperature,
        "bpm": bpm, "instrument": instrument_name, "seed": seed,
        "includes_bach_opening": include_seed,
        "opening_beats": sum(float(t.rsplit("_", 1)[1]) for t in tokens[:seq_len]) if include_seed else 0,
    }, indent=2), encoding="utf-8")
    return path


def main():
    parser = argparse.ArgumentParser(description="Generate music from the trained LSTM.")
    parser.add_argument("--length", type=int, default=150, help="Number of new events")
    parser.add_argument("--temperature", type=float, default=0.9, help="Sampling temperature")
    parser.add_argument("--bpm", type=int, default=96)
    parser.add_argument("--instrument", choices=list(INSTRUMENTS), default="Piano")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for reproducibility")
    parser.add_argument("--out", default=None, help="Output filename (default: unique name)")
    args = parser.parse_args()

    path = compose(load_model_and_vocab(), args.length, args.temperature, args.bpm,
                   args.instrument, args.seed, out=args.out)
    print(f"Saved generated music to {path}")
    if midi_to_audio(path, path.with_suffix(".wav")):
        print(f"Also rendered audio to {path.with_suffix('.wav')}")
    else:
        print("(No WAV: FluidSynth or a soundfont was not found. See README.)")


if __name__ == "__main__":
    main()
