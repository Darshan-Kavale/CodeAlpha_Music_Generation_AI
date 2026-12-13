"""Reads notes from a generated MIDI file and renders a simple built-in audio preview."""
import io
import wave

import numpy as np
from music21 import midi

RATE = 22050
# harmonic strengths, decay per second (0 = sustained)
TIMBRES = {
    "Piano": ((1, .5, .25, .1), 2.5), "Harpsichord": ((1, .8, .6, .4, .3), 4),
    "Church organ": ((1, .8, .1, .5, 0, .2), 0), "Acoustic guitar": ((1, .6, .3, .1), 3),
    "Violin": ((1, .5, .35, .25, .15), 0), "Flute": ((1, .15, .05), 0),
    "Clarinet": ((1, 0, .5, 0, .25), 0), "Trumpet": ((1, .7, .5, .35, .2), 0),
}


def read_notes(path):
    """Return ([(start_beat, length_beats, midi_pitch)], bpm)."""
    mf = midi.MidiFile()
    mf.open(str(path))
    try:
        mf.read()
    finally:
        mf.close()
    notes, bpm = [], 120.0
    for track in mf.tracks:
        tick, active = 0, {}
        for e in track.events:
            if e.isDeltaTime():
                tick += e.time
                continue
            beat = tick / mf.ticksPerQuarterNote
            if e.type == midi.MetaEvents.SET_TEMPO:
                bpm = 60_000_000 / int.from_bytes(e.data, "big")
            elif e.type == midi.ChannelVoiceMessages.NOTE_ON and e.velocity:
                active[e.pitch] = beat
            elif e.type in (midi.ChannelVoiceMessages.NOTE_OFF, midi.ChannelVoiceMessages.NOTE_ON):
                if e.pitch in active:
                    start = active.pop(e.pitch)
                    notes.append((start, beat - start, e.pitch))
    return sorted(notes), bpm


def preview_wav(path, instrument="Piano") -> bytes:
    notes, bpm = read_notes(path)
    if not notes:
        raise ValueError("This MIDI file has no notes to play.")
    spb = 60 / bpm
    harmonics, decay = TIMBRES.get(instrument, TIMBRES["Piano"])
    audio = np.zeros(int(max(s + d for s, d, _ in notes) * spb * RATE) + RATE // 4)
    for start, length, pitch in notes:
        t = np.arange(int(length * spb * RATE)) / RATE
        freq = 440 * 2 ** ((pitch - 69) / 12)
        tone = sum(a * np.sin(2 * np.pi * freq * k * t) for k, a in enumerate(harmonics, 1))
        env = np.minimum(1, np.minimum(t / .01, (t[::-1]) / .04)) * np.exp(-decay * t)
        i = int(start * spb * RATE)
        audio[i:i + len(t)] += tone * env
    audio *= .8 / max(np.abs(audio).max(), 1e-9)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(RATE)
        w.writeframes((audio * 32767).astype("<i2").tobytes())
    return buf.getvalue()
