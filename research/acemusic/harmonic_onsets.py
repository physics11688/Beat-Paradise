"""Attack curves of the pitched instruments (melody and chords) of each ACE song, for the charts.

    python research/acemusic/harmonic_onsets.py OUTPUT CACHE_DIR

OUTPUT is a checkout of the ace-remake-output branch. For every song (songs/NNN-title/) the mp3 is
split into its harmonic and percussive parts (librosa HPSS) and the onset strength of the harmonic
part is saved as CACHE_DIR/<title>.npy (float16, one value per HOP samples at RATE Hz, scaled so 1
is a loud attack for the song). assemble_preview.py reads them: the charts follow where the
melody and the chords start notes, so they change with the song's sections instead of repeating
the drum pattern. Needs librosa; songs already in CACHE_DIR are skipped.
"""
import json, subprocess, sys
from pathlib import Path
import numpy as np

RATE, HOP = 22050, 128


def harmonic_curve(audio):
    import librosa
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(audio), "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"],
                         capture_output=True, check=True).stdout
    y = np.frombuffer(raw, np.int16).astype(np.float32) / 32768
    stft = librosa.stft(y, n_fft=2048, hop_length=HOP)
    harm, _ = librosa.decompose.hpss(stft, margin=2.0)
    env = librosa.onset.onset_strength(S=librosa.amplitude_to_db(np.abs(harm)), sr=RATE, hop_length=HOP)
    return (env / (np.percentile(env, 98) + 1e-9)).astype(np.float16)


def main():
    output, cache = Path(sys.argv[1]), Path(sys.argv[2])
    cache.mkdir(parents=True, exist_ok=True)
    for meta_path in sorted(output.glob("songs/*/meta.json")):
        title = json.loads(meta_path.read_text(encoding="utf-8"))["song"]["title"]
        dst = cache / f"{title}.npy"
        if dst.exists():
            continue
        tr = json.loads((meta_path.parent / "tracks.json").read_text(encoding="utf-8"))[0]
        np.save(dst, harmonic_curve(meta_path.parent / tr["file"]))
        print(title, flush=True)


if __name__ == "__main__":
    main()
