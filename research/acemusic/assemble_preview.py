"""Build a preview game where the catalog songs are replaced by their ACE Music remakes.

    python research/acemusic/assemble_preview.py OUTPUT BASE_DOCS DEST

OUTPUT is a checkout of the ace-remake-output branch (songs/NNN-title/). BASE_DOCS is a game
directory (index.html + audio/); it is copied to DEST and left as it was. Each remade song keeps
its catalog title, place, genre and icon, and takes the remake's tempo, bars and audio. Its three
charts are rebuilt from the melody onsets (the remake's full chart) with game_ace.level_charts:
quarter and eighth notes only, and no taps where the audio is quiet
(before the music starts or in a break). Whole bars of rest at the start are cut,
with their audio, so the first taps come right after the count-in. They are kept in the stage's `levels`, and a menu beside the genre
menu (おすすめ / やさしい / ふつう / むずかしい) switches them. おすすめ follows the catalog order:
Easy for the first third of the songs, Normal for the middle third, Hard for the last third.
Songs that were not remade stay as they were. Preview only: never point DEST at the repository's docs/.
"""
import json, re, shutil, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "jpop"))
from game_song import onsets  # noqa: E402
sys.path.insert(0, str(HERE))
from game_ace import level_charts, audible_beats, lead_rest_bars, trim_audio, onset_curve  # noqa: E402


def density(stage):
    return len(onsets(stage)) / max(1, len(stage["bars"]))


GENRE_SELECT = '<select id="songGenre" aria-label="ジャンル"><option value="">全ジャンル</option></select>'
GENRE_HOOK = "$('songGenre').onchange=renderSongs;renderSongs();"
LEVEL_JS = (
    "const levelNames={auto:'譜面: おすすめ',easy:'譜面: やさしい',normal:'譜面: ふつう',hard:'譜面: むずかしい'};"
    "for(const k in levelNames)$('songLevel').add(new Option(levelNames[k],k));"
    "function applyLevel(l){for(const s of stages)if(s.levels)s.bars=s.levels[l]||s.levels.auto}"
    "$('songLevel').value=levelNames[safeGet('bp-level')]?safeGet('bp-level'):'auto';applyLevel($('songLevel').value);"
    "$('songLevel').onchange=()=>{safeSet('bp-level',$('songLevel').value);applyLevel($('songLevel').value);setStage(stage)};")


def add_level_picker(html):
    """A chart-level menu beside the genre menu. Songs with `levels` switch their chart;
    おすすめ follows the catalog order (see the module docstring). Other songs keep theirs."""
    if 'id="songLevel"' in html:
        return html
    if html.count(GENRE_SELECT) != 1 or html.count(GENRE_HOOK) != 1:
        raise SystemExit("the game's song menu changed; update add_level_picker")
    html = html.replace(GENRE_SELECT, GENRE_SELECT + ' <select id="songLevel" aria-label="譜面の難しさ"></select>')
    return html.replace(GENRE_HOOK, GENRE_HOOK + LEVEL_JS)


SPACING_OLD = "const t=swingBeat(beat,ratio),p=4*weight/total;"
SPACING_NEW = "const t=swingBeat(beat,ratio),p=t;"


def linear_score(html):
    """Place each note at its time, so the score scrolls at one steady speed. The game
    spaced notes like engraved music (short notes closer together) while scrolling on
    a time axis, so notes sped up and slowed down with their lengths."""
    if SPACING_NEW in html:
        return html
    if html.count(SPACING_OLD) != 1:
        raise SystemExit("the game's score spacing changed; update linear_score")
    return html.replace(SPACING_OLD, SPACING_NEW)


SYNC_FILE = "sync.mp3"
# Per song: the remake's true tempo (ACE plays some songs a few tenths of a percent off the score's
# Q: tempo) and where score beat 0 falls in its mp3, measured by tempofit.py. Count-in, chart and
# music then share one beat grid.
SYNC_PATH = HERE / "sync_fit.json"
SYNC = json.loads(SYNC_PATH.read_text(encoding="utf-8")) if SYNC_PATH.exists() else {}
TEMPO_SHOW = [("'♩ = '+stages[i].bpm", "'♩ = '+Math.round(stages[i].bpm)"),
              ("' · '+st.bpm+' BPM</small>", "' · '+Math.round(st.bpm)+' BPM</small>")]


def round_tempo_labels(html):
    """Measured tempi have decimals; menus show whole BPM."""
    for a, b in TEMPO_SHOW:
        if b not in html:
            if html.count(a) != 1:
                raise SystemExit("the game's tempo label changed; update round_tempo_labels")
            html = html.replace(a, b)
    return html


def make_sync_reference(audio_dir):
    """A 1 s mp3, encoded like the songs, with one click at 0.5 s. Returns where an exact decoder
    (ffmpeg, which honours the encoder delay in the LAME header) puts the click, in seconds."""
    import subprocess, tempfile
    import numpy as np
    rate = 44100
    y = np.zeros(rate, np.float32)
    y[rate // 2:rate // 2 + 44] = np.hanning(44) * .9
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / "click.raw"
        raw.write_bytes((y * 32767).astype("<i2").tobytes())
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "s16le", "-ar", str(rate), "-ac", "1", "-i", str(raw),
                        "-c:a", "libmp3lame", "-b:a", "192k", str(audio_dir / SYNC_FILE)], check=True)
    pcm = subprocess.run(["ffmpeg", "-v", "error", "-i", str(audio_dir / SYNC_FILE), "-f", "s16le", "-ac", "1", "-"],
                         capture_output=True, check=True).stdout
    d = np.abs(np.frombuffer(pcm, "<i2").astype(float))
    return round(int(d.argmax()) / rate, 6)


DECODE_OLD = "source.connect(gain).connect(master);source.start(t);add(source);"
DECODE_NEW = ("source.connect(gain).connect(master);{const sh=decodeShift||0;if(sh>=0)source.start(t,sh);else source.start(t-sh)}"
              "add(source);")
LOAD_OLD = "const response=await fetch('./audio/'+row.file,{cache:'force-cache'});"
DECODE_FN = ("let decodeShift=null;async function measureDecodeShift(){if(decodeShift!==null)return;decodeShift=0;"
             "try{const r=await fetch('./audio/" + SYNC_FILE + "',{cache:'force-cache'});if(!r.ok)return;"
             "const b=await ac.decodeAudioData(await r.arrayBuffer()),d=b.getChannelData(0);let m=0,k=0;"
             "for(let i=0;i<d.length;i++){const a=Math.abs(d[i]);if(a>m){m=a;k=i}}"
             "const s=k/b.sampleRate-SYNC_REF;if(Math.abs(s)<.1)decodeShift=Math.abs(s)<.0003?0:s}catch{}}\n")


def decoder_sync(html, ref):
    """Music in time with the count-in on every browser. Browsers differ in how much of an mp3's
    encoder delay they drop (Chrome drops all of it, some decoders none, about 25 ms). The game
    decodes a reference click once, measures where it lands and starts every song that much
    earlier or later. The count-in and the chart use the audio clock, so they stay exact."""
    if "measureDecodeShift" in html:
        return html
    if html.count(DECODE_OLD) != 1 or html.count(LOAD_OLD) != 1 or html.count("async function loadRecordedBacking(st){") != 1:
        raise SystemExit("the game's audio start changed; update decoder_sync")
    html = html.replace(DECODE_OLD, DECODE_NEW)
    html = html.replace(LOAD_OLD, "await measureDecodeShift();" + LOAD_OLD)
    return html.replace("async function loadRecordedBacking(st){",
                        f"const SYNC_REF={ref};" + DECODE_FN + "async function loadRecordedBacking(st){")


TAP_OLD = re.compile(r"const rate=ac\.sampleRate,len=Math\.ceil\(rate\*\.045\);tapSample=.*?\(rate\*\.006\)\)\}\}", re.S)
TAP_NEW = ("const rate=ac.sampleRate,len=Math.ceil(rate*.16);tapSample=ac.createBuffer(1,len,rate);"
           "const data=tapSample.getChannelData(0);let ph=0,lo=0,hi=0,prev=0,peak=0;"
           "for(let i=0;i<len;i++){const t=i/rate,r=Math.random()*2-1;"
           "ph+=2*Math.PI*(165+260*Math.exp(-t*38))/rate;"            # drum body: pitch falls 425 -> 165 Hz
           "const body=Math.sin(ph)*Math.exp(-t*24);"
           "hi=r-prev;prev=r;lo+=.35*(hi-lo);"                          # band of noise: the snare-like rattle
           "const rattle=lo*Math.exp(-t*34)*.55,click=hi*Math.exp(-t*420)*.5;"  # stick attack
           "data[i]=(body+rattle+click)*Math.min(1,i/(rate*.0008))*Math.min(1,(len-1-i)/(rate*.012));"
           "peak=Math.max(peak,Math.abs(data[i]))}"
           "for(let i=0;i<len;i++)data[i]*=.95/peak}")


def drum_tap(html):
    """A tap that sounds like hitting a drum: a stick click, a body that drops in pitch and a short
    rattle, loud enough to hear over the music (the old tap was a 45 ms tick at a quarter of the
    music's level). Every audio engine plays this same sample."""
    if "len=Math.ceil(rate*.16)" in html:
        return html
    if len(TAP_OLD.findall(html)) != 1:
        raise SystemExit("the game's tap sound changed; update drum_tap")
    return TAP_OLD.sub(lambda m: TAP_NEW, html)


def phrase_end(start_bar, lead, n):
    """Where the chart stops: the last end of a 4-bar phrase of the score that leaves two bars of
    music for the fade-out (the remake's mp3 holds `n` bars from score bar `start_bar`)."""
    for end in range(n - 2, lead + 8, -1):
        if (start_bar + end) % 4 == 0:
            return end
    return n


FADE_PATCHES = [
    # the mp3 now runs past the last bar while it fades out
    ("buffer.duration>expected+2", "buffer.duration>expected+8"),
    # keep the music playing through its fade when the results come up; the next stop() ends it
    ("source.connect(gain).connect(master);{const sh=decodeShift",
     "musicSource=source;source.connect(gain).connect(master);{const sh=decodeShift"),
    ("stop();$('status').textContent='演奏終了'",
     "{const ms=musicSource;sources=sources.filter(n=>n!==ms);stop();fadingMusic=ms}$('status').textContent='演奏終了'"),
    ("function stop(){",
     "let musicSource=null,fadingMusic=null;function stop(){if(fadingMusic){try{fadingMusic.stop()}catch{}fadingMusic=null}"),
]


def fade_out_ending(html):
    """Songs end at a phrase and fade out instead of stopping dead at the last bar."""
    if "fadingMusic" in html:
        return html
    for a, b in FADE_PATCHES:
        if html.count(a) != 1:
            raise SystemExit(f"the game changed near {a!r}; update fade_out_ending")
        html = html.replace(a, b)
    return html


def tap_on(html):
    """The tap sound starts at 80 % (the game set the volume slider to 0 unless a value was saved,
    so most players never heard their taps). A new storage key gives everyone the new default."""
    if "bp-tap-volume-v61" in html:
        return html
    old = "$('tapVolume').value='0';"
    if html.count(old) != 1 or html.count("bp-tap-volume-v44") != 2:
        raise SystemExit("the game's tap volume setting changed; update tap_on")
    return html.replace(old, "$('tapVolume').value='80';").replace("bp-tap-volume-v44", "bp-tap-volume-v61")


def main():
    output, base, dest = map(Path, sys.argv[1:4])
    if dest.resolve() == (HERE.parents[1] / "docs").resolve():
        raise SystemExit("refusing to write into the repository's docs/")
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(base, dest)
    html_path, man_path = dest / "index.html", dest / "audio" / "manifest.json"
    html = html_path.read_text(encoding="utf-8")
    m = re.search(r"^const stages=(.*);$", html, re.M)
    stages = json.loads(m.group(1))
    man = json.loads(man_path.read_text(encoding="utf-8"))
    by_title = {s["title"]: i for i, s in enumerate(stages)}
    tracks = {t["title"]: i for i, t in enumerate(man["tracks"])}
    done, missing = [], []
    for meta_path in sorted(output.glob("songs/*/meta.json")):
        folder = meta_path.parent
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        title = meta["song"]["title"]
        was = meta["song"].get("was", title)  # a new song in another song's catalog place
        if was not in by_title or was not in tracks:
            missing.append(title)
            continue
        old = stages[by_title[was]]
        if was != title:
            old = dict(old, genre=meta["song"]["genre"], icon=meta["song"]["icon"])
        new = json.loads((folder / "stages.json").read_text(encoding="utf-8"))
        tr = json.loads((folder / "tracks.json").read_text(encoding="utf-8"))[0]
        fit = SYNC.get(title)  # measured true tempo and the time of score beat 0 in the remake's mp3
        bpm = fit["bpm"] if fit else new[2]["bpm"]
        zero = fit["zero_ms"] / 1000 if fit else 0.
        n = len(new[2]["bars"])
        charts = level_charts(onsets(new[2]), n, bpm,  # new[2]: the melody onsets
                              audible_beats(folder / tr["file"], bpm, start=zero),
                              onset_curve(folder / tr["file"], bpm, start=zero))
        lead = lead_rest_bars(charts)  # whole bars of rest at the start are cut, with their audio
        end = phrase_end(meta["report"].get("start_bar", 0), lead, n)
        charts = {k: v[lead:end] for k, v in charts.items()}
        bar_s = 4 * 60 / bpm
        fade = min(5., max(3., 2 * bar_s))  # the music goes on past the last bar and fades out
        name = tr["file"].replace(".mp3", f"-s{lead + 1}e{end}.mp3")  # a new name: the game caches by name
        dur, peak = trim_audio(folder / tr["file"], dest / "audio" / name, zero + lead * bar_s,
                               fade_at=(end - lead) * bar_s + 15 / bpm, fade=fade)
        tr = dict(tr, file=name, bars=end - lead, duration=dur, peak=peak)
        tr = dict(tr, bpm=bpm)
        place = by_title[was] / len(stages)
        level = "easy" if place < 1 / 3 else "normal" if place < 2 / 3 else "hard"
        pick = dict(new[0], bars=charts[level])
        stage = dict(title=title, genre=old.get("genre", pick["genre"]), icon=old.get("icon", pick["icon"]),
                     desc=pick["desc"].rsplit(" · ", 1)[0], bpm=bpm, bars=pick["bars"],
                     levels=dict(auto=charts[level], **charts))
        stages[by_title[was]] = stage
        old_file = man["tracks"][tracks[was]]["file"]
        man["tracks"][tracks[was]] = dict(title=title, bpm=tr["bpm"], bars=tr["bars"], swing=.5, file=tr["file"],
                                            peak=tr["peak"], duration=tr["duration"])
        if not any(t["file"] == old_file for t in man["tracks"]):
            (dest / "audio" / old_file).unlink(missing_ok=True)
        done.append(dict(id=meta["song"]["id"], title=title, level=level, bars=tr["bars"], bpm=tr["bpm"],
                         old_per_bar=round(density(old), 2), new_per_bar=round(density(stage), 2)))
    html = html[:m.start(1)] + json.dumps(stages, ensure_ascii=False, separators=(",", ":")) + html[m.end(1):]
    html = fade_out_ending(tap_on(drum_tap(round_tempo_labels(decoder_sync(linear_score(add_level_picker(html)), make_sync_reference(dest / "audio"))))))
    html_path.write_text(html, encoding="utf-8")
    man_path.write_text(json.dumps(man, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(replaced=len(done), not_in_game=missing, songs=done), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
