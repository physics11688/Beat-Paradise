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
import json, re, shutil, subprocess, sys
import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "jpop"))
from game_song import onsets  # noqa: E402
from abc_score import parse  # noqa: E402
sys.path.insert(0, str(HERE))
from game_ace import climax_bar, level_charts, audible_beats, lead_rest_bars, trim_audio, onset_curve, swing_ratio, curve_strength, audio_taps, drum_bands, sustain_test  # noqa: E402
import os  # noqa: E402
ONSETS = Path(os.environ.get("ACE_ONSETS", HERE / "onsets"))  # harmonic_onsets.py output


GENRE_OLD = "for(const g of ['pop','rock','funk','latin','electro','march','ballad','chiptune','hiphop','jazz','bossa','samba','ska','fusion','bigband','orchestra','citypop','celtic','custom']){$('songGenre').add(new Option(g==='custom'?'My Music':g.toUpperCase(),g))}"
GENRE_NEW = ("$('songGenre').add(new Option('🆕 新曲','__new'));$('songGenre').add(new Option('🔄 曲・譜面を更新','__upd'));"
             "for(const g of [...new Set(stages.map(s=>s.genre||'funk'))].sort()){$('songGenre').add(new Option(g==='custom'?'My Music':g.toUpperCase(),g))}")
MATCH_OLD = "const match=(!genre||genre===(st.genre||'funk'))"
MATCH_NEW = "const match=(!genre||(genre==='__new'?!!st.isNew:genre==='__upd'?!!st.updated:genre===(st.genre||'funk')))"


def new_song_filter(html):
    """Genre menu: 新曲 and 更新 entries, and only the genres that have songs."""
    for a, b in ((GENRE_OLD, GENRE_NEW), (MATCH_OLD, MATCH_NEW)):
        if b not in html:
            assert html.count(a) == 1, a[:40]
            html = html.replace(a, b)
    return html


def density(stage):
    if not stage.get("bars"):
        return 0
    return len(onsets(stage)) / max(1, len(stage["bars"]))


GENRE_SELECT = '<select id="songGenre" aria-label="ジャンル"><option value="">全ジャンル</option></select>'
GENRE_HOOK = "$('songGenre').onchange=renderSongs;renderSongs();"
LEVEL_JS = (
    "const levelNames={auto:'譜面: おすすめ',easy:'譜面: やさしい',normal:'譜面: ふつう',hard:'譜面: むずかしい',perc:'譜面: パーカス'};"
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


def song_bars(score, b0, beats, half=1):
    """Bar starts (beats from the mp3's start) of the song's own meter, over the `beats` the mp3
    charts, and the score bar number of the first. 2/4 and 4/4 make 4-beat bars; 3/4 makes 3-beat
    bars, 6/8 bars of three quarter beats, 5/4 five."""
    s = parse(score)
    size = s["bar"] / 8 / half  # 32nds -> beats (in half time when the score runs double)
    while size < 3 - 1e-9:  # 2/4 (or 4/4 in half time) bars pair up into 4-beat bars
        size *= 2
    k0 = int(-(-(b0 - 1e-9) // size))  # first whole bar at or after the mp3's start
    starts, k = [], k0
    while k * size - b0 <= beats + 1e-9:
        starts.append(k * size - b0); k += 1
    return starts, k0


ENDS_AFTER = {"chorus"}            # a song ends best when a chorus has just finished
ENDS_BEFORE = {"outro", "silence"}  # or where the outro begins


def song_end(score, b0, starts, first, lead, p, tail, half=1):
    """Where the chart stops (bar index), where the fade-out starts (s from the mp3's bar 0) and its
    length. Ends after the last chorus, or where the outro begins, when the mp3 holds music for a
    fade after it; otherwise plays to the last bar and fades over it and what follows."""
    s = parse(score)
    secs = [(pos / 8 / half - b0, name.lower()) for pos, name in s["sections"]]
    nb = len(starts) - 1
    bar_s = (starts[1] - starts[0]) * p if nb else 4 * p
    cands = []
    for k in range(1, len(secs)):
        at, prev, nxt = secs[k][0], secs[k - 1][1], secs[k][1]
        if prev not in ENDS_AFTER and nxt not in ENDS_BEFORE:
            continue
        e = min(range(len(starts)), key=lambda i: (abs(starts[i] - at), -i))  # nearest barline
        room = (starts[-1] - starts[e]) * p + tail
        if e - lead >= 20 and e < nb and room >= 3:  # at least 20 bars of play
            cands.append((prev in ENDS_AFTER, e, min(5., max(3., 2 * bar_s), room)))
    if cands:  # the last chorus end, else the last outro start
        _, e, fade = max(cands)
        return e, starts[e] * p + p / 4, fade
    # the last chorus runs to the end of the recording: play it all, fade over the last bar
    fade = bar_s + max(0., min(tail, 6.))
    return nb, starts[nb] * p - bar_s, fade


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


BAR_HELPERS = ("const barStartCache=new WeakMap();function barStarts(st){let m=barStartCache.get(st.bars);if(!m){m=[0];"
               "for(const bar of st.bars)m.push(m[m.length-1]+bar.reduce((a,n)=>a+n[0],0));barStartCache.set(st.bars,m)}"
               "return m}function barStart(st,i){const m=barStarts(st);return m[Math.min(i,m.length-1)]}"
               "function barBeats(st,i){const m=barStarts(st);return m[i+1]-m[i]}"
               "function totalBeats(st){const m=barStarts(st);return m[m.length-1]}"
               "function barIndexAt(m,b){let lo=0,hi=m.length-2;while(lo<hi){const mid=(lo+hi+1)>>1;if(m[mid]<=b)lo=mid;"
               "else hi=mid-1}return Math.max(0,lo)}function barAt(st,b){return barIndexAt(barStarts(st),b)}"
               "function meterMark(st,j,x){const n=barBeats(st,j),prev=j?barBeats(st,j-1):4;if(Math.abs(n-prev)<1e-9)return '';"
               "const top=Number.isInteger(n)?n:n*2,bottom=Number.isInteger(n)?4:8;return '<text x=\"'+(x+2)+'\" y=\"22\" "
               "font-size=\"13\" font-weight=\"700\" fill=\"#262330\">'+top+'/'+bottom+'</text>'}")
METER_PATCHES = [
    ("function notesFor(st){", BAR_HELPERS + "function notesFor(st){"),
    ("st.bars.forEach((bar,i)=>{let b=i*4;", "st.bars.forEach((bar,i)=>{let b=barStart(st,i);"),
    ("times[times.length-1]=4;positions[positions.length-1]=4;",
     "{const L=bar.reduce((a,n)=>a+n[0],0);times[times.length-1]=L;positions[positions.length-1]=L}"),
    ("return {bars,minDev,maxDev};", "return {bars,minDev,maxDev,starts:barStarts(st)};"),
    ("i=Math.floor(b/4);if(i>=map.bars.length)return b;",
     "i=barIndexAt(map.starts,b);if(b>=map.starts[map.starts.length-1])return b;"),
    ("const {times,positions}=map.bars[i],t=b-i*4;", "const {times,positions}=map.bars[i],t=b-map.starts[i];"),
    ("return i*4+positions[k]", "return map.starts[i]+positions[k]"),
    ("const gap=4-map.bars[i-1].positions[k];", "const gap=(map.starts[i]-map.starts[i-1])-map.bars[i-1].positions[k];"),
    ("const x=scoreX(i*4,w);", "const x=scoreX(map.starts[Math.min(i,map.starts.length-1)],w);"),
    ("total=scoreX(bars.length*4,w)", "total=scoreX(totalBeats(st),w)"),
    ("s+=rhythmGlyphs(bar,scoreX(j*4,w),j,w,map.bars[j].positions)",
     "s+=meterMark(st,j,scoreX(map.starts[j],w))+rhythmGlyphs(bar,scoreX(map.starts[j],w),j,w,map.bars[j].positions)"),
    ("Math.min(stages[stage].bars.length*4,scoreViewBeat)", "Math.min(totalBeats(stages[stage]),scoreViewBeat)"),
    ("const expected=st.bars.length*4*60/st.bpm", "const expected=totalBeats(st)*60/st.bpm"),
    ("for(let i=4;i>0;i--)synthTone(ac,master,add,t-i*p,i===4?72:67,.09,.075,'sine');",
     "{const ci=Math.min(4,Math.max(2,Math.round(barBeats(st,0))));for(let i=ci;i>0;i--)"
     "synthTone(ac,master,add,t-i*p,i===ci?72:67,.09,.075,'sine')}"),
    ("for(let i=0;i<st.bars.length*4;i++)synthTone(ac,master,add,t+i*p,i%4===0?72:67,.045,.055,'sine');",
     "for(let j=0;j<st.bars.length;j++)for(let k=0;k<barBeats(st,j)-1e-9;k++)"
     "synthTone(ac,master,add,t+(barStart(st,j)+k)*p,k===0?72:67,.045,.055,'sine');"),
    ("scrollScore(Math.max(0,b),b<stages[stage].bars.length*4)", "scrollScore(Math.max(0,b),b<totalBeats(stages[stage]))"),
    ("Math.floor(b/4)+1)+' 小節 / '", "barAt(stages[stage],b)+1)+' 小節 / '"),
    ("b/(stages[stage].bars.length*4)", "b/totalBeats(stages[stage])"),
    ("if(b>=stages[stage].bars.length*4+", "if(b>=totalBeats(stages[stage])+"),
]


def variable_meter(html):
    """Bars may hold any number of beats (3/4, 6/8, a bar of 2 in the middle): the game takes each
    bar's length from its notes instead of assuming four beats. A meter change shows on the score."""
    if "function barStarts(" in html:
        return html
    for a, b in METER_PATCHES:
        if html.count(a) != 1:
            raise SystemExit(f"the game changed near {a!r}; update variable_meter")
        html = html.replace(a, b)
    if html.count("barIndex*4+beat") != 2:
        raise SystemExit("the game's score marks changed; update variable_meter")
    return html.replace("barIndex*4+beat", "barStart(stages[stage],barIndex)+beat")


SCALE_PATCHES = [
    # room between every two neighbouring symbols, from their ink (a lone sixteenth's flag
    # reaches 16 units to the right), not only from the shortest note value
    ("let shortest=1;for(const {positions} of map.bars){for(let k=1;k<positions.length;k++)shortest=Math.min(shortest,"
     "positions[k]-positions[k-1])}\n let glyphScale=Math.min(1,beatPx*shortest/13);",
     "let glyphScale=1;st.bars.forEach((bar,i)=>{const pos=map.bars[i].positions;for(let k=0;k+1<bar.length;k++){"
     "const gap=pos[k+1]-pos[k],need=scoreInk(bar,k).right+scoreInk(bar,k+1).left+3;"
     "glyphScale=Math.min(glyphScale,beatPx*gap/need)}});"),
    ("const beatPx=Math.min(68,available/(lookahead+map.maxDev-map.minDev));\n const anchor=base-map.minDev*beatPx;",
     "let beatPx=Math.min(68,available/(lookahead+map.maxDev-map.minDev));"),
    (" const w=beatPx/glyphScale,viewHeight=",
     " if(glyphScale<.85){const k=Math.min(150/beatPx,.85/glyphScale);beatPx*=k;glyphScale=Math.min(1,glyphScale*k)}\n"
     " const anchor=base-map.minDev*beatPx;const w=beatPx/glyphScale,viewHeight="),
]


def readable_score(html):
    """Dense bars (sixteenths at a barline) used to shrink every note on the score to half size, and
    a sixteenth's flag could still run into the next rest. Now every pair of neighbouring symbols
    gets room for its ink, and the score gets wider (fewer beats in view) so notes stay at least
    85 % size."""
    if "glyphScale<.85" in html:
        return html
    for a, b in SCALE_PATCHES:
        if html.count(a) != 1:
            raise SystemExit(f"the game changed near {a!r}; update readable_score")
        html = html.replace(a, b)
    return html


SWING_LABEL_OLD = ("if(st.swing)s+='<text x=\"'+FIRST_X+'\" y=\"15\" font-size=\"12\" font-style=\"italic\">Swing ' + "
                   "Math.round(st.swing*100) + '%</text>';else if(swingRatio(st)>.5)")


def triplet_swing_label(html):
    """Swung songs show the usual swing mark (two eighths = a triplet quarter and eighth, the middle
    note left out) instead of a percentage; taps still follow the measured swing."""
    if html.count(SWING_LABEL_OLD) != 1:
        if "if(swingRatio(st)>.5)s+='<g transform" in html:
            return html
        raise SystemExit("the game's swing label changed; update triplet_swing_label")
    return html.replace(SWING_LABEL_OLD, "if(swingRatio(st)>.5)")


FEEDBACK_PATCHES = [
    # below the big judgment: early or late in words, not "-46ms"
    ("$('timingDelta').textContent=parts?parts[2]:'';",
     "$('timingDelta').textContent=parts&&!text.startsWith('PERFECT')?(parseFloat(parts[2])<0?'◀ はやい':'おそい ▶'):'';"),
    # GOOD and OK get their own colours instead of looking like MISS
    ("j.dataset.grade=text.startsWith('PERFECT')?'perfect':good?'great':'miss';",
     "j.dataset.grade=text.startsWith('PERFECT')?'perfect':text.startsWith('GREAT')?'great':"
     "text.startsWith('GOOD')?'good':text.startsWith('OK')?'ok':'miss';"),
    # on the score: the note turns the judgment's colour and gets a mark (◎ ○ △ ×) under it
    ("const color=n.state===2?'#c44262':Math.abs(n.error)<=20?'#008d76':'#bd7d14';",
     "const a=Math.abs(n.error),color=n.state===2?'#c44262':a<=10?'#d18b00':a<=25?'#00a383':a<=45?'#e06d00':'#8a7f99';"),
    ("e.textContent=n.state===2?'MISS':(n.error>0?'+':'')+Math.round(n.error)",
     "e.setAttribute('font-size','14');e.setAttribute('font-weight','700');"
     "e.textContent=n.state===2?'×':a<=10?'◎':a<=25?'○':a<=45?'△':'・'"),
    # the playhead sits further right, so the notes just played stay in view with their marks
    ("base=Math.max(SCORE_CLEF+15,Math.min(92,width*.19))", "base=Math.max(SCORE_CLEF+15,Math.min(150,width*.3))"),
]


def clear_feedback(html):
    """Whether a tap was good, at a glance: PERFECT / GREAT / GOOD / OK in their own colours with
    はやい or おそい under them, and the note on the score coloured and marked where it can be seen."""
    if "'◀ はやい'" in html:
        return html
    for a, b in FEEDBACK_PATCHES:
        if html.count(a) != 1:
            raise SystemExit(f"the game changed near {a!r}; update clear_feedback")
        html = html.replace(a, b)
    return html


JUICE_PATCHES = [
    # the PERFECT chime is on unless the player turns it off
    ('<input id="accentEnabled" type="checkbox">', '<input id="accentEnabled" type="checkbox" checked>'),
    # pops and the PERFECT ripple also in low-latency mode: they run in the frame loop,
    # after the tap is judged and sounded, as compositor animations
    ("(latencyPriority&&el.id!=='countBig')",
     "(latencyPriority&&!['countBig','judgment','combo','comboBanner'].includes(el.id))"),
    ("el.animate([{transform:'scale(.92)'},{transform:'scale(1.10)',offset:.42},{transform:'scale(1)'}],{duration:210,easing:'ease-out'})}",
     "const big=el.id==='judgment'&&el.textContent==='PERFECT'?1.32:el.id==='combo'?1.25:1.10;"
     "el.animate([{transform:'scale(.92)'},{transform:'scale('+big+')',offset:.42},{transform:'scale(1)'}],{duration:big>1.2?260:210,easing:'ease-out'})}"),
    ("if(!reducedFx.matches&&!latencyPriority){const root=$('perfectRing')", "if(!reducedFx.matches){const root=$('perfectRing')"),
    # every 10 in a row: a banner, a burst and a rising chime
    ("const milestone=run.combo===12||run.combo%24===0;", "const milestone=run.combo>=10&&run.combo%10===0;"),
    ("if(item.milestone&&!latencyPriority){burst(24);restartPop($('comboBanner'))}",
     "if(item.milestone){burst(24);restartPop($('comboBanner'));comboChime(run.combo)}"),
    # the combo number jumps on each hit
    ("$('combo').textContent=run.combo;", "$('combo').textContent=run.combo;if(run.combo)restartPop($('combo'));"),
    # the tapped note bursts in the judgment's colour
    ("e.textContent=n.state===2?'×':a<=10?'◎':a<=25?'○':a<=45?'△':'・'}",
     "e.textContent=n.state===2?'×':a<=10?'◎':a<=25?'○':a<=45?'△':'・';"
     "if(n.state===1&&a<=45&&!reducedFx.matches)hitRing(g.head,color,a<=10)}"
     "function hitRing(h,color,big){const sc=$('score'),head=$('playhead');if(!sc||!head)return;let r=sc.querySelector('.hitRing');"
     "if(!r){r=document.createElement('i');r.className='hitRing';sc.append(r)}r.style.left=head.style.left;r.style.borderColor=color;"
     "r.getAnimations().forEach(a=>a.cancel());r.animate([{transform:'translate(-50%,-50%) scale(.3)',opacity:1},"
     "{transform:'translate(-50%,-50%) scale('+(big?1.5:1.15)+')',opacity:0}],{duration:big?300:240,easing:'ease-out'})}"
     "function comboChime(c){if(!$('accentEnabled').checked||!ac||ac.state!=='running')return;"
     "const t=ac.currentTime+.02,base=c>=50?79:c>=30?76:72;[0,4,7,12].forEach((d,i)=>tone(t+i*.055,base+d,.07,i===3?.3:.12,'triangle'))}"),
]


def juicy_hits(html):
    """Make a run of good taps feel good: the PERFECT chime on by default, a burst on the tapped
    note, a bigger PERFECT pop, sparks and a ripple, the combo number jumping, and a banner with a
    rising chime every 10 in a row."""
    if "function hitRing(" in html:
        return html
    for a, b in JUICE_PATCHES:
        if html.count(a) != 1:
            raise SystemExit(f"the game changed near {a!r}; update juicy_hits")
        html = html.replace(a, b)
    return html


SWING_ALWAYS = {"jazz", "bigband"}  # these swing all the way through


def swing_bars(strength, starts, swing):
    """The bars whose off-beat eighths are played swung, for a song that swings only in places.
    A bar swings when the music hits clearly harder at the swung place than at the straight
    eighth; a bar with no clear off-beat keeps its neighbour's feel, and a lone bar that differs
    from both neighbours follows them, so the mark does not flicker."""
    feel = []
    for j in range(len(starts) - 1):
        sw = sum(strength(b + swing) for b in np.arange(starts[j], starts[j + 1] - .5))
        st = sum(strength(b + .5) for b in np.arange(starts[j], starts[j + 1] - .5))
        feel.append(None if max(sw, st) < .25 else sw > 1.1 * st)
    last = True
    for j, f in enumerate(feel):
        feel[j] = last = last if f is None else f
    for j in range(1, len(feel) - 1):
        if feel[j - 1] == feel[j + 1] != feel[j]:
            feel[j] = feel[j - 1]
    return [j for j, f in enumerate(feel) if f]


SWING_MARK_RE = re.compile(r"if\(swingRatio\(st\)>\.5\)s\+=('<g transform=\"translate\('\+FIRST_X\+' 2\)\".*?</g>');")
BAR_SWING_PATCHES = [
    ("function swingBeat(b,r){",
     "function barSwing(st,i){const r=swingRatio(st);return r>.5&&st.swingBars&&!st.swingBars.includes(i)?.5:r}"
     "function swingBeat(b,r){"),
    ("timeBeat:swingBeat(b,ratio)", "timeBeat:swingBeat(b,barSwing(st,i))"),
    ("const bars=st.bars.map(bar=>{", "const bars=st.bars.map((bar,bi)=>{const ratio=barSwing(st,bi);"),
    ("bars.forEach((bar,j)=>{s+=meterMark(", "bars.forEach((bar,j)=>{s+=swingMark(st,j,scoreX(map.starts[j],w))+meterMark("),
    ("+(swingRatio(stages[i])>.5?' · SWING':'')", ""),
    ("'+(swingRatio(st)>.5?'SWING · ':'')+'", ""),
]


def bar_swing(html):
    """Swing marked where it is played: the triplet swing mark (two eighths = a triplet quarter and
    eighth) at the first bar of each swung passage and "Even" where straight eighths come back,
    taps timed bar by bar. A song with no swingBars list swings throughout, as before."""
    if "function barSwing(" in html:
        return html
    m = SWING_MARK_RE.search(html)
    if not m:
        raise SystemExit("the game's swing mark changed; update bar_swing")
    mark = m.group(1).replace("'+FIRST_X+'", "'+(x+4)+'")
    html = html[:m.start()] + html[m.end():]
    html = html.replace("function meterMark(st,j,x){",
                        "function swingMark(st,j,x){const r=barSwing(st,j)>.5,p=j>0&&barSwing(st,j-1)>.5;"
                        "if(r&&!p)return " + mark + ";if(!r&&p)return '<text x=\"'+(x+4)+'\" y=\"15\" font-size=\"12\" "
                        "font-weight=\"700\" font-style=\"italic\">Even</text>';return ''}function meterMark(st,j,x){", 1)
    for a, b in BAR_SWING_PATCHES:
        if html.count(a) != 1:
            raise SystemExit(f"the game changed near {a!r}; update bar_swing")
        html = html.replace(a, b)
    return html


SIMPLE_SETTINGS = [
    # always the fastest path: the tap sound starts on the main thread at once (no Worklet hop)
    ("$('audioEngine').value=['legacy','worklet','direct','shared'].includes(safeGet('bp-audio-engine-v44'))?safeGet('bp-audio-engine-v44'):'legacy';",
     "$('audioEngine').value='legacy';"),
    ("latencyPriority=safeGet('bp-latency-mode')!==false;", "latencyPriority=true;"),
    # the choices and the diagnostics they needed are hidden
    ('<label><span>音声エンジン</span><select id="audioEngine">', '<label hidden><span>音声エンジン</span><select id="audioEngine">'),
    ('<label><span>低遅延優先（演出を簡略化）</span>', '<label hidden><span>低遅延優先（演出を簡略化）</span>'),
    ('<section class="panel"><h2>入力・音声診断</h2>', '<section class="panel" hidden><h2>入力・音声診断</h2>'),
    ('<section class="panel"><h2>伴奏キャッシュ</h2>', '<section class="panel" hidden><h2>伴奏キャッシュ</h2>'),
]


def spread_genres(stages, fixed=3):
    """A new order where songs of one genre are spread over the whole list. The first `fixed`
    songs stay first. A genre's songs, in their catalog order, are placed evenly along the list;
    then each next song is the one placed earliest whose genre is not among the last three songs
    (or two, or one, as far as the next few songs allow). The おすすめ level follows the new place
    (see level_by_place), so the charts still get harder down the list."""
    rest = range(fixed, len(stages))
    by = {}
    for i in rest:
        by.setdefault(stages[i]["genre"], []).append(i)
    spot = {}
    for g, ids in by.items():
        shift = (sum(map(ord, g)) % 97) / 97 / len(ids) * .5  # genres of the same size do not tie
        for j, i in enumerate(ids):
            spot[i] = (j + .25 + shift) / len(ids)
    left = sorted(rest, key=lambda i: (spot[i], i))
    order = list(range(fixed))
    while left:
        for back in (3, 2, 1, 0):
            recent = {stages[i]["genre"] for i in order[len(order) - back:]} if back else set()
            ok = [i for i in left[:12] if stages[i]["genre"] not in recent]
            if ok:
                break
        order.append(ok[0])
        left.remove(ok[0])
    return order


T3 = 1 / 3
KIHON_BEATS = {  # one beat each: (duration, hit)
    "q": [(1, 1)], "qr": [(1, 0)],
    "e": [(.5, 1), (.5, 1)], "er": [(.5, 0), (.5, 1)], "e_": [(.5, 1), (.5, 0)],
    "t": [(T3, 1)] * 3, "tr": [(T3, 1), (T3, 0), (T3, 1)], "t2": [(2 * T3, 1), (T3, 1)], "t_": [(T3, 0), (T3, 1), (T3, 1)],
    "s": [(.25, 1)] * 4, "s3": [(.25, 1), (.25, 1), (.5, 1)], "s3b": [(.5, 1), (.25, 1), (.25, 1)],
    "sk": [(.25, 1), (.5, 1), (.25, 1)], "dot": [(.75, 1), (.25, 1)], "sr": [(.25, 1), (.25, 0), (.25, 1), (.25, 1)],
    "ss": [(.25, 0), (.25, 1), (.25, 1), (.25, 1)],
    "sa": [(.75, 0), (.25, 1)], "se": [(.25, 0), (.75, 1)], "sen": [(.25, 0), (.25, 1), (.5, 0)],
    "s2": [(.25, 1), (.25, 0), (.5, 1)],
    # two beats each (Kihon 2 runs at 192: its figures are the 8th-note ones)
    "h": [(2, 1)], "qq": [(1, 1), (1, 1)], "dq": [(1.5, 1), (.5, 1)], "syn": [(.5, 1), (1, 1), (.5, 1)],
    "e3": [(.5, 1), (.5, 1), (1, 1)], "e3b": [(1, 1), (.5, 1), (.5, 1)], "qa": [(1.5, 0), (.5, 1)],
    "qe": [(.5, 0), (1.5, 1)],
}
KIHON_BARS = [
    # 1: 基本の4つ、そして逆順
    "q q q q", "e e e e", "t t t t", "s s s s", "s s s s", "t t t t", "e e e e", "q q q q",
    # 2: 休符入り、同じ順と逆順
    "q qr q qr", "e er e er", "t tr t tr", "s sr s sr", "s sr s ss", "t t_ t tr", "e e_ er e", "q qr qr q",
    # 3: 1拍ずつ切り替え
    "q e t s", "s t e q", "e t s t", "t s t e", "q dot q dot", "e sk e s3", "t2 t2 t t", "s3 s3b s3 q",
    # 4: いろんなパターン
    "dot dot e er", "t2 q t2 t", "sk s3b sr q", "er er t tr", "s3 dot t2 e", "ss e_ t s", "dot sk s3 t", "s t s q",
]
KIHON2_BARS = [  # at 192 BPM: 8th notes, the hits swap between on-beat (表) and off-beat (裏)
    # 1: 表と裏を見つける
    "e e e e", "e_ e_ e_ e_", "er er er er", "e_ er e_ er",
    "er e_ er e_", "e_ e_ er er", "er er e_ e_", "e e_ er e",
    # 2: 表と裏がくるくる入れ替わる
    "e_ er er e_", "er e_ e_ er", "syn e_ er", "er er syn",
    "e_ er t2 er", "syn syn", "er e er e_", "e_ e er er",
    # 3: いろんな入れ替わり
    "er e_ syn", "e_ er e er", "syn er e_", "er syn e_",
    "e e_ er er", "er e_ e e_", "t2 er e_ er", "e_ er er e",
]
KIHON3_BARS = [
    # 1: 16分とそのウラ（ファンクの基本）
    "s s s s", "sr sr sr sr", "ss ss ss ss", "sa sa sa sa",
    "se se se se", "sk sk sk sk", "dot dot dot dot", "q sa q sa",
    # 2: 組み合わせ
    "s sr ss s", "e sa e sa", "dot se dot se", "sk s3b sk q",
    "ss sa ss q", "s3 sr s3b er", "se sk se s", "q sa er q",
    # 3: ファンクのリフ
    "s3 sa sr dot", "ss dot sa s3b", "sk sa s3 se", "dot sr se s3",
    "sa ss sk dot", "s sa se q", "sr s3b sa sk", "dot sa s2 s",
]
KIHON_EASY = {"dq": "qq", "syn": "qq", "e3": "qq", "e3b": "qq", "qa": "h", "qe": "qq", "sa": "er", "se": "e", "sen": "er", "s2": "e", "s": "e", "s3": "e", "s3b": "e", "sk": "e", "sr": "e_", "ss": "er", "dot": "e", "t": "t", "tr": "q", "t2": "t2", "t_": "er"}


KIHON4_BARS = [  # slow (about 76): the first Kihon's basics, with room for sixteenths
    # 1: 基本の4つ、そして逆順
    "q q q q", "e e e e", "t t t t", "s s s s", "s s s s", "t t t t", "e e e e", "q q q q",
    # 2: 休符入り、同じ順と逆順
    "q qr q qr", "e er e er", "t tr t tr", "s sr s sr", "s ss s sr", "t t_ t tr", "e e_ er e", "qr q qr q",
    # 3: 1拍ずつ切り替え
    "q e t s", "s t e q", "e s t q", "t q s e", "q dot q dot", "e s3 e s3b", "t2 t2 e e", "sk sk q q",
    # 4: いろんなパターン
    "dot e t s", "s3 s3b t2 q", "er sk t q", "sr dot e_ t", "t s er dot", "s3b t2 s er", "e t s3 dot", "s t e q",
]
KIHON_PLANS = {"Kihon": KIHON_BARS, "Kihon 2": KIHON2_BARS, "Kihon 3": KIHON3_BARS, "Kihon 4": KIHON4_BARS}


def kihon_charts(nbars, plan=None):
    """The practice song's chart, the same for every level but Easy: the four basic notes one bar
    each and back (quarter, eighth, triplet, sixteenth), then with rests, then one beat of each
    per bar, then mixed; repeated from part 3 until the song ends, which closes on a whole note."""
    def bar(spec, easy=False):
        out = []
        for name in spec.split():
            for d, h in KIHON_BEATS[KIHON_EASY.get(name, name) if easy else name]:
                out.append([d, h, 0, 0])
        return out
    plan = plan or KIHON_BARS
    specs = [plan[j] if j < len(plan) else plan[16 + (j - len(plan)) % (len(plan) - 16)] for j in range(nbars)]
    specs[-1] = None
    make = lambda easy: [bar(sp, easy) if sp else [[4, 1, 0, 0]] for sp in specs]  # noqa: E731
    hard = make(False)
    return {"easy": make(True), "normal": hard, "hard": [list(map(list, b)) for b in hard], "perc": [list(map(list, b)) for b in hard]}


def shuffled_order(stages, first=("Kihon",), seed=86):
    """The v0.86 order: the practice song(s) first, then every other song in a fixed random order,
    still with no genre among the last three songs where the next few allow it."""
    import random
    head = [i for t in first for i, st in enumerate(stages) if st["title"] == t]
    left = [i for i in range(len(stages)) if i not in head]
    random.Random(seed).shuffle(left)
    order = list(head)
    while left:
        for back in (3, 2, 1, 0):
            recent = {stages[i]["genre"] for i in order[len(order) - back:]} if back else set()
            ok = [i for i in left[:12] if stages[i]["genre"] not in recent]
            if ok:
                break
        order.append(ok[0])
        left.remove(ok[0])
    return order


def level_by_place(stages):
    """おすすめ: Easy for the first third of the list, Normal for the middle, Hard for the last."""
    n = len(stages)
    for j, st in enumerate(stages):
        if "levels" in st:
            lv = st["levels"]
            level = "easy" if j / n < 1 / 3 else "normal" if j / n < 2 / 3 else "hard"
            lv["auto"] = lv[level]
            st["bars"] = lv[level]
    return stages


ORDER_ANCHOR = "safeSet=(k,v)=>{try{localStorage.setItem(k,JSON.stringify(v))}catch{}};"


def reorder_records(html, order, tag):
    """Scores are saved by song place (bp-best-N, bp-clear-N); move them once to the new places."""
    if html.count(ORDER_ANCHOR) != 1:
        raise SystemExit("the game's storage helpers changed; update reorder_records")
    js = ("if(!safeGet('bp-order-%s')){const o=%s,v={};for(const k of['best','clear'])o.forEach(i=>v[k+i]=safeGet('bp-'+k+'-'+i));"
          "for(const k of['best','clear'])o.forEach((i,j)=>{const x=v[k+i];try{x==null?localStorage.removeItem('bp-'+k+'-'+j):"
          "safeSet('bp-'+k+'-'+j,x)}catch{}});safeSet('bp-order-%s',true)}") % (tag, json.dumps(order), tag)
    return html.replace(ORDER_ANCHOR, ORDER_ANCHOR + js)


DEMO_SOUNDS = (
    "if(demo&&$('audioEngine').value!=='legacy')notesFor(st).forEach(n=>drum(start+n.timeBeat*p,'snare',.09));",
    "if(demo&&$('audioEngine').value!=='legacy')notesFor(st).forEach(n=>drum(start+n.timeBeat*p,'snare',n.accent?.13:.09))",
    " if(demo)for(const n of notesFor(st))synthTone(ac,master,add,t+n.timeBeat*p,60,.038,.055,'sine');",
)
DEMO_FLASH = "if(run.demo&&performance.now()-lastFlash>250){let n=run.targets.find(n=>Math.abs(b-n.timeBeat)<.1);if(n)flash('♪',true)}"
DEMO_STEP = (
    "function demoStep(b){const r=run;r.demoI=r.demoI||0;r.demoS=r.demoS||0;const ahead=b+.15/r.p;"
    "while(r.demoS<r.targets.length&&r.targets[r.demoS].timeBeat<=ahead){const n=r.targets[r.demoS++];"
    "if(ac&&ac.state==='running'&&tapSample&&tapGain&&tapLevel){const s=ac.createBufferSource();s.buffer=tapSample;"
    "s.connect(tapGain);s.start(Math.max(ac.currentTime,r.start+r.offset+n.timeBeat*r.p));"
    "s.onended=()=>{s.disconnect();const i=sources.indexOf(s);if(i>=0)sources.splice(i,1)};add(s)}}"
    "while(r.demoI<r.targets.length&&r.targets[r.demoI].timeBeat<=b){const n=r.targets[r.demoI++];"
    "n.state=1;n.error=0;r.done++;r.combo++;r.maxCombo=Math.max(r.combo,r.maxCombo);"
    "visualQueue.push({text:'PERFECT',good:true,n,milestone:r.combo>=10&&r.combo%10===0,perfect:true})}}"
)

DOTTED = (
    ("d===.75?13:0", "(d===.75||d===1.5||d===3)?13:0"),
    ("[.25,.5,.75,1,2,4].includes(dur)", "[.25,.5,.75,1,1.5,2,3,4].includes(dur)"),
    ("dur===2?'2分':'全'", "dur===1.5?'付点4分':dur===2?'2分':dur===3?'付点2分':'全'"),
    ("(dur===.75?'<circle cx=\"'+(x+11)+'\" cy=\"58\" r=\"1.7\"/>':'')",
     "(dur===.75||dur===1.5||dur===3?'<circle cx=\"'+(x+11)+'\" cy=\"58\" r=\"1.7\"/>':'')"),
)


def dotted_notes(html):
    """The score draws dotted quarter and dotted half notes (with their dot) as well."""
    for a, b in DOTTED:
        if b not in html:
            assert html.count(a) == 1, a
            html = html.replace(a, b)
    return html


def split_bar_2_4(bar):
    """One 4/4 bar as two 2/4 bars; a note over the middle is split and tied (a rest just split)."""
    if abs(sum(n[0] for n in bar) - 4) > 1e-6:
        return [bar]
    a, b, pos = [], [], 0.
    for n in bar:
        d = n[0]
        if pos + d <= 2 + 1e-9:
            a.append(n)
        elif pos >= 2 - 1e-9:
            b.append(n)
        else:
            d1, d2 = 2 - pos, pos + d - 2
            a.append([d1] + list(n[1:]))
            b.append([d2, 1, 0, 1] if n[1] else [d2, 0, 0, 0])
        pos += d
    return [a, b]


def samba_two_four(stage):
    """サンバとマーチは2/4拍子: every 4/4 bar of a samba or march chart becomes two 2/4 bars (the game takes each
    bar's length from its notes), and the swinging-bar list follows the new bar numbers."""
    if stage.get("genre") not in ("samba", "march"):
        return stage
    split = lambda bars: [x for bar in bars for x in split_bar_2_4(bar)]
    stage = dict(stage, bars=split(stage["bars"]), levels={k: split(v) for k, v in stage["levels"].items()})
    if "swingBars" in stage:
        stage["swingBars"] = [j for i in stage["swingBars"] for j in (2 * i, 2 * i + 1)]
    return stage


def play_ui(html):
    """Play screen: full song title (two lines, smaller when long), genre in Japanese next to the
    stage number and in the genre menu, score kept on one line, and a 次の曲へ button under the meter."""
    gj = ("const GJ={pop:'ポップ',rock:'ロック',funk:'ファンク',electro:'エレクトロ',chiptune:'チップチューン',"
          "citypop:'シティポップ',latin:'ラテン',samba:'サンバ',bossa:'ボサノバ',reggae:'レゲエ',ska:'スカ',"
          "hiphop:'ヒップホップ',fusion:'フュージョン',march:'マーチ',ballad:'バラード'};")
    for a, b in [
        ("function setStage(i){", gj + "function setStage(i){"),
        ("$('chapter').textContent='STAGE '+String(i+1).padStart(2,'0');",
         "$('chapter').textContent='STAGE '+String(i+1).padStart(2,'0')+(GJ[stages[i].genre]?' · '+GJ[stages[i].genre]:'');"),
        ("$('title').textContent=stages[i].title;",
         "$('title').textContent=stages[i].title;$('title').style.fontSize=stages[i].title.length>14?'clamp(14px,3.8vw,18px)':stages[i].title.length>8?'clamp(15px,4.3vw,20px)':'';"
         "$('playNext').disabled=i>=stages.length-1;"),
        ("+rhythmGlyphs(bars[j],x,j,w,map.bars[j].positions);",
         "+rhythmGlyphs(bars[j],x,j,w,map.bars[j].positions)+(j>0&&bars[j][0]&&bars[j][0][3]?(()=>{const pp=map.bars[j-1].positions,"
         "px=scoreX(map.starts[j-1],w)+pp[bars[j-1].length-1]*w,qx=x+map.bars[j].positions[0]*w;return '<path class=\"note-tie\" d=\"M'+(px+4)+' 65 Q'+((px+qx)/2)+' 81 '+(qx-4)+' 65\" fill=\"none\" stroke=\"#262330\" stroke-width=\"1.5\"/>'})():'');"),
        ('<text x="27" y="56" font-size="19" font-weight="bold">4</text><text x="27" y="75" font-size="19" font-weight="bold">4</text>',
         '<text x="27" y="56" font-size="19" font-weight="bold">\'+meterTop()+\'</text><text x="27" y="75" font-size="19" font-weight="bold">\'+meterBot()+\'</text>'),
        ("prev=j?barBeats(st,j-1):4;", "prev=j?barBeats(st,j-1):barBeats(st,0);"),
        ("function setStage(i){", "function isTrip(d){return Math.abs(d-1/3)<1e-6||Math.abs(d-2/3)<1e-6}function meterTop(){const n=barBeats(stages[stage],0);return Number.isInteger(n)?n:n*2}"
         "function meterBot(){return Number.isInteger(barBeats(stages[stage],0))?4:8}function setStage(i){"),
        ("g==='custom'?'My Music':g.toUpperCase()", "g==='custom'?'My Music':(GJ[g]||g.toUpperCase())"),
        ('<p id="status" role="status">準備完了</p></div>',
         '<p id="status" role="status">準備完了</p><button id="playNext" type="button">次の曲 ▶</button></div>'),
        ("$('stop').onclick=()=>{stop();draw();};",
         "$('stop').onclick=()=>{stop();draw();};$('playNext').onclick=()=>{if(stage>=stages.length-1)return;stop();setStage(stage+1);draw()};"),
        ("st.bars.length*4*p)", "totalBeats(st)*p)"),
        ("x.bars===st.bars.length", "x.bars*4===totalBeats(st)"),
        # triplets (1/3 and 2/3 of a beat): drawn as beamed eighths / quarters with a 3 above
        ("if(![.25,.5,.75,1,1.5,2,3,4].includes(dur)||", "if(![.25,.5,.75,1,1.5,2,3,4].includes(dur)&&!isTrip(dur)||"),
        ("flags=dur===.25?2:dur===.5||dur===.75?1:0;", "flags=dur===.25?2:dur===.5||dur===.75||Math.abs(dur-1/3)<1e-6?1:0;"),
        ("const label=dur===.25?'16分':", "const label=Math.abs(dur-1/3)<1e-6?'3連8分':Math.abs(dur-2/3)<1e-6?'3連4分':dur===.25?'16分':"),
        ("const flags=d===.25||d===.5||d===.75;", "const flags=d===.25||d===.5||d===.75||Math.abs(d-1/3)<1e-6;"),
        ("if(!nh||![.25,.5,.75].includes(nd))return false;", "if(!nh||(![.25,.5,.75].includes(nd)&&Math.abs(nd-1/3)>1e-6))return false;"),
        ("  if(d===1)return '<path d=\"M'+(x-2)+' 38l8 12", "  if(d===1||Math.abs(d-2/3)<1e-6)return '<path d=\"M'+(x-2)+' 38l8 12"),
        ("  beat+=dur;\n }\n flush();",
         "  if(isTrip(dur)&&Math.abs(beat-Math.round(beat))<1e-6){let e=k,bb=beat;while(e+1<bar.length&&bb+bar[e][0]<Math.round(beat)+1-1e-6){bb+=bar[e][0];e++}const x2=base+positions[e]*w+5,xm=(x+x2)/2;out.push('<g data-tuplet=\"3\"><path d=\"M'+(x-1)+' 20V15H'+(xm-6)+'M'+(xm+6)+' 15H'+(x2+6)+'V20\" fill=\"none\" stroke=\"#262330\" stroke-width=\"1.2\"/><text x=\"'+xm+'\" y=\"19\" font-size=\"11\" font-style=\"italic\" font-weight=\"700\" text-anchor=\"middle\" fill=\"#262330\">3</text></g>')}\n  beat+=dur;\n }\n flush();"),
        ('<html lang="ja">', '<html lang="ja" translate="no" class="notranslate">'),
        ("</head>", '<meta name="google" content="notranslate">'
         '<meta name="description" content="吹奏楽部員のためのリズム練習ゲーム。楽譜を読んで伴奏に合わせて叩く。201曲、5段階の譜面。">'
         '<meta property="og:type" content="website"><meta property="og:site_name" content="Beat Paradise">'
         '<meta property="og:title" content="Beat Paradise - 吹奏楽部員のためのリズム練習ゲーム">'
         '<meta property="og:description" content="4分・8分・3連符・16分・付点。201曲の伴奏に合わせて楽譜どおりに叩こう。">'
         '<meta property="og:url" content="https://physics11688.github.io/Beat-Paradise/"><meta property="og:image" content="https://physics11688.github.io/Beat-Paradise/og.png">'
         '<meta property="og:image:width" content="1200"><meta property="og:image:height" content="630">'
         '<meta name="twitter:card" content="summary_large_image"><meta name="twitter:image" content="https://physics11688.github.io/Beat-Paradise/og.png"></head>'),
        ("if(Math.abs(beat-4)>1e-8)throw Error('4/4小節の音価が不正: '+beat);",
         "if(beat<=0||Math.abs(beat*4-Math.round(beat*4))>1e-8)throw Error('小節の音価が不正: '+beat);"),
        ("(4+st.bars.length*4)*p", "(4+totalBeats(st))*p"),
        ("</body>",
         "<style id=\"play-ui\">#results summary{font-weight:800;color:#2b1248;cursor:pointer;font-size:15px}.pa-tiles{display:grid;grid-template-columns:repeat(3,1fr);gap:8px;margin:8px 0}.pa-tile{background:#fff;border:3px solid #2b1248;border-radius:14px;padding:8px 4px;text-align:center;box-shadow:0 3px 0 #2b1248;color:#2b1248}.pa-tile small{display:block;font-size:11px;font-weight:700;color:#7a6890}.pa-tile b{display:block;font-size:15px;margin:2px 0}.pa-tile span{font-size:11px;font-weight:700}.pa-h{font-weight:800;margin:12px 0 4px;color:#2b1248}.pa-row{display:grid;grid-template-columns:4em 1fr 2.8em 3.4em;align-items:center;gap:6px;margin:5px 0;font-size:13px;font-weight:800;color:#2b1248}.pa-row small{font-size:11px;color:#7a6890}.pa-bar{height:14px;background:#f1e8f8;border-radius:99px;overflow:hidden;border:2px solid #2b1248}.pa-bar i{display:block;height:100%}.pa-tip{background:#fff3b0;border:3px dashed #ffb300;border-radius:14px;padding:8px 10px;font-weight:800;color:#2b1248;margin:10px 0;font-size:14px}.pa-tech{display:block;white-space:pre-line;font-size:10px;color:#8a7a9c;margin-top:6px}.pa-chip{display:inline-block;color:#fff;border-radius:99px;padding:4px 12px;font-weight:800}.pa-chip2{display:inline-block;background:#fff;border:2px solid #2b1248;color:#2b1248;border-radius:99px;padding:2px 10px;font-weight:800;font-size:13px}body,body *{-webkit-user-select:none;user-select:none;-webkit-touch-callout:none;-webkit-tap-highlight-color:transparent}input,textarea,select{-webkit-user-select:auto;user-select:auto}button{touch-action:manipulation}#points{white-space:nowrap;font-size:clamp(18px,6.4vw,30px)!important}"
         "#playNext{flex:none;margin-left:8px;padding:5px 12px;border-radius:999px;font-size:13px;font-weight:700;line-height:1.2;min-height:0}"
         "#title{line-height:1.3!important;padding-bottom:.08em;white-space:normal!important;text-overflow:clip!important;overflow-wrap:anywhere;display:-webkit-box!important;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden}#chapter{display:block;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;letter-spacing:.02em;font-size:11px}"
         "g[data-tied]{opacity:.45}</style></body>"),
        # level up: replay this song one chart harder; any other song goes back to the chosen level
        ('<button id="next">次のステージ</button>',
         '<button id="levelUp">レベルアップ ▲</button> <button id="next">次のステージ</button>'),
        ("showScreen('result');$('next').disabled=stage===stages.length-1;",
         "showScreen('result');$('next').disabled=stage===stages.length-1;{const n=nextLevel();$('levelUp').disabled=!n;"
         "$('levelUp').textContent=n?'レベルアップ: '+levelNames[n].replace('譜面: ','')+' ▲':'最高レベル';}"),
        ("$('retry').onclick=()=>start(false);",
         "$('retry').onclick=()=>start(false);$('levelUp').onclick=()=>{const n=nextLevel();if(!n)return;"
         "stages[stage].bars=stages[stage].levels[n];start(false)};"),
        ("function setStage(i){", "function curLevel(){const st=stages[stage];if(!st.levels)return null;"
         "for(const k of['perc','hard','normal','easy'])if(st.bars===st.levels[k])return k;"
         "const a=JSON.stringify(st.bars);for(const k of['easy','normal','hard','perc'])if(JSON.stringify(st.levels[k])===a)return k;return null}"
         "function nextLevel(){const L=['easy','normal','hard','perc'],c=curLevel();const i=L.indexOf(c);return i>=0&&i<3?L[i+1]:null}"
         "function setStage(i){if(typeof applyLevel==='function'&&$('songLevel'))applyLevel($('songLevel').value);"),
        # for school band (吹奏楽部) players: reading rhythms is the point
        ("<h2>音楽に乗って、リズムを刻もう！</h2><p>流れてくる楽譜に合わせて叩くリズムゲーム。</p>",
         "<h2>吹奏楽部のための<br>リズム練習ゲーム</h2><p>楽譜のリズムを読んで、伴奏に合わせて叩こう。4分・8分・3連符・16分・付点・シンコペーションを、曲で楽しく身につける。</p>"),
        ("<p>まずは First Steps がおすすめ。</p>", "<p>まずは1曲目の Kihon で、4分・8分・3連符・16分を1小節ずつ確かめよう。</p>"),
        # results: readable 早い/遅い plot and a pop analysis (tendency, steadiness, per-rhythm score, a tip)
        ("""let svg='<rect x="144" y="12" width="32" height="45" rx="4" fill="#55d9b5" opacity=".2"/><path d="M160 8V60" stroke="#ffe293" stroke-dasharray="3 3"/>';""",
         """let svg='<rect x="10" y="10" width="134" height="50" rx="8" fill="#58c8ff" opacity=".18"/><rect x="176" y="10" width="134" height="50" rx="8" fill="#ff5f9e" opacity=".16"/><rect x="144" y="10" width="32" height="50" rx="6" fill="#3fe0bd" opacity=".35"/><path d="M160 6V62" stroke="#2b1248" stroke-width="1.2" stroke-dasharray="3 3"/>';"""),
        ("""fill="'+(Math.abs(n.error)<=10?'#73e4c4':'#f4a4ad')+'" opacity=".8"/>'""",
         """fill="'+(Math.abs(n.error)<=10?'#12b48c':n.error<0?'#1f8fd6':'#f0407f')+'" stroke="#fff" stroke-width=".8"/>'"""),
        ("""svg+='<g fill="#ddd1ef" font-size="10"><text x="10" y="75">早い</text><text x="160" y="75" text-anchor="middle">0 ms</text><text x="310" y="75" text-anchor="end">遅い</text></g>';""",
         """svg+='<g font-size="12" font-weight="800"><text x="12" y="76" fill="#1f8fd6">◀ 早い</text><text x="160" y="76" text-anchor="middle" fill="#0e8f70">ジャスト</text><text x="308" y="76" text-anchor="end" fill="#f0407f">遅い ▶</text></g>';"""),
        ("plot.innerHTML=svg;", "plot.innerHTML=svg;popAnalysis(r,hits,miss,mean,sd);"),
        ('<p id="timingSummary" style="margin:8px 0;font-size:14px"></p><details><summary>詳しい演奏分析</summary><p id="result"></p></details>',
         '<p id="timingSummary" style="margin:8px 0;font-size:14px"></p><details open><summary>🎵 演奏分析</summary><div id="result"></div></details>'),
        ("function finish(){", "function popAnalysis(r,hits,miss,mean,sd){const tech=$('result').textContent;"
         "const cat=n=>{const f=((n.timeBeat%1)+1)%1,e=x=>Math.abs(f-x)<.02;return e(0)||e(1)?'表拍':e(.5)?'ウラ拍':e(1/3)||e(2/3)?'3連符':e(.25)||e(.75)?'16分':'その他'};"
         "const C={};for(const n of r.targets){const k=cat(n),c=C[k]=C[k]||{n:0,ok:0,good:0,err:0};c.n++;if(n.state===1){c.ok++;c.err+=n.error;if(Math.abs(n.error)<=25)c.good++}}"
         "const col={'表拍':'#3fe0bd','ウラ拍':'#58c8ff','3連符':'#b07cff','16分':'#ff5f9e','その他':'#ffb347'};let rows='',weak=null;"
         "for(const k of['表拍','ウラ拍','3連符','16分','その他']){const c=C[k];if(!c||c.n<3)continue;const p=Math.round(c.good/c.n*100),m=c.ok?c.err/c.ok:0;if(!weak||p<weak.p)weak={k,p};"
         "rows+='<div class=\"pa-row\"><span>'+k+'</span><span class=\"pa-bar\"><i style=\"width:'+p+'%;background:'+col[k]+'\"></i></span><b>'+p+'%</b><small>'+(c.ok?(Math.abs(m)<8?'ジャスト':m<0?'早め':'遅め'):'—')+'</small></div>'}"
         "const h=hits.length,tw=!h?['—','']:mean>10?['🐢 遅れぎみ','#f0407f']:mean<-10?['🐇 急ぎぎみ','#1f8fd6']:['🎯 ジャスト','#0e8f70'];"
         "const st=!h?'—':sd<15?'💎 バッチリ':sd<30?'👍 安定':sd<50?'🌊 少しゆれる':'🌀 ゆれ大';"
         "const tip=weak&&weak.p<80?weak.k+'がちょっと苦手みたい。'+(weak.k==='3連符'||weak.k==='16分'?'1曲目の Kihon で練習しよう！':'カウントを数えながら叩いてみよう。'):mean>10?'少し遅れぎみ。楽譜を先読みして、音より先に準備しよう。':mean<-10?'少し急ぎぎみ。心の中で「1と2と」を数えよう。':'いい感じ！ 次は「レベルアップ」に挑戦しよう。';"
         "$('timingSummary').innerHTML=h?'<span class=\"pa-chip\" style=\"background:'+tw[1]+'\">'+tw[0]+' '+(mean>=0?'+':'')+mean.toFixed(0)+' ms</span> <span class=\"pa-chip2\">叩けた '+h+' / '+r.targets.length+'</span>':'有効な打撃なし';"
         "$('result').innerHTML='<div class=\"pa-tiles\"><div class=\"pa-tile\"><small>タイミング</small><b style=\"color:'+tw[1]+'\">'+tw[0]+'</b><span>平均 '+(h?(mean>=0?'+':'')+mean.toFixed(0)+' ms':'—')+'</span></div><div class=\"pa-tile\"><small>安定度</small><b>'+st+'</b><span>ゆれ '+(h?sd.toFixed(0)+' ms':'—')+'</span></div><div class=\"pa-tile\"><small>ミス</small><b>'+(miss+r.extra===0?'✨ 0':'❌ '+(miss+r.extra))+'</b><span>見逃し '+miss+' · 余分 '+r.extra+'</span></div></div>'"
         "+(rows?'<div class=\"pa-h\">リズム別 ぴったり率</div>'+rows:'')+'<div class=\"pa-tip\">💡 '+tip+'</div><small class=\"pa-tech\"></small>';$('result').querySelector('.pa-tech').textContent=tech}"
         "function finish(){"),
    ]:
        assert html.count(a) == 1, a
        html = html.replace(a, b)
    return html

CLIMAX_HTML = """<div id="feverLabel" hidden>✦ FEVER TIME ✦</div><div id="climaxChance" hidden aria-live="off"></div><style>
#climaxChance{position:absolute;left:50%;top:10px;transform:translateX(-50%);z-index:7;pointer-events:none;white-space:nowrap;background:linear-gradient(90deg,#ff4f9a,#ff9a3c);color:#fff;border:2px solid var(--grape);border-radius:99px;padding:4px 14px;font-weight:800;font-size:clamp(13px,3.6vw,17px);box-shadow:0 3px 0 var(--grape)}
#climaxChance.l2{font-size:clamp(14px,3.9vw,18px)}#climaxChance.l1{font-size:clamp(15px,4.2vw,20px);background:linear-gradient(90deg,#ffd400,#ff4f9a)}#climaxChance.fail{background:#8a8aa0}
#cxBuild[hidden],#cxBoom[hidden],#cxBall[hidden]{display:none}
#cxBall{position:fixed;inset:0;pointer-events:none;z-index:39;overflow:hidden}
#cxBall{--orb:clamp(130px,38vw,230px)}
#cxBall .cxRays{position:absolute;left:50%;top:calc(var(--orb)*.22);width:calc(var(--orb)*3);height:calc(var(--orb)*3);margin:calc(var(--orb)*-1.5) 0 0 calc(var(--orb)*-1.5);border-radius:50%;background:repeating-conic-gradient(rgba(255,255,255,.34) 0 4deg,transparent 4deg 15deg,rgba(255,220,120,.28) 15deg 18deg,transparent 18deg 30deg);-webkit-mask:radial-gradient(circle,#000 20%,transparent 70%);mask:radial-gradient(circle,#000 20%,transparent 70%);animation:cxSpin 9s linear infinite;will-change:transform}
#cxBall .cxGlint{position:absolute;width:26px;height:26px;margin:-13px;font:900 26px/26px system-ui,sans-serif;color:#fff;text-align:center;opacity:0;animation:cxGlint 1.6s ease-in-out infinite;will-change:transform,opacity}
@keyframes cxGlint{0%,60%,100%{opacity:0;transform:scale(.3) rotate(0)}75%{opacity:1;transform:scale(1.2) rotate(45deg)}}
#cxBall .cxSpot i{animation:cxTw 1.1s ease-in-out infinite alternate}
@keyframes cxTw{from{opacity:.45}to{opacity:1}}
#cxBall .cxOrb{position:absolute;will-change:transform;left:50%;top:calc(var(--orb)*-.28);width:var(--orb);height:var(--orb);margin-left:calc(var(--orb)/-2);border-radius:50%;border:3px solid var(--grape);background:radial-gradient(circle at 34% 30%,#fff 0 7%,rgba(255,255,255,0) 26%),repeating-linear-gradient(0deg,rgba(40,20,70,.35) 0 2px,transparent 2px 16px),repeating-linear-gradient(90deg,rgba(40,20,70,.35) 0 2px,transparent 2px 16px),radial-gradient(circle at 40% 35%,#f4f0ff,#a9a3c9 70%,#6d6690);box-shadow:0 0 0 6px rgba(255,255,255,.55);animation:cxDrop .5s ease-out}
#cxBall .cxOrb:after{content:'';position:absolute;left:50%;top:-40px;width:3px;height:40px;margin-left:-1.5px;background:var(--grape)}
#cxBall .cxSpot{position:absolute;left:50%;top:calc(var(--orb)*.22);width:0;height:0;animation:cxSpin linear infinite;will-change:transform}
#cxBall .cxSpot i{position:absolute;border-radius:50%;opacity:.9}
#cxBuild{position:fixed;inset:0;pointer-events:none;z-index:40;opacity:0;transition:opacity .5s}
#cxBuild i{position:absolute;inset:0}
#cxBuild b{position:absolute;animation:cxBeat var(--beat,.5s) ease-out infinite;animation-delay:inherit;will-change:opacity}
#cxBuild b:nth-child(1){left:0;top:0;bottom:0;width:44px;background:linear-gradient(90deg,rgba(255,79,154,.85),rgba(255,200,0,.3) 20px,transparent)}
#cxBuild b:nth-child(2){right:0;top:0;bottom:0;width:44px;background:linear-gradient(270deg,rgba(255,79,154,.85),rgba(255,200,0,.3) 20px,transparent)}
#cxBuild b:nth-child(3){left:44px;right:44px;top:0;height:44px;background:linear-gradient(180deg,rgba(255,79,154,.85),rgba(255,200,0,.3) 20px,transparent)}
#cxBuild b:nth-child(4){left:44px;right:44px;bottom:0;height:44px;background:linear-gradient(0deg,rgba(255,79,154,.85),rgba(255,200,0,.3) 20px,transparent)}
#cxFever[hidden]{display:none}
#cxFever{position:fixed;inset:0;pointer-events:none;z-index:39;overflow:hidden}
#cxFever.cxWait{visibility:hidden}#cxFever.cxWait *{animation-play-state:paused!important}
#cxFever .cxBeam{position:absolute;bottom:var(--sb,-10vh);width:11vw;height:var(--sh,100vh);margin-left:-5.5vw;z-index:1;transform-origin:50% 100%;background:linear-gradient(0deg,rgba(255,255,255,.55),rgba(255,255,255,0) 85%);opacity:.5;animation:cxSweep 3.2s ease-in-out infinite alternate;will-change:transform}
#cxFever .cxBeam:nth-child(1){left:6%;background:linear-gradient(0deg,rgba(255,79,154,.6),rgba(255,79,154,0) 85%)}
#cxFever .cxBeam:nth-child(2){left:94%;animation-direction:alternate-reverse;background:linear-gradient(0deg,rgba(79,227,193,.6),rgba(79,227,193,0) 85%)}
#cxFever .cxBeam:nth-child(3){left:32%;animation-duration:2.6s;background:linear-gradient(0deg,rgba(255,212,0,.55),rgba(255,212,0,0) 85%)}
#cxFever .cxBeam:nth-child(4){left:68%;animation-duration:2.6s;animation-direction:alternate-reverse;background:linear-gradient(0deg,rgba(111,123,255,.6),rgba(111,123,255,0) 85%)}
@keyframes cxSweep{0%{transform:rotate(-28deg)}100%{transform:rotate(28deg)}}
#cxFever .cxFlashA{position:absolute;left:0;right:0;bottom:0;height:30%;opacity:0;animation:cxFl var(--beat,.5s) ease-out infinite;will-change:opacity}
#cxFever .cxFlashA{background:linear-gradient(0deg,rgba(255,79,154,.3),transparent)}
@keyframes cxFl{0%{opacity:1}100%{opacity:0}}
#cxFever .cxUp{position:absolute;bottom:-20px;width:10px;height:10px;border-radius:50%;background:#fff;border:3px solid rgba(255,212,0,.6);animation:cxRise linear infinite;will-change:transform,opacity}
@keyframes cxRise{0%{transform:translateY(0) scale(.6);opacity:0}15%{opacity:1}100%{transform:translateY(-105vh) scale(1.2);opacity:0}}
#cxFever .cxHitFx{position:absolute;width:200px;height:200px;margin:-100px 0 0 -100px;border-radius:50%;border:10px solid #ffd400;opacity:0;will-change:transform,opacity}
#cxFever .cxShard{position:absolute;width:12px;height:12px;margin:-6px 0 0 -6px;background:#fff;border-radius:2px;opacity:0;will-change:transform,opacity}
#cxFever .cxFw{position:absolute;width:10px;height:10px;margin:-5px 0 0 -5px;border-radius:50%;opacity:0;will-change:transform,opacity}
#cxNote[hidden]{display:none}#cxNote{position:fixed;inset:0;pointer-events:none;z-index:43;overflow:hidden}#cxNote.cxWait{visibility:hidden}
#cxNote .nR{position:absolute;width:120px;height:120px;margin:-60px 0 0 -60px;border-radius:50%;border:9px solid #ffd400;box-shadow:0 0 0 4px #fff;opacity:0;will-change:transform,opacity}
#cxNote .nD{position:absolute;width:90px;height:90px;margin:-45px 0 0 -45px;border-radius:50%;background:radial-gradient(circle,#fff 0 30%,rgba(255,236,120,.8) 45%,transparent 70%);opacity:0;will-change:transform,opacity}
#cxNote .nS{position:absolute;left:0;top:0;width:50px;height:50px;margin:-25px 0 0 -25px;font:900 46px/50px system-ui,sans-serif;text-align:center;-webkit-text-stroke:3px #fff;opacity:0;will-change:transform,opacity}
#cxNote .nB{position:absolute;width:130px;height:130px;margin:-65px 0 0 -65px;border-radius:50%;overflow:hidden;background:radial-gradient(circle,#fff 0 10%,rgba(255,255,255,.7) 18%,transparent 36%),repeating-conic-gradient(rgba(255,255,255,.8) 0 5deg,transparent 5deg 20deg,rgba(255,212,0,.8) 20deg 24deg,transparent 25deg 36deg);opacity:0;will-change:transform,opacity}
#cxNote .nW{position:absolute;left:0;top:0;will-change:transform}#cxNote .nA{position:absolute;left:0;top:0;width:0;height:0;opacity:0;will-change:transform,opacity}#cxNote .nA i{position:absolute;width:15px;height:15px;margin:-7.5px;border-radius:50%;border:2px solid #fff}
body.cxOn #scene{will-change:transform}
body.playerMode #playhead{opacity:0!important}
body.cxLite #cxFever .cxBeam,body.cxLite #cxFever .cxUp,body.cxLite #cxBall .cxSpot{visibility:hidden;animation-play-state:paused}
@media (prefers-reduced-motion:reduce){#cxFever,#cxNote{display:none}}
#cxDim[hidden]{display:none}#cxDim{position:fixed;inset:0;pointer-events:none;z-index:38;background:radial-gradient(ellipse 80% 45% at 50% 0,rgba(70,30,120,.35),rgba(10,4,30,.8) 75%);opacity:0;will-change:opacity}
body.cxOn #pad{position:relative;z-index:42}
#rsCut[hidden]{display:none}#rsCut{position:fixed;inset:0;pointer-events:none;z-index:70;overflow:hidden}
#rsCut .rBand{position:absolute;left:-10%;width:120%;top:50%;height:150px;margin-top:-75px;background:linear-gradient(90deg,rgba(38,12,66,0),rgba(38,12,66,.92) 14%,rgba(38,12,66,.92) 86%,rgba(38,12,66,0));border-top:4px solid #ffd400;border-bottom:4px solid #ff4f9a;overflow:hidden;opacity:0;will-change:transform,opacity}
#rsCut .rBand i{position:absolute;top:0;bottom:0;left:0;width:200%;background:repeating-linear-gradient(180deg,transparent 0 9px,rgba(255,255,255,.45) 9px 11px,transparent 11px 21px,rgba(255,212,0,.4) 21px 22px);will-change:transform}
#rsCut .rWord{position:absolute;left:50%;top:50%;white-space:nowrap;text-align:center;opacity:0;will-change:transform,opacity}
#rsCut .rWord b{display:block;font:900 clamp(44px,14vw,78px)/1 system-ui,sans-serif;color:#fff;letter-spacing:.02em;text-shadow:5px 5px 0 #ff4f9a;-webkit-text-stroke:2px #2a1440}
#rsCut .rWord small{display:inline-block;margin-top:6px;padding:3px 12px;border-radius:12px;background:#ffd400;color:#2a1440;font:800 16px/1.4 system-ui,sans-serif}
#rsCut.s .rWord b{color:#ffe14d}#rsCut.mini .rBand{height:96px;margin-top:-48px}#rsCut.mini .rWord b{font-size:clamp(32px,10vw,52px)}
#rsCut .rStar{position:absolute;left:50%;top:50%;width:30px;height:30px;margin:-15px;font:900 28px/30px system-ui,sans-serif;text-align:center;-webkit-text-stroke:1.5px #fff;opacity:0;will-change:transform,opacity}
@media (prefers-reduced-motion:reduce){#rsCut{display:none}}
#cxBoom.cxWait,#cxBall.cxWait{visibility:hidden}#cxBall.cxWait .cxSpot{animation-play-state:paused}#cxBall.cxWait .cxOrb{animation:none}#cxBall.cxWait .cxRays,#cxBall.cxWait .cxGlint,#cxBall.cxWait .cxSpot i{animation-play-state:paused}
#cxBoom{position:fixed;inset:0;pointer-events:none;z-index:41;overflow:hidden}
#cxBoom .cxCut{position:absolute;left:-10%;width:120%;opacity:0;overflow:hidden;background:linear-gradient(90deg,rgba(38,12,66,0),rgba(38,12,66,.94) 14%,rgba(38,12,66,.94) 86%,rgba(38,12,66,0));border-top:3px solid #ffd400;border-bottom:3px solid #ff4f9a;will-change:transform,opacity}
#cxBoom .cxPop,#cxBoom .cxRing{position:absolute;width:220px;height:220px;margin:-110px 0 0 -110px;border-radius:50%;opacity:0;will-change:transform,opacity}
#cxBoom .cxPop{background:repeating-conic-gradient(rgba(255,255,255,.95) 0 5deg,transparent 5deg 15deg,rgba(255,212,0,.9) 15deg 19deg,transparent 19deg 30deg)}
#cxBoom .cxRing{border:8px solid #ffd400;box-shadow:0 0 0 4px #ff4f9a}
#cxBoom .cxLines{position:absolute;top:0;bottom:0;left:0;width:200%;background:repeating-linear-gradient(180deg,transparent 0 7px,rgba(255,255,255,.5) 7px 9px,transparent 9px 17px,rgba(255,212,0,.45) 17px 18px);will-change:transform}
#cxBoom .cxWord{position:absolute;left:50%;top:30%;text-align:center;white-space:nowrap;opacity:0;transform:translate(-50%,-50%);will-change:transform,opacity}
#cxBoom b{display:block;font-size:clamp(48px,15vw,130px);line-height:1;font-weight:900;color:#fff;-webkit-text-stroke:4px var(--grape);paint-order:stroke;text-shadow:4px 4px 0 #ff4f9a;letter-spacing:.03em}
#cxBoom small{display:inline-block;margin-top:8px;background:var(--grape);color:var(--lemon);border-radius:99px;padding:4px 16px;font-weight:800;font-size:clamp(16px,4.6vw,26px)}
#cxBoom .cxBit{position:absolute;left:50%;top:50%;width:12px;height:20px;border-radius:3px;opacity:0;will-change:transform,opacity}
body.cxOn #score{z-index:42}
@keyframes cxSpin{to{transform:rotate(1turn)}}
@keyframes cxDrop{from{transform:translateY(-100%)}}
@keyframes cxBeat{0%{opacity:1}100%{opacity:.35}}
@media (prefers-reduced-motion:reduce){#cxBall .cxSpot,#cxBuild b,#cxBall .cxRays,#cxBall .cxGlint,#cxBall .cxSpot i{animation:none}}
</style>"""

CLIMAX_JS = r"""function climaxNarrow(){if(run&&run.cxWin){run.window=run.cxWin;run.cxWin=0;run.cxWide=0}}
function climaxNoise(){let nb=climaxWhoosh.nb;if(ac&&(!nb||nb.sampleRate!==ac.sampleRate)){nb=climaxWhoosh.nb=ac.createBuffer(1,Math.round(ac.sampleRate*.6),ac.sampleRate);const d=nb.getChannelData(0);for(let i=0;i<d.length;i++)d[i]=Math.random()*2-1}return nb}
function climaxWhoosh(t){try{const nb=climaxNoise();
const n=ac.createBufferSource(),f=ac.createBiquadFilter(),g=ac.createGain();n.buffer=nb;f.type='bandpass';f.Q.value=1.2;f.frequency.setValueAtTime(500,t);f.frequency.exponentialRampToValueAtTime(5000,t+.24);g.gain.setValueAtTime(.0001,t);g.gain.exponentialRampToValueAtTime(.5,t+.2);g.gain.exponentialRampToValueAtTime(.0001,t+.32);n.connect(f);f.connect(g);g.connect(master);n.start(t);n.stop(t+.34);add(n);
const o=ac.createOscillator(),og=ac.createGain();o.type='sine';o.frequency.setValueAtTime(140,t+.24);o.frequency.exponentialRampToValueAtTime(38,t+.6);og.gain.setValueAtTime(.0001,t+.24);og.gain.exponentialRampToValueAtTime(.8,t+.25);og.gain.exponentialRampToValueAtTime(.0001,t+.62);o.connect(og);og.connect(master);o.start(t+.24);o.stop(t+.64);add(o);
const c=ac.createBufferSource(),cf=ac.createBiquadFilter(),cg=ac.createGain();c.buffer=nb;cf.type='highpass';cf.frequency.value=2500;cg.gain.setValueAtTime(.35,t+.24);cg.gain.exponentialRampToValueAtTime(.0001,t+.5);c.connect(cf);cf.connect(cg);cg.connect(master);c.start(t+.24,.1);c.stop(t+.52);add(c)}catch(e){}}
function climaxLabel(text,cls){const l=$('climaxChance');if(text===null){l.hidden=true;return}l.textContent=text;l.className=cls||'';l.hidden=false}
function climaxLayer(id,html){let e=$(id);if(!e){e=document.createElement('div');e.id=id;e.hidden=true;e.setAttribute('aria-hidden','true');e.innerHTML=html;document.body.append(e)}return e}
function climaxBeat(b){const s=run.p+'s',d=-((((b%1)+1)%1)*run.p)+'s';[climaxLayer('cxBuild','<i><b></b><b></b><b></b><b></b></i>').firstChild].forEach(e=>{e.style.setProperty('--beat',s);e.style.animationDelay=d})}
function climaxClear(){document.body.classList.remove('cxOn','cxLite');const sh=$('scene');if(sh&&sh._sh)sh._sh.cancel();const a=$('cxBuild'),z=$('cxBoom');if(a){a.hidden=true;a.style.opacity='0';a.classList.remove('party')}if(z)z.hidden=true;const m=$('cxBall');if(m)m.hidden=true;const fv=$('cxFever');if(fv)fv.hidden=true;const dm=$('cxDim');if(dm){dm.getAnimations().forEach(a=>a.cancel());dm.hidden=true}const nz=$('cxNote');if(nz)nz.hidden=true;$('climaxChance').hidden=true}
function climaxBall(){let m=$('cxBall');if(m)return m;let h='<i class="cxRays"></i><i class="cxOrb"></i>';[[-.28,.05,0],[.22,-.12,.5],[.05,.3,1],[-.1,-.2,.25],[.3,.2,.8]].forEach(([gx,gy,dl])=>{h+='<i class="cxGlint" style="left:calc(50% + var(--orb)*'+gx+');top:calc(var(--orb)*'+(.22+gy)+');animation-delay:-'+dl+'s">✦</i>'});const cols=['#fff','#fff','#ffe36e','#ff8fc8','#8ff0dc','#a9b1ff'];for(let k=0;k<22;k++){const r=(12+((k*37)%80))+'vmax',z=26+(k*7)%22,c=cols[k%cols.length];h+='<span class="cxSpot" style="animation-duration:'+(7+(k%5)*1.3)+'s;animation-delay:-'+(k*0.61)+'s'+(k%2?';animation-direction:reverse':'')+'"><i style="left:'+r+';top:0;width:'+z+'px;height:'+z+'px;margin:-'+z/2+'px;background:radial-gradient(circle,#fff 0 20%,'+c+' 45%,transparent 70%)"></i></span>'}m=document.createElement('div');m.id='cxBall';m.hidden=true;m.setAttribute('aria-hidden','true');m.innerHTML=h;document.body.append(m);return m}
function climaxBoom(){let z=$('cxBoom');if(z)return z;z=climaxLayer('cxBoom','<div class="cxCut"><i class="cxLines"></i></div><i class="cxPop"></i><i class="cxRing"></i><div class="cxWord"><b>CLIMAX!!</b><small>ノーミス！</small></div>');const bits=z._bits=[],cols=['#ff4f9a','#ffd400','#4fe3c1','#6f7bff','#fff','#ff9a3c'];for(let k=0;k<28;k++){const e=document.createElement('i');e.className='cxBit';e.style.background=cols[k%cols.length];z.append(e);bits.push(e)}return z}
function climaxFever(){let f=$('cxFever');if(f)return f;let h='<i class="cxBeam"></i><i class="cxBeam"></i><i class="cxBeam"></i><i class="cxBeam"></i><i class="cxFlashA"></i>';const cols=['#fff','#ffe36e','#ff8fc8','#8ff0dc'];for(let k=0;k<14;k++)h+='<i class="cxUp" style="left:'+((k*37+9)%100)+'%;background:'+cols[k%4]+';animation-duration:'+(2.4+(k%5)*.5)+'s;animation-delay:-'+(k*.37)+'s"></i>';for(let k=0;k<16;k++)h+='<i class="cxFw"></i>';f=climaxLayer('cxFever',h);f._fw=[...f.querySelectorAll('.cxFw')];f._k=0;return f}
function climaxNote(){let z=$('cxNote');if(z)return z;let h='';const sc=['#ffd400','#ff4f9a','#4fe3c1','#6f7bff','#ff9a3c','#ffd400','#ff4f9a','#4fe3c1','#6f7bff','#ff9a3c'];for(let g=0;g<2;g++){h+='<i class="nB"></i>';for(let j=0;j<10;j++)h+='<i class="nS" style="color:'+sc[j]+'">★</i>'}{const cs=['#ffd400','#ff4f9a','#4fe3c1','#6f7bff','#ff9a3c'];let d='';for(let j=0;j<5;j++){const a=j/5*Math.PI*2;d+='<i style="left:'+(Math.cos(a)*70).toFixed(1)+'px;top:'+(Math.sin(a)*70).toFixed(1)+'px;background:'+cs[j]+'"></i>'}h+='<i class="nW"><i class="nA">'+d+'</i></i>'}z=climaxLayer('cxNote',h);z._g=[0,1].map(g=>({b:z.children[g*11],s:[...z.children].slice(g*11+1,g*11+11)}));z._w=z.querySelector('.nW');z._a=z.querySelector('.nA');z._k=0;return z}
function climaxApproach(b){const z=$('cxNote'),x=run.st||run.cx,r=run,G=scoreGeometry,lite=performance.now()<lightUntil;if(lite!==!!x.lite){x.lite=lite;document.body.classList.toggle('cxLite',lite)}if(!z||z.classList.contains('cxWait')||!x.sbox||!G||reducedFx.matches)return;const T=r.targets;if(x.ai==null)x.ai=x.i+1;while(x.ai<T.length&&(T[x.ai].state||T[x.ai].timeBeat<b-.02))x.ai++;const n=T[x.ai];if(!n)return;const Y=(x.sbox.top+x.sbox.height*.54).toFixed(1);if(x.an===x.ai)return;const gap=n.timeBeat-b;if(gap>1)return;x.an=x.ai;const vb=Math.max(0,scoreViewBeat),X0=x.sbox.left+3+G.anchor+(scoreNotationX(n.beat,G.w,G.map)-scoreX(vb,G.w))*G.glyphScale,X1=x.sbox.left+3+G.anchor+(scoreNotationX(n.beat,G.w,G.map)-scoreX(n.timeBeat,G.w))*G.glyphScale;const A=z._a;A._an&&A._an.cancel();A.style.opacity='';const ms=Math.max(80,gap*r.p*1000),late=40,t0=(x.spin=(x.spin||0)+1)*77;const W=z._w;W._an&&W._an.cancel();W._an=W.animate([{transform:'translate('+X0.toFixed(1)+'px,'+Y+'px)'},{transform:'translate('+X1.toFixed(1)+'px,'+Y+'px)'}],{duration:ms,easing:'linear',fill:'forwards'});A._an=A.animate([{transform:'rotate('+t0+'deg) scale(1)',opacity:0},{transform:'rotate('+(t0+80)+'deg) scale(.82)',opacity:1,offset:.2},{transform:'rotate('+(t0+360)+'deg) scale(0)',opacity:1}],{duration:ms+late,easing:'linear',fill:'forwards'})}
function climaxNoteBurst(p){const z=$('cxNote'),x=run.st||run.cx;if(!z||z.classList.contains('cxWait')||!x.sbox||reducedFx.matches)return;const head=$('playhead'),lx=parseFloat(head&&head.style.left);if(!isFinite(lx))return;const X=x.sbox.left+3+lx,Y=x.sbox.top+x.sbox.height*.54,k=z._k++,g=z._g[k%2],E='cubic-bezier(.1,.8,.3,1)',big=!!(run.cx&&run.cx.phase==='party'),m=big?1:.5;g.b.style.left=X+'px';g.b.style.top=Y+'px';
g.b.animate([{transform:'rotate('+(k*23)+'deg) scale('+(big?.6:.3)+')',opacity:.9},{transform:'rotate('+(k*23+12)+'deg) scale('+(big?1.6:1.1)+')',opacity:0}],{duration:big?240:200,easing:'ease-out'});
const r0=((k%3)-1)*.1;g.s.forEach((e,j)=>{if(j>(big?7:5))return;/* サビ中は10個・2倍、右（これから来る音符）へは飛ばさない */const a=(big?.45+j/7*1.1:[.25,.75,1.25,1.75,.75,1.25][j])*Math.PI+(big?r0*.3:r0),d=(big?(j%2?90:135):(j<4?85:52))*(p>=900?1:.8),sx=X+Math.cos(a)*d,sy=Y+Math.sin(a)*d;e.animate([{transform:'translate('+X+'px,'+Y+'px) rotate(0) scale('+(.4*m)+')',opacity:1},{transform:'translate('+(X+Math.cos(a)*d*.75)+'px,'+(Y+Math.sin(a)*d*.75)+'px) rotate('+(j%2?200:-200)+'deg) scale('+Math.min(1,1.15*m)+')',opacity:1,offset:.55},{transform:'translate('+sx+'px,'+(sy+(big?24:18))+'px) rotate('+(j%2?300:-300)+'deg) scale('+(.5*m)+')',opacity:0}],{duration:big?480:430,easing:E})});const A=z._a;A._an&&A._an.cancel();A.style.opacity='0'}
function climaxShake(px,ms){if(reducedFx.matches)return;const sc=$('scene');if(!sc)return;sc._sh&&sc._sh.cancel();const k=[0,1,-.9,.75,-.55,.35,-.2,.08,0];sc._sh=sc.animate(k.map((v,i)=>({transform:'translate('+(v*px).toFixed(1)+'px,'+((i%2?-.5:.5)*v*px).toFixed(1)+'px)'})),{duration:ms,easing:'linear'})}
function resultCutin(grade,newBest){try{const RK='DCBAS',key='bp-rank-'+stage,prev=safeGet(key)||'',up=prev&&RK.indexOf(grade)>RK.indexOf(prev);if(stage<builtinCount&&RK.indexOf(grade)>RK.indexOf(prev))safeSet(key,grade);
const big=grade==='S'||grade==='A',sub=up?'RANK UP!':newBest?'NEW BEST!':'';if(!big&&!sub)return;if(reducedFx.matches)return;
let z=$('rsCut');if(!z){let h='<div class="rBand"><i></i></div><div class="rWord"><b></b><small></small></div>';const cs=['#ffd400','#ff4f9a','#4fe3c1','#6f7bff','#ff9a3c'];for(let k=0;k<14;k++)h+='<i class="rStar" style="color:'+cs[k%5]+'">★</i>';z=document.createElement('div');z.id='rsCut';z.hidden=true;z.setAttribute('aria-hidden','true');z.innerHTML=h;document.body.append(z)}
z.className=grade==='S'?'s':big?'':'mini';z.querySelector('b').textContent=big?grade+' RANK'+(grade==='S'?'!!':'!'):sub;const sm=z.querySelector('small');sm.textContent=big?sub:'';sm.style.display=big&&sub?'':'none';
clearTimeout(z._t);z._t=setTimeout(()=>{z.hidden=false;const D=big?1700:1300,band=z.querySelector('.rBand'),w=z.querySelector('.rWord'),T='translate(-50%,-50%) ';
band.animate([{transform:'skewY(-6deg) scaleY(0)',opacity:1,easing:'ease-out'},{transform:'skewY(-6deg) scaleY(1.15)',opacity:1,offset:.08},{transform:'skewY(-6deg) scaleY(1)',opacity:1,offset:.14},{transform:'skewY(-6deg) scaleY(1)',opacity:1,offset:.86},{transform:'skewY(-6deg) scaleY(0)',opacity:1}],{duration:D,easing:'linear'});
band.firstChild.animate([{transform:'translateX(0)'},{transform:'translateX(-50%)'}],{duration:260,iterations:Math.ceil(D/260)});
w.animate([{transform:T+'translateX(110vw) skewX(-24deg)',opacity:1,easing:'cubic-bezier(.2,.8,.3,1)'},{transform:T+'translateX(-3vw) skewX(-10deg)',opacity:1,offset:.16},{transform:T+'translateX(0) skewX(-8deg) scale(1.08)',opacity:1,offset:.24},{transform:T+'skewX(-8deg)',opacity:1,offset:.84,easing:'cubic-bezier(.6,0,.9,.4)'},{transform:T+'translateX(-120vw) skewX(-24deg)',opacity:1}],{duration:D,easing:'linear'});
const stars=[...z.querySelectorAll('.rStar')].slice(0,big?14:8),far=Math.max(innerWidth,innerHeight)*(big?.55:.35);stars.forEach((e,k)=>{const a=k/stars.length*Math.PI*2+Math.random()*.3,d=far*(.5+Math.random()*.5);e.animate([{transform:'translate(0,0) scale(.4) rotate(0)',opacity:1},{transform:'translate('+Math.cos(a)*d*.8+'px,'+Math.sin(a)*d*.8+'px) scale(1.3) rotate(200deg)',opacity:1,offset:.6},{transform:'translate('+Math.cos(a)*d+'px,'+(Math.sin(a)*d+60)+'px) scale(.6) rotate(320deg)',opacity:0}],{duration:1100+Math.random()*300,delay:D*.2,easing:'cubic-bezier(.1,.7,.3,1)'})});
if(big&&$('accentEnabled').checked&&ac&&ac.state==='running'){const t=ac.currentTime+.01;climaxWhoosh(t);const N=grade==='S'?[0,4,7,12,16,19,24]:[0,4,7,12];N.forEach((d,i)=>tone(t+.26+i*.06,72+d,.1,i===N.length-1?.34:.14,'triangle'))}
setTimeout(()=>{const px=grade==='S'?32:grade==='A'||grade==='B'?22:12,K=[0,1,-.9,.75,-.55,.35,-.2,.08,0];[$('results'),z].forEach((el,j)=>{if(!el)return;el.animate(K.map((k,i)=>({transform:'translate('+(k*px*(i%2?-.35:.25)).toFixed(1)+'px,'+(k*px).toFixed(1)+'px)'})),{duration:grade==='S'?680:grade==='A'||grade==='B'?520:420,easing:'ease-out',composite:j?'add':'replace'})})},D*.2);z._t=setTimeout(()=>{z.hidden=true},D+200)},650)}catch(e){}}
function climaxPulse(){const f=$('cxFever'),x=run.cx;if(!f||f.classList.contains('cxWait')||!x.box||reducedFx.matches)return;const k=f._k++,b=x.box,cs=['#ffd400','#ff4f9a','#4fe3c1','#6f7bff','#fff'];
x.hits=(x.hits||0)+1;if(x.hits%8===0){climaxShake(9,240);const X=b.left+b.width*(.2+Math.random()*.6),Y=b.top+b.height*(.15+Math.random()*.3);f._fw.forEach((e,j)=>{const a=j/16*Math.PI*2,d=130+(j%3)*35;e.style.left=X+'px';e.style.top=Y+'px';e.style.background=cs[(j+k)%5];e.animate([{transform:'translate(0,0) scale(1.8)',opacity:1},{transform:'translate('+(Math.cos(a)*d)+'px,'+(Math.sin(a)*d)+'px) scale(1.2)',opacity:1,offset:.6},{transform:'translate('+(Math.cos(a)*d)+'px,'+(Math.sin(a)*d+40)+'px) scale(.3)',opacity:0}],{duration:800,easing:'cubic-bezier(.1,.7,.3,1)'})})}
if($('accentEnabled').checked&&ac&&ac.state==='running'){const P=[0,2,4,7,9,12,14,16],m=84+P[x.hits%P.length];tone(ac.currentTime+.005,m,.07,.07,'sine')}}
function climaxPrep(x){const boom=climaxBoom(),ball=climaxBall(),box=$('scene').getBoundingClientRect();x.box=box;x.sbox=$('score').getBoundingClientRect();const cx0=(box.left+box.width/2)+'px',cy0=(box.top+box.height/2)+'px',hb=Math.min(box.height*.62,180);const w=boom.querySelector('.cxWord');w.style.left=cx0;w.style.top=cy0;boom.querySelector('small').textContent=x.revived?'復活！':'ノーミス！';const cut=boom.querySelector('.cxCut');cut.style.top=(box.top+box.height/2-hb/2)+'px';cut.style.height=hb+'px';for(const e of boom.querySelectorAll('.cxPop,.cxRing,.cxBit')){e.style.left=cx0;e.style.top=cy0}boom.classList.add('cxWait');boom.hidden=false;{let d=$('cxDim');if(!d){d=document.createElement('div');d.id='cxDim';d.setAttribute('aria-hidden','true');document.body.append(d)}d.hidden=false}setTimeout(()=>{if(run&&run.cx===x&&x.phase==='chance'){ball.classList.add('cxWait');ball.hidden=false}},400);setTimeout(()=>{if(run&&run.cx===x&&x.phase==='chance'){const f=climaxFever();f.style.setProperty('--beat',run.p+'s');if(x.box){f.style.setProperty('--sb',(innerHeight-x.box.bottom)+'px');f.style.setProperty('--sh',(x.box.height*1.15)+'px')}f.classList.add('cxWait');f.hidden=false;const z=climaxNote();z.classList.add('cxWait');z.hidden=false}},700)}
function starsTick(b){const r=run;if(!r||!window.playerMode||b<0)return;if(!r.st){const sc=$('score');if(!sc)return;r.st={i:-1,sbox:sc.getBoundingClientRect()};climaxNote()}const z=$('cxNote');if(z.hidden)z.hidden=false;if(z.classList.contains('cxWait'))z.classList.remove('cxWait');climaxApproach(b)}
function climaxTick(b){const r=run,c=stages[stage]&&stages[stage].climax;if(!c||r.cxEnd)return;let x=r.cx;if(!x){const i=r.targets.findIndex(n=>n.beat>=c[1]-1e-6);if(i<0){r.cxEnd=1;return}x=r.cx={i,f:r.targets.findIndex(n=>n.beat>=c[0]-1e-6),phase:'wait',left:-1,hideAt:0,rec:[],late:false,revived:false}}
if(x.phase==='wait'&&b>=c[0]){x.phase='chance';r.cxWin=r.window;r.window*=1.1;r.cxWide=1.1;climaxBeat(b);climaxLayer('cxBuild','<i><b></b><b></b><b></b><b></b></i>').hidden=false;document.body.classList.add('cxOn');requestAnimationFrame(()=>{if(run&&run.cx===x)climaxPrep(x)});setTimeout(()=>{try{climaxNoise()}catch(e){}},250)}/* made, placed and laid out bars ahead of the lift, one piece per frame */
if(x.phase==='chance'){const left=climaxLeft(b);if(left!==x.left){x.left=left;climaxLabel(left>1?'🔥 サビまで '+left:left===1?'🔥 ラスト1小節！':'🔥 いまだ！','l'+Math.max(1,Math.min(4,left)));climaxGlow(left)}}
else if(x.phase==='fail'&&x.late&&b>=x.hideAt){climaxLabel(null);climaxNarrow();x.phase='end';r.cxEnd=1;document.body.classList.remove('cxOn')}
else if(x.phase==='party'&&b>=c[2]){climaxClear();x.phase='end';r.cxEnd=1}if(x.phase==='party'&&!r.st)climaxApproach(b)}
function climaxLeft(b){const c=stages[stage].climax;return Math.ceil((c[1]-b)/((c[1]-c[0])/4)-1e-9)}
function climaxGlow(left){const lv=Math.max(1,Math.min(4,left));if(!reducedFx.matches)$('cxBuild').style.opacity=String([1,.9,.65,.42,.22][lv])}
const CX_NEED=6,CX_AVG=800;/* a missed chance comes back after 6 taps averaging GREAT or better */
function climaxBreak(tb){const r=run,x=r&&r.cx,c=stages[stage]&&stages[stage].climax;if(!x||!c)return;const nt=r.targets[x.i].timeBeat;if(tb<c[0]-1e-6||tb>nt+1e-6)return;const late=tb>=nt-1e-6;
if(x.phase==='chance'||x.phase==='wait'){x.phase='fail';x.rec=[];x.late=late;x.hideAt=tb+2;climaxClear();document.body.classList.add('cxOn');climaxLabel(late?'チャンス失敗…':'ミス！ 復活まで '+CX_NEED,'fail')}
else if(x.phase==='fail'&&!x.late){x.rec=[];if(late){x.late=true;x.hideAt=tb+2;climaxLabel('チャンス失敗…','fail')}else climaxLabel('ミス！ 復活まで '+CX_NEED,'fail')}}
function climaxHit(n,p){const r=run;if(r&&r.st)climaxNoteBurst(p);const x=r&&r.cx;if(!x)return;if(x.phase==='party'){if(!r.st)climaxNoteBurst(p);climaxPulse();return}const note=r.targets[x.i];
if(x.phase==='fail'&&!x.late){if(n===note){x.late=true;x.hideAt=n.timeBeat+2;climaxLabel('チャンス失敗…','fail');return}
x.rec.push(p);const last=x.rec.slice(-CX_NEED),avg=last.reduce((a,v)=>a+v,0)/last.length;
if(last.length>=CX_NEED&&avg>=CX_AVG){x.phase='chance';x.revived=true;x.f=r.targets.indexOf(n)+1;x.left=climaxLeft(n.beat);$('cxBuild').hidden=false;document.body.classList.add('cxOn');climaxPrep(x);climaxGlow(x.left);climaxLabel('✨ 復活！','l1')}
else climaxLabel(last.length<CX_NEED?'復活まで '+(CX_NEED-last.length):'もっと正確に！','fail');return}
if(x.phase!=='chance'||n!==note)return;for(let k=Math.max(0,x.f);k<x.i;k++)if(r.targets[k].state!==1){climaxBreak(n.timeBeat);return}climaxParty()}
function climaxParty(){const x=run.cx;climaxNarrow();x.phase='party';climaxLabel(null);setTimeout(()=>{if(run&&run.cx===x&&x.phase==='party')climaxBall().classList.remove('cxWait');{const d=$('cxDim');if(d&&!reducedFx.matches){d.getAnimations().forEach(a=>a.cancel());d.animate([{opacity:0},{opacity:1}],{duration:500,easing:'ease-out',fill:'forwards'})}}const f=$('cxFever');if(f)f.classList.remove('cxWait');const z=$('cxNote');if(z)z.classList.remove('cxWait')},900);const build=climaxLayer('cxBuild','<i><b></b><b></b><b></b><b></b></i>');build.classList.add('party');build.style.opacity='1';build.hidden=false;
if($('accentEnabled').checked&&ac&&ac.state==='running'){const t=ac.currentTime+.01;climaxWhoosh(t);[0,4,7,12,16,19,24].forEach((d,i)=>tone(t+.26+i*.045,72+d,.09,i===6?.34:.13,'triangle'))}
const boom=climaxBoom(),word=boom.querySelector('.cxWord'),box=x.box;boom.classList.remove('cxWait');
if(reducedFx.matches||!box){word.style.opacity='1';setTimeout(()=>{word.style.opacity='0';boom.hidden=true},1200);return}
const T='translate(-50%,-50%) ';word.animate([{transform:T+'translateX(110vw) skewX(-24deg)',opacity:1,easing:'cubic-bezier(.2,.8,.3,1)'},{transform:T+'translateX(-3vw) skewX(-10deg)',opacity:1,offset:.16},{transform:T+'translateX(0) skewX(-8deg) scale(1.08)',opacity:1,offset:.24},{transform:T+'skewX(-8deg)',opacity:1,offset:.84,easing:'cubic-bezier(.6,0,.9,.4)'},{transform:T+'translateX(-120vw) skewX(-24deg)',opacity:1}],{duration:1900,easing:'linear'});
const cut=boom.querySelector('.cxCut');cut.animate([{transform:'skewY(-6deg) scaleY(0)',opacity:1,easing:'ease-out'},{transform:'skewY(-6deg) scaleY(1.15)',opacity:1,offset:.08},{transform:'skewY(-6deg) scaleY(1)',opacity:1,offset:.14},{transform:'skewY(-6deg) scaleY(1)',opacity:1,offset:.86},{transform:'skewY(-6deg) scaleY(0)',opacity:1}],{duration:1900,easing:'linear'});
const land=300;setTimeout(()=>{if(run&&run.cx===x)climaxShake(14,380)},land);
boom.querySelector('.cxPop').animate([{transform:'scale(.2) rotate(0)',opacity:1},{transform:'scale(2.8) rotate(25deg)',opacity:0}],{duration:520,delay:land,easing:'cubic-bezier(.1,.8,.3,1)'});boom.querySelector('.cxRing').animate([{transform:'scale(.15)',opacity:1},{transform:'scale(3.2)',opacity:0}],{duration:600,delay:land,easing:'cubic-bezier(.1,.8,.3,1)'});
cut.firstChild.animate([{transform:'translateX(0)'},{transform:'translateX(-50%)'}],{duration:260,iterations:8});

const bits=boom._bits,far=Math.max(innerWidth,innerHeight)*.6;requestAnimationFrame(()=>bits.forEach((e,k)=>{const a=k/bits.length*Math.PI*2+Math.random()*.3,d=far*(.35+Math.random()*.65),dx=Math.cos(a)*d,dy=Math.sin(a)*d-60,rot=Math.random()*720-360;e.animate([{transform:'translate(-50%,-50%) scale(.6)',opacity:1},{transform:'translate('+dx+'px,'+dy+'px) rotate('+rot+'deg) scale(1.1)',opacity:1,offset:.7},{transform:'translate('+dx+'px,'+(dy+120)+'px) rotate('+(rot*1.3)+'deg)',opacity:0}],{duration:1400+Math.random()*500,delay:land-16,easing:'cubic-bezier(.2,.7,.3,1)'})}));
setTimeout(()=>{if(run&&run.cx===x)boom.hidden=true},2100)}
"""

CLIMAX_PATCHES = [
    # 結果画面: Aランク以上、自己ベスト、ランクアップでカットイン
    ("if(rate>=.65){burst(48,'resultParticles');victorySound(rate)}}", "if(rate>=.65){burst(48,'resultParticles');victorySound(rate)}resultCutin(grade,r.points>previousBest)}"),
    # 吹奏楽部員版（旧称 奏者版）: どの難易度でも、タイミングのバーなし・音符に★。曲の選択画面で切り替え
    ('<select id="songLevel" aria-label="譜面の難しさ"></select></div>', '<select id="songLevel" aria-label="譜面の難しさ"></select></div><label id="playerWrap"><input id="playerMode" type="checkbox"><b>音ゲーモード</b><small>ピンクのバーでタイミングを示す。オフ（ふだん）は吹奏楽部員向けで、集まる光と★で合わせる</small></label><style>#playerWrap{display:flex;align-items:center;gap:8px;margin:8px 0 2px;padding:8px 12px;border:3px solid var(--grape);border-radius:14px;background:#fff;box-shadow:0 3px 0 var(--grape);cursor:pointer}#playerWrap input{flex:none;width:22px;height:22px;margin:0;accent-color:#ff4f9a}#playerWrap b{flex:none}#playerWrap small{font-size:12px;opacity:.75;line-height:1.3}</style><script>(()=>{const c=document.getElementById("playerMode"),set=v=>{window.playerMode=v;document.body.classList.toggle("playerMode",v)};let g=false;try{g=localStorage.getItem("bp-game")==="1"}catch(e){}c.checked=g;set(!g);c.onchange=()=>{set(!c.checked);try{localStorage.setItem("bp-game",c.checked?"1":"0")}catch(e){}}})()</script>'),
    ('<div id="feverLabel" hidden>✦ FEVER TIME ✦</div>', CLIMAX_HTML),
    ("n.state=2;run.done++;run.combo=0;mark(n);missed=true", "n.state=2;run.done++;run.combo=0;mark(n);missed=true;climaxBreak(n.timeBeat)"),
    ("run.extra++;run.combo=0;", "run.extra++;run.combo=0;climaxBreak(beat);"),
    ("run.maxCombo=Math.max(run.combo,run.maxCombo);", "run.maxCombo=Math.max(run.combo,run.maxCombo);climaxHit(n,p);"),
    # the chance is meant to feel good: 10% more room either side, in the window and the grades
    ("const e=Math.abs(n.error),p=e<=10?1000:e<=25?800:e<=45?500:200",
     "const e=Math.abs(n.error)/(run.cxWide||1),p=e<=10?1000:e<=25?800:e<=45?500:200"),
    ("n.state=1;n.error=0;r.done++", "n.state=1;n.error=0;r.done++;climaxHit(n,1000)"),
    ("if(run.demo)demoStep(b)", "climaxTick(b);starsTick(b);if(run.demo)demoStep(b)"),
    # FEVER TIME (on from 12 in a row, nearly always) is gone: the climax is the one big moment
    ("const on=!!run&&!run.demo&&run.combo>=12", "const on=false"),
    ("$('scene').classList.remove('good','fever');$('feverLabel').hidden=true;",
     "$('scene').classList.remove('good','fever');$('feverLabel').hidden=true;climaxClear();"),
]


def climax_fx(html):
    """サビチャンス: from a few bars before the song's biggest lift (stage.climax = [from, at, end]
    in beats), a banner counts the bars down; every note up to and including the first one of the
    lift without a miss or a stray tap sets the screen off (flash, CLIMAX!!, confetti, a spinning
    rainbow and a rising chime) until `end`. FEVER TIME is switched off. During the chance the timing window
    and the grade limits are 10% wider. A miss on the way in loses the chance; 6 taps averaging GREAT or better bring it back, as long as
    the first note of the lift is still ahead. The score stays above every effect."""
    if "function climaxTick(" in html:
        return html
    for a, b in CLIMAX_PATCHES:
        if html.count(a) != 1:
            raise SystemExit(f"the game changed near {a!r}; update climax_fx")
        html = html.replace(a, b)
    i = html.index("function hit(")
    return html[:i] + CLIMAX_JS + html[i:]
MARK_KEYS = [  # a beat key on a 1/3840-beat grid: exact for triplets, sixteenths and their mixes
    ("const key=Number(n.dataset.beat);", "const key=Math.round(Number(n.dataset.beat)*3840);"),
    ("forEach(g=>scoreMarks.set(Number(g.dataset.beat),", "forEach(g=>scoreMarks.set(Math.round(Number(g.dataset.beat)*3840),"),
    ("const g=scoreMarks.get(n.beat);", "const g=scoreMarks.get(Math.round(n.beat*3840));"),
]


def triplet_marks(html):
    """A judged note colours its note head through a map keyed by beat. The score's beat (bar start
    + beats into the bar) and the target's (running sum) can differ in the last bit for triplets,
    so a third of a beat missed the map and the note stayed black (Kihon, Kihon 4, Thunder Riff)."""
    if "scoreMarks.get(Math.round(" in html:
        return html
    for a, b in MARK_KEYS:
        if html.count(a) != 1:
            raise SystemExit(f"the game changed near {a!r}; update triplet_marks")
        html = html.replace(a, b)
    return html

NEXT_SAFE = [  # 次の曲 moves from just above the TAP pad to the song's header, next to ■
    ('<p id="status" role="status">準備完了</p><button id="playNext" type="button">次の曲 ▶</button></div>', '<p id="status" role="status">準備完了</p></div>'),
    ('<button id="stop" aria-label="演奏を停止">■</button></div>', '<button id="playNext" type="button">次の曲</button><button id="stop" aria-label="演奏を停止">■</button></div>'),
    ("#playNext{flex:none;margin-left:8px;padding:5px 12px;", "#playNext{flex:none;margin-left:0;padding:6px 10px;"),
    # back and next read as words, not two arrows: 曲一覧 / 次の曲
    ('<span class="backArrow" aria-hidden="true">←</span><span>選曲へ戻る</span>', '<span class="backArrow" aria-hidden="true">←</span><span>曲一覧</span>'),
    ("@media (max-width:520px){#playBack span:not(.backArrow){display:none}", "@media (max-width:520px){#playBack .backArrow{display:none}"),
    (".gameSong{min-width:6.5em}", ".gameSong{min-width:5em}@media (max-width:430px){.gameHeader{gap:6px!important}.gameHeader #tempo{padding:2px 7px!important;font-size:13px!important}.gameHeader #playBack,.gameHeader #playNext{padding:6px 8px!important}}@media (max-width:380px){.gameHeader #tempo{display:none}}"),
]


def safe_next(html):
    """次の曲 sat just above the TAP pad, so a hurried tap could skip the song. It now sits in the
    header, beside the stop button, as far from the pad as the screen allows. The header and HUD it
    edits come from the pop theme, so it runs on the themed page (the release step), not in main()."""
    if '<button id="playNext" type="button">次の曲</button><button id="stop"' in html:
        return html
    for a, b in NEXT_SAFE:
        if html.count(a) != 1:
            raise SystemExit(f"the game changed near {a[:40]!r}; update safe_next")
        html = html.replace(a, b)
    return html
LIST_RETURN = "renderSongs();showScreen('select')}"


def list_return(html):
    """Back to the song list (曲一覧 or the results' back button) shows the song just played, in the
    middle of the screen, instead of the top of the list."""
    if "function showCurrentSong(" in html:
        return html
    if html.count(LIST_RETURN) != 2:
        raise SystemExit("the game changed near the song-list buttons; update list_return")
    html = html.replace(LIST_RETURN, "renderSongs();showScreen('select');showCurrentSong()}")
    i = html.index("function renderSongs(")
    fn = ("function showCurrentSong(){requestAnimationFrame(()=>{const e=document.querySelector('#songList [data-stage=\"'+stage+'\"]');"
          "if(e)e.scrollIntoView({block:'center'})})}\n")
    return html[:i] + fn + html[i:]


def demo_play(html):
    """お手本: the demo plays every note the way a player would: the tap sound on time (scheduled
    on the audio clock just ahead) and the same PERFECT / ring / combo feedback as a real hit.
    Before, the low-latency engine played no sound at all and showed a ♪ now and then."""
    if "function demoStep(" in html:
        return html
    for a in DEMO_SOUNDS:
        assert html.count(a) == 1, a[:50]
        html = html.replace(a, "")
    assert html.count(DEMO_FLASH) == 1
    html = html.replace(DEMO_FLASH, "if(run.demo)demoStep(b)")
    i = html.index("function hit(")
    return html[:i] + DEMO_STEP + html[i:]


def album_perf(html_path):
    """The performance work of branch codex/album-52871245815 (rolling score window, reused
    animations, bounded backing check, stall grace in frame/hit; see CLAUDE.md), kept as a patch
    on the built page. Its stages hunk (straight timing for the two jazz songs) is left out: those
    songs were replaced. tests/perf-clean.cjs measures it."""
    if "function updateBarWindow" in html_path.read_text(encoding="utf-8"):
        return
    r = subprocess.run(["patch", "-s", "-p2", "--no-backup-if-mismatch", str(html_path), str(HERE / "album_perf.patch")],
                       capture_output=True, text=True)
    if r.returncode:
        raise SystemExit("album_perf.patch no longer applies; update it:\n" + r.stdout + r.stderr)


def simple_settings(html):
    """One audio path, the fastest: no engine choice, no low-latency switch, no diagnostics."""
    if "$('audioEngine').value='legacy';" in html:
        return html
    for a, b in SIMPLE_SETTINGS:
        if html.count(a) != 1:
            raise SystemExit(f"the game changed near {a!r}; update simple_settings")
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
    shutil.copy(HERE / "og.png", dest / "og.png")  # link preview image (OGP)
    html_path, man_path = dest / "index.html", dest / "audio" / "manifest.json"
    html = html_path.read_text(encoding="utf-8")
    m = re.search(r"^const stages=(.*);$", html, re.M)
    stages = json.loads(m.group(1))
    man = json.loads(man_path.read_text(encoding="utf-8"))
    by_title = {s["title"]: i for i, s in enumerate(stages)}
    tracks = {t["title"]: i for i, t in enumerate(man["tracks"])}
    done, missing, meters = [], [], []
    catalog = {x["id"]: x["title"] for x in json.loads((HERE / "songs100.json").read_text(encoding="utf-8"))}
    for meta_path in sorted(output.glob("songs/*/meta.json")):
        folder = meta_path.parent
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        title = meta["song"]["title"]
        if catalog.get(meta["song"]["id"], title) != title:
            continue  # an earlier song in a place the catalog has given to a new one
        was = meta["song"].get("was", title)  # a new song in another song's catalog place
        if was not in by_title and meta["song"]["id"] > 100:  # a new song beyond the first catalog
            stages.append(dict(title=was, genre=meta["song"]["genre"], icon=meta["song"]["icon"]))
            by_title[was] = len(stages) - 1
            man["tracks"].append(dict(title=was, file=""))
            tracks[was] = len(man["tracks"]) - 1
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
        score = (folder / "score.abc").read_text(encoding="utf-8")
        # The score's own tempo counts the beat, even when ACE wrote twice the asked tempo: a fast
        # swing (Lemon Street, 200) swings at that beat. half=2 would count it in half time.
        half = (fit or {}).get("half", 1)  # 2: ACE wrote twice the asked tempo and the song is counted at half
        bpm /= half
        b0 = 4. * meta["report"].get("start_bar", 0) / half  # score beat at the start of the remake's mp3
        starts, first = song_bars(score, b0, 4 * len(new[2]["bars"]) / half, half)
        if half != int(half):  # a 3:2 count (ACE wrote 120 for an 80 song): 4-beat bars from the measured beat
            starts = [4. * i for i in range(int((tr["duration"] - zero) * bpm / 240) + 1)]
            first = 0
        taps = [t / half for t in onsets(new[2])]  # new[2]: the melody onsets
        if half != int(half):  # a 3:2 count (ACE's 120 for an 80 song): back onto the 16th grid
            taps = sorted({round(t * 4) / 4 for t in taps})
        taps = [t for t in taps if starts[0] <= t < starts[-1] and t % .25 == 0]
        strength = onset_curve(folder / tr["file"], bpm, start=zero)
        cache = ONSETS / f"{title}.npy"
        if not cache.exists():
            raise SystemExit(f"no harmonic onsets for {title}: run harmonic_onsets.py (ACE_ONSETS={ONSETS})")
        harm = curve_strength(np.load(cache), bpm, start=zero)
        swing = swing_ratio(strength, starts[-1])  # where the music's off-beat eighths fall
        if swing > .5:  # swung: the off-beat eighth sounds late, and there are no sixteenths
            h0 = harm
            harm = lambda t, h0=h0, sw=swing: (h0(t // 1 + sw) if t % 1 == .5 else 0. if t % .5 else h0(t))  # noqa: E731
        drums = strength
        if swing > .5:
            drums = lambda t, d0=strength, sw=swing: (d0(t // 1 + sw) if t % 1 == .5 else 0. if t % .5 else d0(t))  # noqa: E731
        taps = audio_taps(harm, starts)  # the charts follow the recording, not ACE's score
        charts = level_charts(taps, starts, bpm, audible_beats(folder / tr["file"], bpm, start=zero), harm,
                              drums=drums, straight=swing <= .5,
                              triplets=meta["song"]["genre"] not in ("samba", "latin", "bossa"),
                              bands=drum_bands(folder / tr["file"], bpm, start=zero), genre=meta["song"]["genre"],
                              hold=sustain_test(folder / tr["file"], bpm, drums, start=zero))
        lead = lead_rest_bars(charts)  # whole bars of rest at the start are cut, with their audio
        p = 60 / bpm
        tail = tr["duration"] - zero - starts[-1] * p  # music the mp3 holds after its last bar
        end, fade_at, fade = song_end(score, b0, starts, first, lead, p, tail, half)
        cx = climax_bar(folder / tr["file"], starts, p, zero, lead, end)  # where the song lifts most
        if cx is not None:
            print(f"{title}: climax bars {cx[0] - lead + 1}-{cx[1] - lead} of {end - lead}", flush=True)
        charts = {k: v[lead:end] for k, v in charts.items()}
        if title in KIHON_PLANS:  # designed practice charts, not the recording's
            charts = kihon_charts(end - lead, KIHON_PLANS[title])
        name = tr["file"].replace(".mp3", f"-s{lead + 1}e{end}o{round(zero * 1000)}.mp3")  # a new name: the game caches by name
        dur, peak = trim_audio(folder / tr["file"], dest / "audio" / name, zero + starts[lead] * p,
                               fade_at=fade_at - starts[lead] * p, fade=fade,
                               min_len=(starts[end] - starts[lead]) * p + .3)
        tr = dict(tr, file=name, bars=end - lead, duration=dur, peak=peak)
        if any(abs(starts[i + 1] - starts[i] - 4) > 1e-9 for i in range(lead, end)):
            meters.append(title)
        tr = dict(tr, bpm=bpm)
        place = by_title[was] / len(stages)
        level = "easy" if place < 1 / 3 else "normal" if place < 2 / 3 else "hard"
        pick = dict(new[0], bars=charts[level])
        stage = dict(title=title, genre=old.get("genre", pick["genre"]), icon=old.get("icon", pick["icon"]),
                     desc=pick["desc"].rsplit(" · ", 1)[0].replace("AI作曲（ACE Music）· ", "").replace("AI作曲（ACE Music）", ""), bpm=bpm, bars=pick["bars"],
                     levels=dict(auto=charts[level], **charts), **({"swing": swing} if swing > .5 else {}),
                     **({"climax": [starts[cx[0] - 4] - starts[lead], starts[cx[0]] - starts[lead], starts[cx[1]] - starts[lead]]} if cx is not None else {}),
                     **({"isNew": 1} if meta["song"]["id"] > 100 else {"updated": 1}))
        if swing > .5 and stage["genre"] not in SWING_ALWAYS:
            sb = [j - lead for j in swing_bars(strength, starts, swing) if lead <= j < end]
            if len(sb) < end - lead:
                stage["swingBars"] = sb
                print(f"{title}: swings in {len(sb)} of {end - lead} bars", flush=True)
        stages[by_title[was]] = stage
        old_file = man["tracks"][tracks[was]]["file"]
        man["tracks"][tracks[was]] = dict(title=title, bpm=tr["bpm"], bars=tr["bars"], swing=swing, file=tr["file"],
                                            peak=tr["peak"], duration=tr["duration"])
        if old_file and not any(t["file"] == old_file for t in man["tracks"]):
            (dest / "audio" / old_file).unlink(missing_ok=True)
        done.append(dict(id=meta["song"]["id"], title=title, level=level, bars=tr["bars"], bpm=tr["bpm"],
                         old_per_bar=round(density(old), 2), new_per_bar=round(density(stage), 2)))
    keep = [i for i, st in enumerate(stages) if st["title"] not in KIHON_PLANS]  # v0.85's 200 songs
    order = [keep[i] for i in spread_genres([stages[i] for i in keep])]  # the v0.74-v0.85 order
    extra = sorted((i for i in range(len(stages)) if i not in keep), key=lambda i: stages[i]["title"])  # Kihon, Kihon 2
    order += extra
    placed = [stages[i] for i in order]
    k2 = [j for j, st in enumerate(placed) if st["title"] == "Kihon 2"]
    k3 = [j for j, st in enumerate(placed) if st["title"] == "Kihon 3"]
    k4 = [j for j, st in enumerate(placed) if st["title"] == "Kihon 4"]
    # the v0.86 order (Kihon 2, 3 and 4 are last in placed, so the indices agree)
    new86 = shuffled_order([st for st in placed if st["title"] not in ("Kihon 2", "Kihon 3", "Kihon 4")])
    mid = new86[:1] + k2 + new86[1:]  # v0.88: Kihon 2 second
    v91 = new86[:1] + k2 + k3 + new86[1:]  # v0.91: Kihon 3 third
    new = new86[:1] + k2 + k3 + k4 + new86[1:]  # Kihon 4 fourth
    # saved scores move by place: v74, v86, kihon2, kihon3, kihon4, each from the order before it;
    # each call is inserted before the previous one, so the last step is called first
    if k4:
        html = reorder_records(html, [v91.index(i) if i in v91 else 999 for i in new], "kihon4")
    if k3:
        html = reorder_records(html, [mid.index(i) if i in mid else 999 for i in v91], "kihon3")
    if k2:  # only once the song is in, or the flag would be set before there is anything to move
        html = reorder_records(html, [new86.index(i) if i in new86 else 999 for i in mid], "kihon2")
    html = reorder_records(html, [i if i < len(keep) else 999 for i in new86], "v86")
    html = reorder_records(html, order, "v74")
    stages = level_by_place([placed[i] for i in new])
    stages = [samba_two_four(st) for st in stages]
    html = html[:m.start(1)] + json.dumps(stages, ensure_ascii=False, separators=(",", ":")) + html[m.end(1):]
    html = new_song_filter(simple_settings(bar_swing(juicy_hits(clear_feedback(triplet_swing_label(readable_score(variable_meter(fade_out_ending(tap_on(drum_tap(round_tempo_labels(decoder_sync(linear_score(add_level_picker(html)), make_sync_reference(dest / "audio"))))))))))))))
    html_path.write_text(html, encoding="utf-8")
    album_perf(html_path)
    html_path.write_text(list_return(climax_fx(triplet_marks(play_ui(dotted_notes(demo_play(html_path.read_text(encoding="utf-8"))))))), encoding="utf-8")
    man_path.write_text(json.dumps(man, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(replaced=len(done), not_in_game=missing, other_meters=meters, songs=done), ensure_ascii=False,
                     indent=1))


if __name__ == "__main__":
    main()
