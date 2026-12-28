"""Build a preview game where the catalog songs are replaced by their ACE Music remakes.

    python research/acemusic/assemble_preview.py OUTPUT BASE_DOCS DEST

OUTPUT is a checkout of the ace-remake-output branch (songs/NNN-title/). BASE_DOCS is a game
directory (index.html + audio/); it is copied to DEST and left as it was. Each remade song keeps
its catalog title, place, genre and icon, and takes the remake's tempo, bars and audio. Its three
charts are rebuilt from the melody onsets (the remake's full chart) with game_ace.level_charts:
quarter and eighth notes only, and no taps where the audio is quiet
(before the music starts or in a break). They are kept in the stage's `levels`, and a menu beside the genre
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
from game_ace import level_charts, audible_beats  # noqa: E402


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
        if title not in by_title or title not in tracks:
            missing.append(title)
            continue
        old = stages[by_title[title]]
        new = json.loads((folder / "stages.json").read_text(encoding="utf-8"))
        tr = json.loads((folder / "tracks.json").read_text(encoding="utf-8"))[0]
        charts = level_charts(onsets(new[2]), len(new[2]["bars"]), new[2]["bpm"],  # new[2]: the melody onsets
                              audible_beats(folder / tr["file"], new[2]["bpm"]))
        place = by_title[title] / len(stages)
        level = "easy" if place < 1 / 3 else "normal" if place < 2 / 3 else "hard"
        pick = dict(new[0], bars=charts[level])
        stage = dict(title=title, genre=old.get("genre", pick["genre"]), icon=old.get("icon", pick["icon"]),
                     desc=pick["desc"].rsplit(" · ", 1)[0], bpm=pick["bpm"], bars=pick["bars"],
                     levels=dict(auto=charts[level], **charts))
        stages[by_title[title]] = stage
        old_file = man["tracks"][tracks[title]]["file"]
        man["tracks"][tracks[title]] = dict(title=title, bpm=tr["bpm"], bars=tr["bars"], swing=.5, file=tr["file"],
                                            peak=tr["peak"], duration=tr["duration"])
        shutil.copyfile(folder / tr["file"], dest / "audio" / tr["file"])
        if not any(t["file"] == old_file for t in man["tracks"]):
            (dest / "audio" / old_file).unlink(missing_ok=True)
        done.append(dict(id=meta["song"]["id"], title=title, level=level, bars=tr["bars"], bpm=tr["bpm"],
                         old_per_bar=round(density(old), 2), new_per_bar=round(density(stage), 2)))
    html = html[:m.start(1)] + json.dumps(stages, ensure_ascii=False, separators=(",", ":")) + html[m.end(1):]
    html = linear_score(add_level_picker(html))
    html_path.write_text(html, encoding="utf-8")
    man_path.write_text(json.dumps(man, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(replaced=len(done), not_in_game=missing, songs=done), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
