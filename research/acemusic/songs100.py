"""Write research/acemusic/songs100.json: what ACE Music is asked for, one entry per catalog song.

    python research/acemusic/songs100.py

Each of the 100 catalog tracks (tools/audio-score.json) keeps its title, tempo, genre and icon
from docs/index.html. The prompt describes a new instrumental in that genre with a clear lead
melody (the charts follow the lead) and asks for about 42 bars, a whole song with its ending
after ACE's own intro. Keys rotate so the catalog does not sit in one key.
"""
import json, re, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

GENRE = {
    # genre: (Japanese label, description, lead instruments to rotate)
    "pop": ("ポップ", "bright, catchy instrumental J-pop with piano, electric bass and pop drums",
            ["flute", "clarinet", "violin", "oboe", "alto saxophone", "glockenspiel"]),
    "rock": ("ロック", "driving instrumental J-rock with crunchy rhythm guitars, electric bass and powerful drums",
             ["lead electric guitar", "lead synthesizer", "electric guitar"]),
    "funk": ("ファンク", "tight funk instrumental with slap bass, clavinet, wah guitar and a punchy groove",
             ["brass section", "alto saxophone"]),
    "latin": ("ラテン", "festive Latin instrumental with congas, timbales, piano montuno and bass in a 3+3+2 feel",
              ["trumpet", "flute", "marimba"]),
    "electro": ("エレクトロ", "energetic electro-pop instrumental with sidechained pads, arpeggios and four-on-the-floor drums",
                ["bright synth lead", "pluck synth", "vocoder-free saw lead"]),
    "march": ("マーチ", "festive brass band march with snare drum, bass drum, tuba and cymbals",
              ["trumpets", "piccolo and clarinets", "horns"]),
    "ballad": ("バラード", "gentle, emotional instrumental ballad with piano, warm strings and soft drums",
               ["violin", "flute", "cello", "piano", "oboe", "acoustic guitar"]),
    "chiptune": ("チップチューン", "upbeat 8-bit chiptune video game music with arpeggios and noise drums",
                 ["square-wave lead", "pulse-wave lead", "triangle and square lead"]),
    "hiphop": ("ヒップホップ", "laid-back instrumental hip-hop with boom-bap drums, Rhodes and deep bass",
               ["flute", "muted trumpet"]),
    "bossa": ("ボサノバ", "relaxed bossa nova with nylon-string guitar, soft percussion and upright bass",
              ["flute", "vibraphone", "tenor saxophone"]),
    "samba": ("サンバ", "lively samba with surdo, tamborim, cavaquinho and a bright carnival feel",
              ["trumpet", "flute", "brass section"]),
    "citypop": ("シティポップ", "1980s Japanese city pop instrumental with electric piano, slap bass and crisp drums",
                ["alto saxophone", "synth brass", "electric guitar"]),
    "ska": ("スカ", "upbeat ska with offbeat guitar skank, organ, walking bass and fast drums",
            ["horn section", "trumpet", "trombone"]),
    "jazz": ("ジャズ", "swinging small-combo jazz with piano comping, upright bass and ride cymbal",
             ["tenor saxophone", "trumpet"]),
    "fusion": ("フュージョン", "Japanese jazz fusion instrumental with active bass, tight drums and keyboards",
               ["lead synthesizer and electric guitar in unison", "electric guitar"]),
    "bigband": ("ビッグバンド", "big band swing with saxophone section, walking bass and swing drums",
                ["trumpet section", "clarinet"]),
    "orchestra": ("オーケストラ", "cinematic orchestral piece with strings, timpani and a heroic build",
                  ["french horns", "violins"]),
    "celtic": ("ケルト", "lively Celtic folk tune with bodhran, acoustic guitar and bouzouki",
               ["fiddle", "tin whistle"]),
    "reggae": ("レゲエ", "easy-going reggae with offbeat guitar, organ bubble and one-drop drums",
               ["melodica", "trumpet"]),
}
# The three opening songs have no genre in the catalog.
OPENING = {"First Steps": "pop", "Offbeat Avenue": "reggae", "Midnight Groove": "funk"}
MAJOR = ["C major", "G major", "D major", "F major", "A major", "B-flat major", "E major", "E-flat major"]
MINOR = ["A minor", "E minor", "D minor", "B minor", "C minor", "G minor", "F-sharp minor"]
MINOR_GENRES = {"rock", "electro", "orchestra", "celtic", "fusion", "latin"}
BARS = 42  # a whole song: a second chorus and an ending fit (was 34)
# Fewer ballads and bossa novas, no Celtic: these catalog places get new pop, city pop and funk
# songs (id: title, genre, bpm). The places keep their order in the catalog.
REPLACE = {
    23: ("Harbor Lights", "citypop", 108), 51: ("Strut Machine", "funk", 112), 71: ("Spark Parade", "pop", 128),
    78: ("Slick Strut", "funk", 108), 80: ("Night Cruise", "citypop", 112), 81: ("Starlight Jump", "pop", 132),
    82: ("Funky Signal", "funk", 114), 84: ("Sunset Highway", "citypop", 110), 85: ("Pop Rocket", "pop", 136),
    87: ("Bass Parade", "funk", 118), 88: ("Glass City", "citypop", 104), 89: ("Sparkle Line", "pop", 140),
    # ACE plays jazz straight (the charts swung, so they never started) and its big band and
    # orchestra sounded odd: these places get straight-beat genres it plays well.
    35: ("Blue Horizon", "fusion", 124), 38: ("Rooftop Cypher", "hiphop", 94), 40: ("Sunny Skank", "ska", 144),
    44: ("Lazy Lagoon", "reggae", 86), 68: ("Fiesta Road", "latin", 120), 74: ("Crystal Drive", "fusion", 132),
}
ICON = {"pop": "☀️", "citypop": "🌃", "funk": "🪩", "fusion": "🎸", "hiphop": "🎧", "ska": "⚡", "reggae": "🌴",
        "latin": "🌴"}
# Each new song gets its own style, so songs of one genre do not sound alike.
STYLE = {
    23: "mellow 1980s Japanese city pop with Rhodes electric piano, chorus-drenched guitar and slap bass",
    51: "P-funk groove with a fat synth bass, wah clavinet and a laid-back swaggering beat",
    71: "power pop with bright jangly electric guitars, handclaps and a driving straight beat",
    78: "1970s horn funk with tight brass stabs, clavinet, chicken-scratch guitar and a syncopated drum break",
    80: "night-drive city pop with analog synth brass, gated-reverb drums and a smooth bassline",
    81: "dreamy synth-pop with shimmering pads, a bouncing synth bass and electronic drums",
    82: "disco funk with string stabs, octave-jumping bass and four-on-the-floor hi-hats",
    84: "West Coast AOR city pop with crisp guitar cutting, lush strings and a breezy groove",
    85: "retro Motown-style pop with tambourine, horn stabs, piano and a walking bass",
    87: "slap-bass funk rock with distorted rhythm guitar, organ and hard-hitting drums",
    88: "jazzy city pop with rich seventh chords, fretless bass and brushed drums",
    35: "bright Japanese jazz fusion with a catchy unison synth-and-guitar melody, slap bass, electric piano and tight straight-eighth drums",
    38: "head-nodding instrumental hip-hop with crisp boom-bap drums, warm Rhodes chords, vinyl crackle and a deep bass",
    40: "bouncy two-tone ska with a brisk offbeat guitar skank, Hammond organ, punchy horns and fast straight drums",
    44: "sunny roots reggae with one-drop drums, an offbeat guitar skank, organ bubble and a round melodic bassline",
    68: "salsa-flavoured Latin dance with piano montuno, congas, timbales, a brass section and a driving tumbao bass",
    74: "upbeat 1980s Japanese fusion with a soaring lead guitar, synth brass, busy electric bass and crisp straight drums",
    89: "sparkling idol pop with glockenspiel, fast synth arpeggios, a four-on-the-floor kick and a big brass hit",
}


CATALOG = "753e3910"  # the last game with the original catalog; docs/ now holds the remakes


# 50 more songs (ids 101-150), each with its own style so they do not sound alike.
EXTRA = [
    ("Paper Planes", "pop", 112, "breezy acoustic pop with ukulele strums, handclaps, piano and a bouncy bass"),
    ("Volt Runner", "electro", 128, "punchy electro house with a gritty saw bass, plucky arpeggios and a sidechained pad"),
    ("Brick Lane Groove", "funk", 104, "greasy New Orleans funk with a second-line snare, Hammond organ and tight horns"),
    ("Red Signal", "rock", 156, "fast punk-pop rock with palm-muted power chords, driving eighth-note bass and crashing drums"),
    ("Coin Rush", "chiptune", 150, "hyperactive 8-bit platformer music with rapid square arpeggios and a bouncing triangle bass"),
    ("Neon Lagoon", "citypop", 100, "late-night city pop with a glassy DX7 electric piano, fretless bass and a shuffling hi-hat"),
    ("Mambo Street", "latin", 132, "brassy mambo with a punchy horn section, timbales fills, congas and a syncopated piano"),
    ("Checker Dance", "ska", 160, "fast third-wave ska with an upstroke guitar skank, ripping trombone riffs and a busy walking bass"),
    ("Sunday Dub", "reggae", 76, "dubby roots reggae with a deep bass, rimshot one-drop, organ skank and echoing melodica"),
    ("Midnight Tape", "hiphop", 88, "dusty lo-fi hip-hop with swung boom-bap drums, a jazzy piano loop and warm sub bass"),
    ("Prism Road", "fusion", 118, "sparkling J-fusion with a bright synth lead, popping slap bass and fast tom fills"),
    ("Copacabana Run", "samba", 104, "high-energy samba batucada with surdos, agogo bells, cuica and a cavaquinho groove"),
    ("Rio Window", "bossa", 128, "light bossa nova with brushed drums, nylon guitar comping and a soft electric piano"),
    ("Flag Parade", "march", 116, "cheerful school brass band march with glockenspiel, snare rolls and a tuba bass line"),
    ("Last Letter", "ballad", 72, "tender piano ballad with string quartet swells and a gentle brush-kit groove"),
    ("Jelly Bounce", "pop", 124, "bubbly kawaii pop with toy piano, squeaky synths, claps and a bouncing four-on-the-floor"),
    ("Hyper Drive", "electro", 140, "driving electro-trance with rolling bass, supersaw chords and a pounding kick"),
    ("Pocket Change", "funk", 96, "minimal funk with a dry clavinet, rubbery bass guitar and crisp ghost-note drums"),
    ("Iron Wings", "rock", 132, "anthemic hard rock with chugging guitars, a pumping bass and big tom grooves"),
    ("Pixel Forest", "chiptune", 118, "mellow adventure chiptune with pulse-wave harmonies, a walking triangle bass and soft noise drums"),
    ("Sky Lounge", "citypop", 112, "sunny 1980s city pop with bright guitar cutting, synth brass stabs and a groovy bass"),
    ("Cumbia Lights", "latin", 96, "swaying cumbia with guiro, accordion riffs, congas and a two-step bass"),
    ("Rude Boy Run", "ska", 140, "classic two-tone ska with a choppy organ, offbeat guitar and punchy brass hits"),
    ("Coconut Radio", "reggae", 92, "upbeat lovers rock reggae with a bubbling organ, steppers kick and a sweet guitar melody"),
    ("Block Party", "hiphop", 96, "funky old-school hip-hop with breakbeat drums, record scratches and a horn sample riff"),
    ("Starlight Fusion", "fusion", 136, "energetic fusion with odd accents, a soaring guitar lead, synth stabs and busy bass"),
    ("Carnival Spark", "samba", 112, "festive samba-reggae with heavy surdos, timbal hits and a bright brass melody"),
    ("Cafe Ipanema", "bossa", 120, "lounge bossa nova with flute, soft shaker, rim clicks and a warm upright bass"),
    ("Victory Lap", "march", 124, "heroic sports-fanfare march with trumpets, snare cadence and bass drum hits on every beat"),
    ("Snow Window", "ballad", 80, "wintry ballad with music box, piano, warm pads and a slow steady kick"),
    ("Lemon Soda", "pop", 132, "fizzy summer pop with bright guitars, a punchy bass and snappy drums with handclaps"),
    ("Laser Bloom", "electro", 122, "funky electro-pop with a talkbox-free synth bass, filtered disco chords and crisp claps"),
    ("Strut Avenue", "funk", 110, "big band-free disco funk with octave bass, chicken-scratch guitar and string stabs"),
    ("Thunder Road", "rock", 148, "galloping hard rock with twin guitar harmonies, driving bass and a double-time feel"),
    ("Boss Rush", "chiptune", 164, "intense 8-bit boss battle music with fast arpeggios, pounding noise drums and a minor-key lead"),
    ("Harbor Drive", "citypop", 104, "mellow seaside city pop with chorus guitar, Rhodes, soft synth strings and a laid-back groove"),
    ("Salsa Fuego", "latin", 180, "fiery salsa dura with a trombone section, piano montuno, cowbell and fast congas"),
    ("Skank Express", "ska", 152, "rocksteady-tinged fast ska with a bouncing bass, horn unisons and snappy rimshots"),
    ("Island Steps", "reggae", 84, "dancehall-flavoured reggae with a steppers beat, synth bass and a bright melodic lead"),
    ("Rooftop Rhymes", "hiphop", 92, "bouncy jazz-rap instrumental with snappy drums, an upright bass line and vibraphone chords"),
    ("Circuit Fusion", "fusion", 126, "techno-flavoured fusion with tight sequenced synths, slap bass and precise drums"),
    ("Samba Sunrise", "samba", 96, "gentle samba with cavaquinho, pandeiro, soft surdo and an acoustic guitar melody"),
    ("Blue Hammock", "bossa", 132, "upbeat bossa nova with a muted trumpet feel, nylon guitar and light percussion"),
    ("Drum Corps", "march", 120, "precise drum corps march with layered snares, tenor drums and a bright brass melody"),
    ("Paper Moon", "ballad", 68, "dreamy acoustic ballad with fingerpicked guitar, cello and soft brushes"),
    ("Rocket Pop", "pop", 144, "high-energy idol pop with sparkling synths, a fast bouncing bass and stadium drums"),
    ("Night Arcade", "electro", 132, "retro synthwave with gated drums, arpeggiated bass and a bright analog lead"),
    ("Groove Garage", "funk", 116, "garage funk with a fuzzy bass, wah guitar, Wurlitzer and a heavy backbeat"),
    ("Mountain Echo", "rock", 120, "upbeat folk rock with strummed acoustic and electric guitars, banjo and a steady stomp beat"),
    ("Final Stage", "chiptune", 172, "triumphant 8-bit finale with fast triplet-free arpeggios, a heroic square lead and driving noise drums"),
    ("Morning Toast", "pop", 118, "cheerful piano pop with bright acoustic guitar, glockenspiel and a bouncing bass"),
    ("Dub Harbor", "reggae", 76, "deep roots reggae with a one-drop beat, echoing skank guitar, melodica and a round bass"),
    ("Corner Cipher", "hiphop", 90, "boom-bap hip hop instrumental with a dusty drum break, jazzy Rhodes chords and a warm upright bass"),
    ("Velvet Bossa", "bossa", 128, "gentle bossa nova with nylon guitar, brushed snare, soft flute and a walking bass"),
    ("Silver Rain", "ballad", 72, "tender piano ballad with soft strings, warm cello and a gentle steady pulse"),
    ("Street Samba", "samba", 100, "lively samba with surdo, tamborim, cavaquinho and a festive brass section"),
    ("Two Tone Town", "ska", 150, "upbeat two-tone ska with offbeat guitar chops, a walking bass, organ stabs and bright trumpets"),
    ("Orbit Fusion", "fusion", 120, "bright jazz-rock fusion with a slap bass, clean chorus guitar, synth brass and tight drums"),
    ("Tango Spark", "latin", 112, "modern latin pop with congas, timbales, a montuno piano and a punchy horn section"),
    ("Moonlit Avenue", "citypop", 104, "smooth city pop with electric piano, slap bass, clean funky guitar and a warm synth pad"),
    ("Digital Bloom", "electro", 124, "melodic future house with a bouncy bass, plucked chords and a shimmering lead synth"),
    ("Quest Theme", "chiptune", 140, "adventurous 8-bit overworld theme with a bold square lead, triangle bass and noise drums"),
    ("Highway Flame", "rock", 140, "driving hard rock with crunchy guitar riffs, a pumping bass and big open drums"),
    ("Funk Factory", "funk", 108, "tight seventies funk with clavinet, slap bass, a horn section and a crisp backbeat"),
    ("Royal Parade", "march", 112, "proud concert march with snare drum, brass fanfares, piccolo and a steady bass drum"),
    ("Island Breeze", "reggae", 84, "sunny lovers rock reggae with a gentle skank, warm bass, organ bubble and soft percussion"),
    ("Night Bus Beats", "hiphop", 86, "lo-fi hip hop instrumental with a laid-back drum loop, mellow piano and vinyl warmth"),
    ("Sunday Bossa", "bossa", 120, "relaxed bossa nova with soft guitar, light shaker, vibraphone and a gentle bass"),
    ("Paper Lanterns", "ballad", 68, "warm acoustic ballad with fingerpicked guitar, soft piano and a slow steady heartbeat drum"),
    ("Carnival Drums", "samba", 104, "high-energy samba batucada with surdos, snare, agogo bells and a bright whistle lead"),
    ("Pocket Skank", "ska", 136, "jaunty ska with a bouncy upright bass, offbeat piano, trombone melody and a shuffling ride"),
    ("Neon Fusion", "fusion", 128, "electric fusion with a synth lead, fretless bass, crisp drums and bright keyboard comping"),
    ("Salsa Moon", "latin", 96, "smooth salsa with piano montuno, congas, bongos, a clave and a warm trombone lead"),
    ("Shibuya Night", "citypop", 112, "glossy eighties city pop with funky guitar, slap bass, sax hook and gated drums"),
    ("Pulse Garden", "electro", 120, "uplifting electro pop with a four-on-the-floor kick, arpeggios and a soaring synth lead"),
    ("Dungeon Dash", "chiptune", 160, "tense fast 8-bit dungeon music with pulse-wave arpeggios, a driving triangle bass and noise snare"),
    ("Garage Anthem", "rock", 132, "energetic garage rock with fuzzy guitars, a stomping beat and a catchy guitar lead"),
    ("Sunrise Pop", "pop", 124, "bright synth pop with handclaps, a bouncy bass and a sparkling lead melody"),
    ("Brass Avenue", "march", 120, "joyful marching band tune with snare cadence, trumpets, trombones and a tuba bass"),
    ("Roots Station", "reggae", 80, "classic roots reggae with a steady one-drop, organ skank, horn melody and a deep bass"),
    ("Skyline Flow", "hiphop", 94, "smooth hip hop instrumental with crisp drums, soulful keys and a melodic bass line"),
    ("Coastal Bossa", "bossa", 132, "breezy bossa nova with guitar, light percussion, a soft piano melody and upright bass"),
    ("Last Snow", "ballad", 76, "gentle winter ballad with piano, music box, soft strings and a steady soft beat"),
    ("Samba Express", "samba", 108, "fast samba with cavaquinho, pandeiro, surdo and a cheerful flute melody"),
    ("Checker Ska", "ska", 144, "energetic ska with fast offbeat guitar, organ, saxophone hook and a driving drum beat"),
    ("Lightwave", "fusion", 116, "smooth fusion with a clean guitar lead, electric piano, groovy bass and tight drums"),
    ("Cumbia Sun", "latin", 92, "sunny cumbia with accordion, guiro, congas and a bouncing bass"),
    ("Marina Drive", "citypop", 108, "breezy city pop with electric piano, funky guitar, slap bass and a bright synth lead"),
    ("Starfield", "electro", 130, "energetic trance-pop with a rolling bass, plucky arpeggios and a soaring lead synth"),
    ("Pixel Hero", "chiptune", 148, "heroic 8-bit theme with a strong square lead, harmony arpeggios and punchy noise drums"),
    ("Thunder Gate", "rock", 148, "powerful arena rock with big guitar riffs, a driving bass and pounding drums"),
    ("Bubble Pop", "pop", 128, "playful bubblegum pop with synth bells, handclaps and a bouncy bass"),
    ("Funky Cruise", "funk", 112, "smooth disco funk with a groovy bass, strings, rhythm guitar and a four-on-the-floor beat"),
    ("Drum Major", "march", 116, "lively military march with snare rolls, bugles, cymbals and a strong bass drum"),
    ("Firefly Night", "pop", 100, "dreamy pop with soft synths, gentle guitar, a steady beat and a sweet melody"),
    ("Backbeat Alley", "funk", 100, "gritty street funk with a heavy drum groove, wah guitar, organ and punchy horns"),
    ("Circuit Breaker", "electro", 136, "high-energy electro with a gritty bass, chopped synths and a bright lead"),
    ("Summit Rock", "rock", 128, "upbeat anthem rock with chiming guitars, a steady driving beat and a strong melody"),
    ("Grand Finale", "march", 124, "triumphant festival march with full brass, snare, cymbals and a soaring trumpet melody"),
    ("Encore", "pop", 130, "euphoric pop finale with big drums, bright synths, piano chords and a joyful lead"),
]
EXTRA_ICON = {"pop": "☀️", "electro": "🤖", "funk": "🪩", "rock": "⚡", "chiptune": "👾", "citypop": "🌃", "latin": "🌴",
              "ska": "⚡", "reggae": "🌴", "hiphop": "🎧", "fusion": "🎸", "samba": "🌴", "bossa": "☀️", "march": "🎺",
              "ballad": "🌙"}


def stages():
    html = subprocess.run(["git", "-C", str(ROOT), "show", f"{CATALOG}:docs/index.html"],
                          capture_output=True, text=True, check=True).stdout
    return {s["title"]: s for s in json.loads(re.search(r"^const stages=(.*);$", html, re.M)[1])}


def main():
    tracks = json.loads((ROOT / "tools/audio-score.json").read_text(encoding="utf-8"))["tracks"]
    st = stages()
    used, songs = {}, []
    for i, t in enumerate(tracks):
        s = st[t["title"]]
        genre = s.get("genre") or OPENING[t["title"]]
        label, desc, leads = GENRE[genre]
        n = used[genre] = used.get(genre, -1) + 1
        lead = leads[n % len(leads)]
        minor = genre in MINOR_GENRES and n % 2 == 1 or genre == "ballad" and n % 3 == 2
        key = (MINOR if minor else MAJOR)[(i * 3) % (len(MINOR) if minor else len(MAJOR))]
        bpm = t["bpm"]
        seconds = round(BARS * 4 * 60 / bpm + 2)
        caption = (f"{desc[0].upper()}{desc[1:]}, at {bpm} BPM in {key}, 4/4. "
                   f"A clear, memorable {lead} plays the main melody all the way through, "
                   f"with an intro, a verse, a pre-chorus and a big chorus. Instrumental, no vocals.")
        songs.append(dict(id=i + 1, title=t["title"], genre=genre, label=label, icon=s.get("icon", "🎵"),
                          bpm=bpm, key=key, lead=lead, seconds=seconds, caption=caption))
    for song in songs:  # after the loop, so the other songs keep their keys and leads
        if song["id"] not in REPLACE:
            continue
        title, genre, bpm = REPLACE[song["id"]]
        label, desc, leads = GENRE[genre]
        n = used[genre] = used[genre] + 1
        lead = leads[n % len(leads)]
        key = MAJOR[(song["id"] * 5) % len(MAJOR)]
        seconds = round(BARS * 4 * 60 / bpm + 2)
        desc = STYLE.get(song["id"], desc)
        caption = (f"{desc[0].upper()}{desc[1:]}, at {bpm} BPM in {key}, 4/4. "
                   f"A clear, memorable {lead} plays the main melody all the way through, "
                   f"with an intro, a verse, a pre-chorus and a big chorus. Instrumental, no vocals.")
        song.update(title=title, was=song["title"], genre=genre, label=label, icon=ICON.get(genre, song["icon"]),
                    bpm=bpm, key=key, lead=lead, seconds=seconds, caption=caption)
    for j, (title, genre, bpm, desc) in enumerate(EXTRA):
        i = 100 + j
        label, _, leads = GENRE[genre]
        n = used[genre] = used.get(genre, -1) + 1
        lead = leads[n % len(leads)]
        minor = genre in MINOR_GENRES and n % 2 == 1 or genre in ("ballad", "chiptune") and n % 3 == 2
        key = (MINOR if minor else MAJOR)[(i * 3) % (len(MINOR) if minor else len(MAJOR))]
        seconds = round(BARS * 4 * 60 / bpm + 2)
        caption = (f"{desc[0].upper()}{desc[1:]}, at {bpm} BPM in {key}, 4/4. "
                   f"A clear, memorable {lead} plays the main melody all the way through, "
                   f"with an intro, a verse, a pre-chorus and a big chorus. Instrumental, no vocals.")
        songs.append(dict(id=i + 1, title=title, genre=genre, label=label, icon=EXTRA_ICON[genre], bpm=bpm, key=key,
                          lead=lead, seconds=seconds, caption=caption))
    out = Path(__file__).with_name("songs100.json")
    out.write_text(json.dumps(songs, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(len(songs), "songs ->", out)


if __name__ == "__main__":
    main()
