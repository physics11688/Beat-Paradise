"""Build the pop and neon UI previews from the current game: new CSS, new stage art, same game logic.

    python3 build.py GAME_DIR OUT_DIR
Writes OUT_DIR/pop.html and OUT_DIR/neon.html next to a copy of the game (audio shared)."""
import re, sys, shutil
from pathlib import Path

HERE = Path(__file__).parent
FONTS = {
    "pop": "family=Mochiy+Pop+One&family=Zen+Maru+Gothic:wght@500;700",
    "neon": "family=Chakra+Petch:wght@500;600;700&family=Zen+Kaku+Gothic+New:wght@400;700",
}

POP_SVG = '''<svg viewBox="-150 0 900 160" preserveAspectRatio="xMidYMid slice"><g id="rays" opacity=".55">''' + "".join(
    f'<path d="M300 175L{300 + 700 * __import__("math").cos(a / 18 * 3.1416 + 3.1416):.0f} {175 + 700 * __import__("math").sin(a / 18 * 3.1416 + 3.1416):.0f}L{300 + 700 * __import__("math").cos((a + .5) / 18 * 3.1416 + 3.1416):.0f} {175 + 700 * __import__("math").sin((a + .5) / 18 * 3.1416 + 3.1416):.0f}Z" fill="#fff"/>'
    for a in range(0, 18)) + '''</g><g id="stars"></g><g id="buildings"></g><path d="M-150 128H750V160H-150Z" fill="#2b1248"/><path d="M-150 128H750" stroke="#fff" stroke-width="4" stroke-dasharray="18 18"/><g id="band"></g></svg>'''

POP_SCENE = r'''function setupScene(){let s='',b='',d='';const conf=['#ffe347','#3fe0bd','#58c8ff','#fff','#2b1248'];
for(let i=0;i<50;i++){const x=(i*97+13)%900-150,y=(i*37+5)%92,c=conf[i%5],r=(i*41)%180;s+='<rect x="'+x+'" y="'+y+'" width="7" height="4" rx="1.5" fill="'+c+'" transform="rotate('+r+' '+x+' '+y+')"/>'}
b+='<path d="M120 112Q300 -10 480 112" fill="none" stroke="#2b1248" stroke-width="5"/>';
for(let i=0;i<19;i++){const t=i/18,x=120+360*t,y=112-4*122*t*(1-t)*.98;b+='<circle class="window" cx="'+x.toFixed(1)+'" cy="'+y.toFixed(1)+'" r="6" fill="#ffe347" stroke="#2b1248" stroke-width="2.5" opacity=".25"/>'}
const kids=[[205,'#58c8ff',26],[300,'#ff5f9e',34],[395,'#3fe0bd',26]];
for(const [x,c,r] of kids){const top=126-2*r;d+='<g transform="translate('+x+' 0)"><ellipse cy="130" rx="'+(r+6)+'" ry="5" fill="#2b1248" opacity=".35"/><g class="dancer">'+
'<path d="M-'+(r*.45)+' 124v6M'+(r*.45)+' 124v6" stroke="#2b1248" stroke-width="6" stroke-linecap="round"/>'+
'<circle cy="'+(126-r)+'" r="'+r+'" fill="'+c+'" stroke="#2b1248" stroke-width="3.5"/>'+
'<path d="M-'+r+' '+(126-r)+'q-12 -10 -10 -22M'+r+' '+(126-r)+'q12 -10 10 -22" stroke="#2b1248" stroke-width="4" fill="none" stroke-linecap="round"/>'+
'<circle cx="-'+(r*.36)+'" cy="'+(126-r*1.12)+'" r="'+(r*.24)+'" fill="#fff" stroke="#2b1248" stroke-width="2.5"/><circle cx="'+(r*.36)+'" cy="'+(126-r*1.12)+'" r="'+(r*.24)+'" fill="#fff" stroke="#2b1248" stroke-width="2.5"/>'+
'<circle cx="-'+(r*.31)+'" cy="'+(126-r*1.08)+'" r="'+(r*.11)+'" fill="#2b1248"/><circle cx="'+(r*.41)+'" cy="'+(126-r*1.08)+'" r="'+(r*.11)+'" fill="#2b1248"/>'+
'<path d="M-'+(r*.28)+' '+(126-r*.66)+'q'+(r*.28)+' '+(r*.36)+' '+(r*.56)+' 0" fill="#2b1248"/>'+
'<circle cx="-'+(r*.68)+'" cy="'+(126-r*.72)+'" r="'+(r*.14)+'" fill="#fff" opacity=".55"/><circle cx="'+(r*.68)+'" cy="'+(126-r*.72)+'" r="'+(r*.14)+'" fill="#fff" opacity=".55"/>'+
(r>30?'<path d="M-'+r+' '+(126-r)+'a'+r+' '+r+' 0 0 1 '+(2*r)+' 0" fill="none" stroke="#2b1248" stroke-width="5"/><rect x="-'+(r+7)+'" y="'+(118-r)+'" width="12" height="18" rx="5" fill="#ffe347" stroke="#2b1248" stroke-width="3"/><rect x="'+(r-5)+'" y="'+(118-r)+'" width="12" height="18" rx="5" fill="#ffe347" stroke="#2b1248" stroke-width="3"/>':'')+
'</g></g>'}
$('stars').innerHTML=s;$('buildings').innerHTML=b;$('band').innerHTML=d}'''

NEON_SVG = '''<svg viewBox="-150 0 900 160" preserveAspectRatio="xMidYMid slice"><defs><linearGradient id="nsky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#0c0420"/><stop offset="1" stop-color="#4a0f63"/></linearGradient><linearGradient id="nsun" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#ffd25a"/><stop offset="1" stop-color="#ff2a8a"/></linearGradient></defs><rect x="-150" width="900" height="112" fill="url(#nsky)"/><g id="stars"></g><circle cx="300" cy="104" r="58" fill="url(#nsun)"/><g fill="#2a0a45"><rect x="230" y="84" width="140" height="3"/><rect x="230" y="93" width="140" height="4"/><rect x="230" y="102" width="140" height="6"/></g><g id="buildings"></g><rect x="-150" y="112" width="900" height="48" fill="#0c0420"/><path d="M-150 112H750" stroke="#ff2a8a" stroke-width="2"/><g stroke="#1fe4ff" stroke-width="1" opacity=".55"><path d="M-150 117H750M-150 125H750M-150 136H750M-150 152H750"/>''' + "".join(
    f'<path d="M300 112L{300 + k * 70} 160"/>' for k in range(-13, 14)) + '''</g><g id="band"></g></svg>'''

NEON_SCENE = r'''function setupScene(){let s='',b='',d='';
for(let i=0;i<60;i++)s+='<circle cx="'+((i*131+17)%900-150)+'" cy="'+((i*29+4)%70)+'" r="'+(i%7?0.8:1.4)+'" fill="#fff" opacity="'+(i%3?.5:.9)+'"/>';
const sky=[[-150,36,50],[-110,30,66],[-76,40,44],[-30,26,60],[0,40,58],[44,28,40],[76,36,70],[116,30,48],[150,24,34],[420,26,40],[450,34,66],[488,30,46],[522,40,74],[566,34,52],[604,30,62],[640,40,46],[684,28,70],[716,34,50]];
for(const [x,w,h] of sky){b+='<rect x="'+x+'" y="'+(112-h)+'" width="'+w+'" height="'+h+'" fill="#150832" stroke="#3a1f6e"/>';for(let k=0;k<3;k++)b+='<rect class="window" x="'+(x+5+k*((w-12)/2))+'" y="'+(112-h+8+(k%2)*10)+'" width="'+(w>30?5:3)+'" height="3" fill="#1fe4ff" opacity=".25"/>'}
const eq=[[150,'#1fe4ff'],[300,'#ff2a8a'],[450,'#1fe4ff']];
for(const [x,c] of eq){let g='';for(let k=0;k<7;k++){const h=10+((k*37+x)%5)*7+(k===3?14:0);g+='<rect x="'+(k*9-31)+'" y="'+(140-h)+'" width="6" height="'+h+'" fill="'+c+'" opacity="'+(0.55+0.06*k%0.4)+'"/>'}
d+='<g transform="translate('+x+' 0)"><g class="dancer">'+g+'</g><path d="M-36 141H32" stroke="'+c+'" stroke-width="2"/></g>'}
d+='<path d="M262 160L272 140H328L338 160Z" fill="#150832" stroke="#ff2a8a"/><circle cx="288" cy="148" r="5" fill="none" stroke="#1fe4ff"/><circle cx="312" cy="148" r="5" fill="none" stroke="#1fe4ff"/>';
$('stars').innerHTML=s;$('buildings').innerHTML=b;$('band').innerHTML=d}'''


def build(src, name, svg, scene):
    s = src
    s = re.sub(r"<style>.*?</style>", "<style>" + (HERE / "base.css").read_text() + (HERE / f"{name}.css").read_text() + "</style>", s, count=1, flags=re.S)
    link = ('<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
            f'<link rel="stylesheet" href="https://fonts.googleapis.com/css2?{FONTS[name]}&display=swap">')
    s = s.replace("<style>", link + "<style>", 1)
    a = s.index('<div class="scene" id="scene">') + len('<div class="scene" id="scene">')
    b = s.index("</svg>", a) + len("</svg>")
    assert s[a:a + 4] == "<svg"
    s = s[:a] + svg + s[b:]
    i = s.index("function setupScene(){")
    j = s.index("$('band').innerHTML=d}", i) + len("$('band').innerHTML=d}")
    s = s[:i] + scene + s[j:]
    pick = ('<nav class="themePick" aria-label="デザイン案">'
            + "".join(f'<a href="./{f}.html"' + (' aria-current="page"' if f == name else "") + f'>{t}</a>'
                      for f, t in (("pop", "ポップ案"), ("neon", "ネオン案"), ("index", "今のデザイン")))
            + "</nav>")
    s = s.replace("</header>", pick + "</header>", 1)
    s = s.replace("<title>Beat Paradise</title>", f"<title>Beat Paradise {'ポップ案' if name == 'pop' else 'ネオン案'}</title>", 1)
    return s


def main():
    game, out = map(Path, sys.argv[1:3])
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(game, out)
    src = (game / "index.html").read_text(encoding="utf-8")
    (out / "pop.html").write_text(build(src, "pop", POP_SVG, POP_SCENE), encoding="utf-8")
    (out / "neon.html").write_text(build(src, "neon", NEON_SVG, NEON_SCENE), encoding="utf-8")


if __name__ == "__main__":
    main()
