NOTE = {"C":0,"C#":1,"Db":1,"D":2,"Eb":3,"E":4,"F":5,"F#":6,"G":7,"Ab":8,"A":9,"Bb":10,"B":11}
QUAL = {"":[0,4,7],"m":[0,3,7],"M7":[0,4,7,11],"m7":[0,3,7,10],"7":[0,4,7,10],"sus4":[0,5,7],"add9":[0,4,7,14]}
PROGS_UNUSED = {
 "oudou": "FM7 G7 Em7 Am7 FM7 G7 Am Am",                 # 王道進行 IV-V-iii-vi
 "komuro": "Am F G C Am F G G",                          # 小室進行 vi-IV-V-I
 "canon": "C G Am Em F C F G",                           # カノン進行
 "marunouchi": "FM7 E7 Am7 Gm7:C7 FM7 E7 Am7 Am7",       # 丸の内進行
}
def chord(sym):
    root = sym[:2] if len(sym) > 1 and sym[1] in "#b" else sym[:1]
    return NOTE[root], QUAL[sym[len(root):]]

