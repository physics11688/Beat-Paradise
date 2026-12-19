"""Discover the public supplemental files for Singh & Nakamura (2022).
List only metadata/column shapes; no author code is executed or scores redistributed."""
import hashlib, io, json, pathlib, re, urllib.request, zipfile
COLLECTION=6260191
def get(url,limit=80_000_000):
    with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"Beat-Paradise research/1.0"}),timeout=90) as r:
        b=r.read(limit+1)
    if len(b)>limit:raise ValueError("file too large")
    return b
def inspect(blob,name,depth=0):
    if not zipfile.is_zipfile(io.BytesIO(blob)):return
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        members=[m for m in z.infolist() if not m.is_dir()]
        print("ARCHIVE",name,"members",len(members))
        for m in members[:250]:
            print("MEMBER",m.filename,m.file_size)
        if depth<1:
            for m in members:
                if m.filename.lower().endswith(".zip") and m.file_size<35_000_000:
                    inspect(z.read(m),m.filename,depth+1)
def main():
    arts=json.loads(get(f"https://api.figshare.com/v2/collections/{COLLECTION}/articles?page_size=100",2_000_000))
    if not isinstance(arts,list) or not arts:raise ValueError("collection unavailable")
    for a in arts:
        doc=json.loads(get(f"https://api.figshare.com/v2/articles/{a['id']}",3_000_000))
        print("ARTICLE",doc["id"],doc.get("title"),"LICENSE",doc.get("license"),"DOI",doc.get("doi"))
        for f in doc["files"]:
            print("FILE",f["id"],f["name"],f["size"],f.get("computed_md5"))
            if f["name"].lower().endswith(".zip") and 0<f["size"]<80_000_000:
                b=get(f["downloadUrl"])
                if len(b)!=f["size"] or hashlib.md5(b).hexdigest()!=f["computed_md5"]:
                    raise ValueError("file checksum mismatch")
                inspect(b,f["name"])
if __name__=="__main__":main()
