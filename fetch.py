from pathlib import Path
import urllib.request, hashlib

for line in open("results/hashes.txt"):
    digest, path = line.split()
    url = {
        "upload/qm7.mat": "https://www.quantum-machine.org/data/qm7.mat",
        "upload/dsgdb9nsd.xyz.tar.bz2": "https://ndownloader.figshare.com/files/3195389",
        "exclusion": "https://ndownloader.figshare.com/files/3195404",
    }[path]
    p = Path(path)
    p.parent.mkdir(exist_ok=True)
    if not p.exists():
        urllib.request.urlretrieve(url, p)
    if hashlib.sha256(p.read_bytes()).hexdigest() != digest:
        raise IOError("Different release: " + path)
