import glob as _glob, os, pathlib, json
import numpy as np, pandas as pd
W=str(pathlib.Path(__file__).resolve().parents[1]); FIG=W+'/figs'; OUT=W+'/qo2_results'; pathlib.Path(FIG).mkdir(exist_ok=True)
SETC={'dev':'#7A7A7A','t8':'#2E86AB','t9':'#1B4F72','q7':'#E07A1F','old8':'#9BB7C9'}
SETL={'dev':'QM9 ≤7 (train)','t8':'QM9-8','t9':'QM9-9','q7':'QM7','old8':'Legacy-8'}
MODC={'two_build':'#9A9A9A','legacy78':'#5B6770','omni44':'#2E86AB','qo2d':'#7FB3D5','qo2':'#C0392B'}
MODL={'two_build':'Two builds','legacy78':'Legacy-78','omni44':'Omni-44','qo2d':'QO2-D','qo2':'QO2'}
MODM={'two_build':'s','legacy78':'D','omni44':'^','qo2d':'v','qo2':'o'}
TERMS=['𝓑(U)','J','𝓑(U)·H','J·H','𝓑(U)·C','J·C','𝓑(U)·N','J·N','𝓑(U)·O','J·O','𝓑(U)·F','J·F',
 '𝓑 sym(VJ)','O sym(VJ)','𝓑(J²)','O(J²)','𝓑 sym(V𝓑U)','O sym(V𝓑U)','𝓑(U²)','O(U²)','ρ-weighted 𝓑(U)','ρ-weighted J',
 'VJV','sym(V²J)','J³','sym(V²𝓑U)','C₂(V)','C₃(V)','C₄(V)','C₂(J)','C₃(J)','C₄(J)','C₂(w⊙V)','C₃(w⊙V)','C₄(w⊙V)',
 '𝓑(V³)','𝓑(J³)','𝓑(L³)','O sym(VL)','O sym(JL)','sym(VJL)','w⊙U','(1−w)⊙U','sym(VLV)']
def term_group(k):
    if k<26: return 'inherited'
    if k<35: return 'return partitions'
    if k in (41,42): return 'distance split'
    return 'density-coupled'
GROUPC={'inherited':'#5B6770','return partitions':'#2E86AB','density-coupled':'#6C4AB6','distance split':'#E07A1F'}