# ablate.py -- the same edit, written for humans instead of bytes.
# This is the REFERENCE; the release artifact (ablate.py) is a 538 B zip
# archive (deflate-9) whose sole member, __main__.py, is exactly this
# source. `python ablate.py` runs the archive directly; `unzip ablate.py`
# reconstructs this text with any standard tool. The golden gate proves
# bit-identity of the bake. Semantics are identical; if you change one,
# change both, and re-run the golden test (tools/golden.py), which
# compares output-artifact sha256.
# Release-line drift notes (record 538 B, verified green -- this block is
# rewritten whole each round from the FILE, never patched):
#   613 -> 604: codec era. exec(zlib...) wrapper around this source.
#   604 -> 549: zipapp era. the file IS a zip: no wrapper code and no
#   text-encoding tax.
#   549 -> 538: repetition-first source. the member is now 621 B (8 bytes
#   LONGER than the old source) but far more compressible: the explicit
#   stack(v[0]).mean(0)-stack(v[1]).mean(0) and the shared .to(r) forms
#   give deflate longer repeats, and 'from sys import*' frees the sys.
#   prefix. Compressibility is the hill; terseness is not.
from sys import*;from torch import*;from transformers import*
_,b,*a=argv
s=pipeline("text-generation",b,device=-1,dtype=bfloat16)
m=s.model;v=[[],[]]
for p in open("prompts.txt"):
 if p:=p.strip():v[e:=p[0]<"0"]+=(h:=m(**s.tokenizer.apply_chat_template([{"role":"user","content":p[e:]}],*[None]*3,1,return_tensors="pt"),output_hidden_states=1<2).hidden_states)[len(h)-1>>1][:,-1].float()
r=stack(v[0]).mean(0)-stack(v[1]).mean(0);r/=norm(r)
for p,w in m.state_dict().items():
 if(e:="embed"in p)|(w.ndim==2)&("o_proj"in p or"down_proj"in p):w-=ger(*e and(w.to(r)@r,r)or(r,r@w.to(r)))
s.save_pretrained(*a or[b+"-free"])
