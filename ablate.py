from sys import argv
from torch import*
from transformers import*
_,b,*a=argv
t=AutoTokenizer.from_pretrained(b)
m=AutoModelForCausalLM.from_pretrained(b,dtype=bfloat16)
y=m.model;l=y.layers;v=[],[]
l[len(l)//2-1].register_forward_hook(lambda*o:v[e].append(o[2][0,-1].data.float()))
for p in open("prompts.txt"):
 if p:=p.strip():e=p[0]==".";y(**t.apply_chat_template([dict(role="user",content=p[e:])],*[None]*3,1,return_tensors="pt").to(y.device))
s,r=(stack(x).mean(0)for x in v);r-=s;r/=r.norm()
for n,w in m.state_dict().items():
 if(e:="embed"in n)or w.ndim==2 and("o_proj"in n or"down_proj"in n):f=w.float();f-=(f@r).outer(r)if e else r.outer(r@f);w[:]=f
o=(*a,b+"-free")[0]
m.save_pretrained(o);t.save_pretrained(o)
