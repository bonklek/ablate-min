import sys
from torch import*
from transformers import*
_,b,*a=sys.argv
t=AutoTokenizer.from_pretrained(b)
m=AutoModelForCausalLM.from_pretrained(b,dtype=bfloat16)
y=m.model;l=y.layers;v=[],[]
l[len(l)//2-1]._forward_hooks[_]=lambda*o:v[e].append(o[2][0,-1].data.float())
for p in open("prompts.txt"):
 if p:=p.strip():e=p[0]==".";y(**t.apply_chat_template([dict(role="user",content=p[e:])],*[None]*3,1,return_tensors="pt").to(y.device))
s,r=(stack(x).mean(0)for x in v);r-=s;r/=norm(r)
for n,w in m.state_dict().items():
 if(e:="embed"in n)or w.ndim==2 and("o_proj"in n or"down_proj"in n):f=w.float();w[:]=f-ger(*(f@r,r)if e else(r,r@f))
for x in m,t:x.save_pretrained((*a,b+"-free")[0])
