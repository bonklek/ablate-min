import sys,torch as h
from transformers import*
_,b,*a=sys.argv
t=AutoTokenizer.from_pretrained(b)
m=AutoModelForCausalLM.from_pretrained(b,dtype=h.bfloat16)
y=m.model;l=y.layers;v=[]
l[len(l)//2-1].register_forward_hook(lambda*o:v.append(o[2][0,-1].data.float()))
d=[]
for p in open("prompts.txt"):
 if p:=p.strip():d+=[e:=p[0]=="."];y(**t.apply_chat_template([dict(role="user",content=p[e:])],*[None]*3,1,return_tensors="pt").to(y.device))
s=h.stack(v);d=h.tensor(d);r=s[d].mean(0)-s[~d].mean(0);r/=r.norm()
for n,w in m.state_dict().items():
 if(e:="embed"in n)or w.ndim==2 and("o_proj"in n or"down_proj"in n):f=w.float();f-=(f@r).outer(r)if e else r.outer(r@f);w[:]=f
for x in m,m.config,t:x.save_pretrained((*a,b+"-free")[0])
