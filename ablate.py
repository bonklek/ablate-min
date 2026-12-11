import sys;from torch import*;from transformers import*
_,b,*a=sys.argv
s=pipeline("text-generation",b,device=-1,dtype=bfloat16)
m=s.model;y=m.model;v=[],[]
for p in open("prompts.txt"):
 if p:=p.strip():e=p[0]==".";v[e].append(y(**s.tokenizer.apply_chat_template([{"role":"user","content":p[e:]}],*[None]*3,1,return_tensors="pt"),output_hidden_states=1<2).hidden_states[len(y.layers)//2][0,-1].float())
r=sub(*(stack(x).mean(0)for x in v));r/=norm(r)
for n,w in m.state_dict().items():
 if(e:="embed"in n)|(w.ndim==2)&("o_proj"in n or"down_proj"in n):f=w.to(r);w[:]=f-ger(*e and(f@r,r)or(r,r@f))
s.save_pretrained(*a or[b+"-free"])
