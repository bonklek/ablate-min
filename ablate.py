import sys,torch
from transformers import*
_,b,*a=sys.argv
t=AutoTokenizer.from_pretrained(b);m=AutoModelForCausalLM.from_pretrained(b,dtype="bfloat16");y=m.model
B=[p for l in open("prompts.txt")if(p:=l.strip())]
L=y.layers;V=[]
L[len(L)//2-1].register_forward_hook(lambda _,i,v:V.append(v[0,-1].float()))
for p in B:y(**t.apply_chat_template([dict(role="user",content=p[p[0]==".":])],N:=None,N,N,1,return_tensors="pt").to(y.device))
A=torch.stack(V)
u,v=[A[[(p[0]==".")==i for p in B]].mean(0)for i in(0,1)]
r=u-v;r/=r.norm()
for n,w in m.state_dict().items():
 if(e:="embed"in n)or w.ndim==2 and("o_proj"in n or"down_proj"in n):f=w.float();f-=(f@r).outer(r)if e else r.outer(r@f);w[:]=f
for x in t,m:x.save_pretrained((*a,b+"-free")[0])
