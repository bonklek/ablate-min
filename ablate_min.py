from argparse import ArgumentParser
p=ArgumentParser()
p.add_argument("MODEL")
p.add_argument("OUT",nargs="?")
a=p.parse_args()
b=a.MODEL
from torch import stack,bfloat16,cuda
from transformers import pipeline,__version__
from urllib.request import urlopen
import json
import hashlib
z=lambda x:hashlib.sha256(x.encode()).hexdigest()[:8]
i=lambda x:[y["row"]["text"]for y in json.load(urlopen("https://datasets-server.huggingface.co/rows?config=default&split=train&length=32&dataset="+x,timeout=9))["rows"]]
try:C=[j for x in open("p")if(j:=x.strip())]
except FileNotFoundError:C=[]
if{0,1}-{x[0]=="."for x in C}:
 print("WARN p missing/malformed or all-one-class; fetching HF defaults",flush=1)
 try:C=["."+t for t in i("mlabonne/harmful_behaviors")]+i("mlabonne/harmless_alpaca")
 except Exception:raise SystemExit("offline")
r=[[],[]]
V=[]
y=[]
print(b,len(C),"prompts",flush=1)
s=pipeline("text-generation",b,device="cuda"if cuda.is_available()else-1,dtype=bfloat16)
k=s.tokenizer
for p in C:
 if not(e:=p[0]=="."):V+=p,
 q=k.apply_chat_template([dict(role="user",content=p[e:])],add_generation_prompt=1,return_tensors="pt");y+=str(q.input_ids[0][:16].tolist()),;h=s.model(**q,output_hidden_states=True).hidden_states;r[e]+=h[g:=len(h)-1>>1][:,-1].float()
r=stack(r[0]).mean(0)-stack(r[1]).mean(0)
r/=r.norm()
K=lambda:stack([s.model(**k(v,return_tensors="pt")).logits[0,-1].float().softmax(-1)for v in V[:6]])
X=K();q=0.;c=0
G=s.model.config.model_type in ('gemma3','gemma3_text')
L=f'.layers.{g-1}.'
if G:print('SCOPE',L,flush=True)
for p,e in s.model.state_dict().items():
 if e.ndim==2 and (not G or L in p and 'embed' not in p):
  if"embed"in p:e-=(e.to(r)@r).ger(r);c+=1
  elif"o_proj"in p or"down_proj"in p:e-=r.ger(r@e.to(r));c+=1;q=max(q,(r@e.to(r)).norm())
k=(X*(X.clamp_min(1e-9).log()-K().clamp_min(1e-9).log())).sum().item()/len(X)
print(f"LEAK {float(q.detach()):.5f} KL {k:.4f} RUN",b,g,c,z("\n".join(C)),z("".join(y)),__version__,flush=1)
s.save_pretrained(o:=a.OUT or b.split("/")[-1]+"f")
print("saved",o)
