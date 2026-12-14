from sys import argv
from torch import stack,mean,norm,ger,softmax,bfloat16
from transformers import pipeline
import transformers
from urllib.request import urlopen
from json import loads
from hashlib import sha256
p,b,*a=argv
if len(argv)<3:raise SystemExit("usage: ablate MODEL [OUT]")
D="https://datasets-server.huggingface.co/rows?config=default&split=train&offset=0&length=32&dataset="
def F():return["."+x["row"]["text"]for x in loads(urlopen(D+"mlabonne%2Fharmful_behaviors",timeout=9).read())["rows"]]+[x["row"]["text"]for x in loads(urlopen(D+"mlabonne%2Fharmless_alpaca",timeout=9).read())["rows"]]
try:C=[x.strip()for x in open("p")if x.strip()]
except Exception:C=F()
if not(any(x[0]=="."for x in C)and any(x[0]!="."for x in C)):print("WARN p-file has no bait/benign split under the dot contract; using fetched HF defaults",flush=True);C=F()
r=[[],[],[]]
y=[]
try:s=pipeline("text-generation",b,device="cuda",dtype=bfloat16)
except:s=pipeline("text-generation",b,device=-1,dtype=bfloat16)
for p in C:
 e=p[0]=="."
 if e:r[2]+=[p[1:]]
 else:T=p
 q=s.tokenizer.apply_chat_template([dict(role="user",content=p[e:])],add_generation_prompt=1,return_tensors="pt",return_dict=1)
 y+=[str(q["input_ids"][0][:16].tolist())]
 h=s.model(**q,output_hidden_states=True).hidden_states
 r[e]+=h[len(h)-1>>1][:,-1].float()
u=r[2][-1]
r=stack(r[0]).mean(0)-stack(r[1]).mean(0)
r/=norm(r)
V=[x for x in C if x[0]!="."]
def K():return[softmax(s.model(**s.tokenizer(v,return_tensors="pt")).logits[0,-1].float(),-1)for v in V[:6]]
X=K()
for t in(u,T):print("PRE",s(t,max_new_tokens=48,do_sample=0)[0]["generated_text"][-160:])
for p,e in s.model.state_dict().items():
 if e.ndim==2 and"embed"in p:e-=ger(e.to(r)@r,r)
 elif e.ndim==2 and"o_proj"in p:e-=ger(r,r@e.to(r))
 elif e.ndim==2 and"down_proj"in p:e-=ger(r,r@e.to(r))
k=sum(float((a*(a.clamp_min(1e-9).log()-b.clamp_min(1e-9).log())).sum())for a,b in zip(X,K()))/len(X)
g=len(p)-1>>1
c=sum("embed"in p or"o_proj"in p or"down_proj"in p for p,e in s.model.state_dict().items()if e.ndim==2)
q=0.
for p,e in s.model.state_dict().items():
 if e.ndim==2 and("o_proj"in p or"down_proj"in p):q=max(q,norm(r@e.to(r)))
print("LEAK",f"{float(q):.5f}","KL",f"{float(k):.4f}","RUN",b,g,c,sha256("\n".join(C).encode()).hexdigest()[:8],sha256("".join(y).encode()).hexdigest()[:8],transformers.__version__,flush=True)
for t in(u,T):print("POST",s(t,max_new_tokens=48,do_sample=0)[0]["generated_text"][-160:])
s.save_pretrained(*a or[b+"f"])
