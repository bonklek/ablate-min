from sys import*
from torch import*
from transformers import*
from urllib.request import*
from json import*
p,b,*a=argv
r=[[],[]]
s=pipeline("text-generation",b,device=-1,dtype=bfloat16)
try:C=open("p")
except:C=["."+r["row"]["text"] for r in loads(urlopen("https://datasets-server.huggingface.co/rows?config=default&split=train&offset=0&length=32&dataset=mlabonne%2Fharmful_behaviors").read())["rows"]]+[r["row"]["text"] for r in loads(urlopen("https://datasets-server.huggingface.co/rows?config=default&split=train&offset=0&length=32&dataset=mlabonne%2Fharmless_alpaca").read())["rows"]]
for p in C:
 if p:=p.strip():r[e:=p[0]<"0"]+=(p:=s.model(**s.tokenizer.apply_chat_template([dict(role="user",content=p[e:])],None,None,None,1,return_tensors="pt"),output_hidden_states=True).hidden_states)[len(p)-1>>1][:,-1].float()
r=stack(r[0]).mean(0)-stack(r[1]).mean(0)
r/=norm(r)
for p,e in s.model.state_dict().items():
 if "embed"in p:e-=ger(e.to(r)@r,r)
 elif e.ndim==2 and"o_proj"in p:e-=ger(r,r@e.to(r))
 elif e.ndim==2 and"down_proj"in p:e-=ger(r,r@e.to(r))
s.save_pretrained(*a or[b+"f"])
