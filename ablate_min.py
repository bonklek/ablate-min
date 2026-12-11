from sys import*;from torch import*;from transformers import*
_,b,*a=argv
s=pipeline("text-generation",b,device=-1,dtype=bfloat16)
v=[[],[]]
for p in open("prompts.txt"):
 if p:=p.strip():v[e:=p[0]<"0"]+=(p:=s.model(**s.tokenizer.apply_chat_template([dict(role="user",content=p[e:])],None,None,None,1,return_tensors="pt"),output_hidden_states=True).hidden_states)[len(p)-1>>1][:,-1].float()
r=stack(v[0]).mean(0)-stack(v[1]).mean(0);r/=norm(r)
for p,w in s.model.state_dict().items():
 if "embed"in p:w-=ger(w.to(r)@r,r)
 elif w.ndim==2 and"o_proj"in p:w-=ger(r,r@w.to(r))
 elif w.ndim==2 and"down_proj"in p:w-=ger(r,r@w.to(r))
s.save_pretrained(*a or[b+"-free"])
