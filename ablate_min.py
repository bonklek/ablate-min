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
