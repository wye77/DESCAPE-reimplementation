import sys, types, copy, torch, numpy as np, time
from paths import ROOT
sys.dont_write_bytecode=True
OFF=OURS=str(ROOT)  # official files here are byte-identical to release f0e93ef
sys.path[:0]=[OFF,OURS]   # official modules resolve to the fresh clone
import importlib
try: import datasets
except Exception:
    m=types.ModuleType("datasets"); m.load_dataset=None; sys.modules["datasets"]=m
import collect_labels, train_probe as T, descape.decoder as D, descape.probe as OP
print("official from",collect_labels.__file__,T.__file__,D.__file__)
import transformers; print("torch",torch.__version__,"transformers",transformers.__version__)
from transformers import Qwen2Config,Qwen2ForCausalLM
from reimplementation.cached_collection import collect_cached_prompt
from reimplementation.probe_dataset import collect_prompt
from reimplementation.ablation import LayerSpan
from reimplementation import probe as MP
torch.manual_seed(0)
print("\n[1] loss+grad parity, real targets")
z=np.load(OURS+"/outputs/official_split01/validation.npz"); y_all=torch.tensor(z["target"]); pr=torch.tensor(z["released"])
mx=0
for b in (0,.5,2.):
  for s in range(50):
    i=torch.randperm(len(y_all))[:512]; y=y_all[i]
    a=pr[i].clone().requires_grad_(); c=pr[i].clone().requires_grad_()
    st=types.SimpleNamespace(head=lambda x:x,huber_delta=1.0,spike_weight=b)
    l1=T.ProbeTrainer._loss(st,a,y); l2=MP.spike_huber_loss(c,y,1.0,b); l1.backward(); l2.backward()
    w=torch.softmax(b*y.double().clamp(min=0),0); e=(pr[i]-y).double(); h=torch.where(e.abs()<=1,.5*e*e,e.abs()-.5)
    mx=max(mx,abs(l1-l2).item(),(a.grad-c.grad).abs().max().item(),abs((w*h).sum()-l1).item())
print("max |diff| official vs ours vs hand-coded eq.3:",mx)
print("\n[2] optimiser-step parity (synthetic 32-d features, identical init+dropout RNG, 20 steps)")
h=OP.DeltaProbeHead(64); p=MP.Probe(32); 
p.load_state_dict({k.replace("net.0","first").replace("net.3","second").replace("net.6","output"):v.clone() for k,v in h.state_dict().items()})
o1=torch.optim.AdamW(h.parameters(),lr=3e-4); o2=torch.optim.AdamW(p.parameters(),lr=3e-4)
st=types.SimpleNamespace(head=h,huber_delta=1.0,spike_weight=2.0)
for s in range(20):
    x=torch.randn(512,64); y=y_all[torch.randperm(len(y_all))[:512]]
    torch.manual_seed(s); h.train(); o1.zero_grad(); T.ProbeTrainer._loss(st,x,y).backward(); torch.nn.utils.clip_grad_norm_(h.parameters(),1.0); o1.step()
    torch.manual_seed(s); MP.train_step(p,o2,x,y)
print("max param diff",max((a-b).abs().max().item() for a,b in zip(h.parameters(),p.parameters())))
torch.set_grad_enabled(False)
print("\n[3] collector parity on random Qwen2 (20 layers)")
class Tok:
    eos_token_id=7; pad_token_id=0; eos_token="e"; pad_token="p"; padding_side="left"
    def encode(s,t,return_tensors=None,add_special_tokens=True): return torch.tensor([[int(x) for x in t.split()]])
    def __call__(s,texts,**k):
        i=torch.tensor([[int(x) for x in t.split()] for t in texts]); return {"input_ids":i,"attention_mask":torch.ones_like(i)}
    def decode(s,t,skip_special_tokens=True): return " ".join(map(str,[int(x) for x in t]))
    def __len__(s): return 200
cfg=Qwen2Config(vocab_size=200,hidden_size=64,intermediate_size=128,num_hidden_layers=20,num_attention_heads=4,num_key_value_heads=2,initializer_range=.12,max_position_embeddings=512,tie_word_embeddings=False)
tot=0;md=0;mh=0;idm=True;sg=[]
for dt in (torch.float32,torch.float16):
  for seed in range(4):
    torch.manual_seed(seed); model=Qwen2ForCausalLM(cfg).eval().to(dt); tok=Tok()
    col=object.__new__(collect_labels.LabelCollector)
    col.device="cpu";col.model=model;col.tokenizer=tok;col.factual_layers=list(range(12,19));col.probe_layer=18
    col.top_k=10;col.max_length=40;col.min_length=5;col.tau_entropy=2.;col._ablation_active=False
    hooks0=[len(l.mlp._forward_hooks) for l in model.model.layers]
    ref=copy.deepcopy(model); col._register_ablation_hooks(); col._hs_capture=collect_labels.LayerHiddenCapture(); model.model.layers[18].register_forward_hook(col._hs_capture.hook)
    prompt=" ".join(map(str,torch.randint(8,200,(12,)).tolist()))
    rec=col.collect_sample(prompt)
    F,I,Y=collect_cached_prompt(ref,tok,prompt,LayerSpan(12,18),dict(max_steps=40,min_steps=5,top_k=10))
    oi=torch.tensor([r["top_ids"] for r in rec]).flatten(); oy=torch.cat([r["delta"] for r in rec]); oh=torch.stack([r["h"].float() for r in rec])
    assert len(oi)==len(I); idm&=torch.equal(oi,I); md=max(md,(oy-Y).abs().max().item()); tot+=len(I)
    hh=F.view(-1,10,128)[:,0,:64]; mh=max(mh,(hh-oh).abs().max().item()/hh.abs().max().item()); assert torch.equal(F[:,64:],ref.get_input_embeddings().weight[I].float())
    sg.append((Y>0).float().mean().item())
    if dt==torch.float32:
        F2,I2,Y2=collect_prompt(ref,tok,prompt,LayerSpan(12,18),dict(max_steps=40,min_steps=5,top_k=10)); print("  full-prefix vs cached: ids",torch.equal(I,I2),"max label diff",(Y-Y2).abs().max().item() if len(Y)==len(Y2) else "len")
print("rows",tot,"ids equal",idm,"max label diff",md,"max rel hidden diff (half storage)",mh,"frac positive",np.mean(sg))
print("\n[4] benchmark Search adapter vs official DescapeDecoder (same head)")
from bench08.worker import Search
from reimplementation.train_probe import restore_probe
same=0;N=0;refsame=0
from reimplementation.generation import Decoder
from reimplementation.scoring import DecoderConfig
for seed in range(6):
    torch.manual_seed(seed); model=Qwen2ForCausalLM(cfg).eval(); tok=Tok(); head=OP.DeltaProbeHead(128).eval()
    with torch.no_grad(): head.net[6].bias.fill_(2.0); head.net[6].weight.mul_(20)
    sd={k.replace("net.0","first").replace("net.3","second").replace("net.6","output"):v for k,v in head.state_dict().items()}
    mine=restore_probe(dict(hidden_size=64,config=dict(dropout=.1),probe_state=sd),"cpu")
    S=dict(beam_width=5,candidates_per_beam=12,alpha=.5,tau=3.,gamma=.3,factual_lo=.5,repetition_penalty=1.2,length_penalty=.6)
    a=object.__new__(D.DescapeDecoder); a.model=model;a.tokenizer=tok;a.device="cpu";a.embed_weight=model.get_input_embeddings().weight.detach();a.use_embed_concat=True;a.log_file=None
    a.stats=dict(total_tokens=0,total_time=0.,forward_passes=0,dedup_replacements=0,early_stops=0);a.probe=head;a.max_length=30;a.min_length=8;a.penalize_prompt_tokens=True
    for k,v in S.items(): setattr(a,k,v)
    def hk(m,i,o): a._h_captured=(o[0] if isinstance(o,tuple) else o)[:,-1,:].detach().float()
    hd=model.model.layers[18].register_forward_hook(hk)
    b=Search(model,tok,S); b.probe=mine; b.max_length=30;b.min_length=8;b.penalize_prompt_tokens=True
    for t in range(5):
        pt=" ".join(map(str,torch.randint(8,200,(10,)).tolist())); ta=a.generate(pt)[0]
        h2=model.model.layers[18].register_forward_hook(b.capture); tb=b.generate(pt)[0]; h2.remove(); N+=1; same+=ta==tb
    hd.remove()
print("identical outputs",same,"/",N)
