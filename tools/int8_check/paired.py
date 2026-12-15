"""Paired inference diagnostic on the frozen base model. No optimizer or on-disk feature cache."""
from probe import *
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5Model,Qwen3_5TextRotaryEmbedding
from transformers import Qwen3_5Config,AutoTokenizer
from safetensors import safe_open
base=v.DEST
weights=json.loads((base/'model.safetensors.index.json').read_text())['weight_map']
def get(key):
    with safe_open(base/weights[key],framework='pt') as f:return f.get_tensor(key)
@torch.inference_mode()
def run():
    check()
    torch.cuda.set_per_process_memory_fraction(.55)
    config=Qwen3_5Config.from_pretrained(base,local_files_only=True)
    config.text_config._attn_implementation='sdpa'
    with torch.device('meta'): model=Qwen3_5Model(config)
    model.eval()
    m=model.language_model
    rope=Qwen3_5TextRotaryEmbedding(config=config.text_config).cuda()
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True)
    proc=v.Qwen3VLVideoProcessor.from_pretrained(base,local_files_only=True)
    tower=v.load_vision()
    emb=get('model.language_model.embed_tokens.weight')
    batches=[];groups=[0,32,64,128,4096]
    for ds,items in samples():
        if items[0][0]!='sentences': break
        for item in items:
            check()
            dec=v.decode(item)
            x,grid=v.encode(tower,proc,[dec])
            x=x.cuda()
            prompt='Translate the following ASL video into English.\n'
            for a,b in zip(dec[2][::2],dec[2][1::2]):
                prompt+=f'<{(a+b)/2:.1f} seconds><|vision_start|>'+'<|video_pad|>'*49+'<|vision_end|>'
            prompt+='\nEnglish translation:'
            target=tok.encode(' '+item[1]['text'],add_special_tokens=False)
            ids=torch.tensor([tok.encode(prompt,add_special_tokens=False)+target[:-1]])
            mask=ids==config.video_token_id
            assert mask.sum()==len(x)
            pos,_=model.get_rope_index(ids,mask.int()*2,video_grid_thw=torch.tensor(grid))
            h=emb[ids].cuda().repeat(len(groups),1,1)
            h[:,mask[0]]=torch.stack([x if k==0 else unpack(*pack(x,k)) for k in groups])
            pe=rope(h,pos.cuda().expand(-1,len(groups),-1))
            batches.append([ds,h,pe,target])
    del tower,emb
    print('paired clips',len(batches),flush=True)
    for i,layer in enumerate(m.layers):
        check()
        prefix=f'model.language_model.layers.{i}.'
        params={k[len(prefix):]:get(k).cuda() for k in weights if k.startswith(prefix)}
        layer.load_state_dict(params,assign=True,strict=True)
        for b in batches:
            b[1]=layer(b[1],position_embeddings=b[2],attention_mask=None,cache=None,use_cache=False)
        layer.to_empty(device='meta')
        del params
        if i%8==7:print('layers',i+1,'peak GB',torch.cuda.max_memory_allocated()/1e9,flush=True)
    check()
    m.norm.load_state_dict({'weight':get('model.language_model.norm.weight').cuda()},assign=True)
    head=get('lm_head.weight').cuda()
    results=[]
    for ds,h,_,target in batches:
        y=torch.tensor(target,device='cuda')
        logits=F.linear(m.norm(h[:,-len(y):]),head).float()
        probs=logits.log_softmax(-1)
        loss=-probs[:,torch.arange(len(y)),y]
        top=probs.argmax(-1)
        assert torch.isfinite(loss).all()
        results.append(dict(ds=ds,n=len(y),loss=loss.sum(1).tolist(),agree=(top==top[0]).sum(1).tolist(),correct=(top==y).sum(1).tolist()))
    n=sum(b['n'] for b in results)
    print('tokens',n,'groups',groups)
    for key in ('loss','agree','correct'):print(key,np.array([b[key] for b in results]).sum(0)/n)
    Path('runs/int8_check').mkdir(parents=True, exist_ok=True)
    Path('runs/int8_check/paired.json').write_text(json.dumps(dict(groups=groups,metrics=results)))
if __name__=='__main__':run()
