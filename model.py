import math
from dataclasses import dataclass
import torch
import torch.nn as nn
from transformer_lens.hook_points import HookPoint, HookedRootModule

@dataclass
class Config:
    d_vocab: int = 5
    n_ctx: int = 5
    d_model: int =128
    n_heads: int =4
    d_head: int =32
    n_layers: int =2
    rope_base: float =10000.0

    d_resnet: int =512
    tie_weights: bool =False
    step_signal: bool =False
    input_injection: bool = False
    step_mode: str = "full"
    inject_mode: str ="full"
    norm_r: float = 5.334
    dir_seed: int = 0

class RoPE(nn.Module):
    def __init__(self, d_head:int, n_ctx:int, rope_base:float):
        super().__init__()

        pos=torch.arange(n_ctx).float()
        freq= 1 / (rope_base ** (torch.arange(0, d_head, 2).float() / d_head))
        angles=torch.outer(pos, freq)

        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def forward(self, x):
        T=x.shape[-2]
        sin, cos= self.sin[:T], self.cos[:T]

        x1 = x[..., 0::2]                                      
        x2 = x[..., 1::2]                                       
 
        
        r1 = x1 * cos - x2 * sin
        r2 = x1 * sin + x2 * cos

        return torch.stack([r1, r2], dim=-1).flatten(-2)

def timestep_signal(n_step, d_model):
    t= torch.arange(n_step).float()[:,None]
    freq= 1 / (10000 ** (torch.arange(0, d_model, 2).float() / d_model))
    angle=t * freq
    return torch.cat([angle.sin(), angle.cos()], dim =-1)

def center_unit(v):
    v = v - v.mean()
    return v / v.norm()

class MHA(nn.Module):
    def __init__(self, cfg:Config):
        super().__init__()
        self.n_heads=cfg.n_heads
        self.d_head=cfg.d_head

        self.ln=nn.LayerNorm(cfg.d_model)

        self.W_Q=nn.Linear(cfg.d_model, cfg.d_head * cfg.n_heads, bias=False)
        self.W_K=nn.Linear(cfg.d_model, cfg.d_head * cfg.n_heads, bias=False)
        self.W_V=nn.Linear(cfg.d_model, cfg.d_head * cfg.n_heads, bias=False)
        self.W_O=nn.Linear(cfg.n_heads * cfg.d_head, cfg.d_model, bias=False)

        self.rope=RoPE(cfg.d_head, cfg.n_ctx, cfg.rope_base)

        mask = torch.tril(torch.ones(cfg.n_ctx, cfg.n_ctx, dtype=torch.bool))
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, resid, hook_pattern, hook_q, hook_k, hook_v, hook_z):
        B, T, _ =resid.shape

        x=self.ln(resid)

        q=self.W_Q(x).view(B, T, self.n_heads, self.d_head).transpose(1,2)
        k=self.W_K(x).view(B, T, self.n_heads, self.d_head).transpose(1,2)
        v=self.W_V(x).view(B, T, self.n_heads, self.d_head).transpose(1,2)

        q=hook_q(self.rope(q))
        k=hook_k(self.rope(k))
        v=hook_v(v)

        scores= q @ k.transpose(-1,-2)/math.sqrt(self.d_head)

        scores = scores.masked_fill(~self.mask[:T, :T], float("-inf"))

        pattern=hook_pattern(scores.softmax(dim=-1))

        z= hook_z(pattern @ v)

        return self.W_O(z.transpose(1,2).reshape(B, T, self.n_heads * self.d_head))


class FSLEmbed(nn.Module):
    def __init__(self,cfg: Config):
        super().__init__()

        self.exempler_proj=nn.Linear(cfg.d_resnet, cfg.d_model, bias=False)
        self.label_embed=nn.Embedding(cfg.d_vocab, cfg.d_model)

    def forward(self, exempler, labels):
        ex=self.exempler_proj(exempler)
        lb=self.label_embed(labels)

        B, P, D=lb.shape

        pairs=torch.cat([ex[:, :P], lb], dim=2).reshape(B, 2*P, D)
        return torch.cat([pairs, ex[:, P:]], dim=1)



class AOT(HookedRootModule):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg=cfg
        self.embed=FSLEmbed(cfg)

        g = torch.Generator().manual_seed(1234)
        direction = torch.randn(cfg.d_model, generator=g)
        self.register_buffer("inject_dir", direction / direction.norm(), persistent=False)  

        n_unique=1 if cfg.tie_weights else cfg.n_layers
        self.layers=nn.ModuleList([MHA(cfg) for _ in range(n_unique)])                   

        self.ln_final=nn.LayerNorm(cfg.d_model)

        self.unembed=nn.Linear(cfg.d_model, cfg.d_vocab, bias=False)

        self.hook_pattern=nn.ModuleList([HookPoint() for _ in range(cfg.n_layers)])
        self.hook_resid=nn.ModuleList([HookPoint() for _ in range(cfg.n_layers+1)])
        self.hook_q=nn.ModuleList([HookPoint() for _ in range(cfg.n_layers)])
        self.hook_k=nn.ModuleList([HookPoint() for _ in range(cfg.n_layers)])
        self.hook_v=nn.ModuleList([HookPoint() for _ in range(cfg.n_layers)])
        self.hook_z=nn.ModuleList([HookPoint() for _ in range(cfg.n_layers)])

        if cfg.step_signal:
            steps = timestep_signal(cfg.n_layers, cfg.d_model)   # (n_layers, d_model)
            shared = steps.mean(dim=0, keepdim=True)            # (1, d_model), this is m

            if cfg.step_mode == "full":
                table = steps     

            elif cfg.step_mode == "norm_only":
                table = shared.expand_as(steps).clone()      

            elif cfg.step_mode == "signal_only":
                table = steps - shared    

            elif cfg.step_mode == "shared":
                u = center_unit(shared[0])
                table = torch.stack([cfg.norm_r * u, cfg.norm_r * u])

            elif cfg.step_mode == "shared_rand":
                g = torch.Generator().manual_seed(cfg.dir_seed)
                u = center_unit(torch.randn(cfg.d_model, generator=g))
                table = torch.stack([cfg.norm_r * u, cfg.norm_r * u])

            elif cfg.step_mode == "sign_flip":
                u = center_unit(shared[0])
                table = torch.stack([-cfg.norm_r * u, 3 * cfg.norm_r * u])

            else:
                raise ValueError(f"unknown step_mode: {cfg.step_mode}")

            self.register_buffer("step_signal", table, persistent=False)
        
        self.setup()

    def forward(self, exemplers, labels):
        x=self.embed(exemplers, labels)

        x_embed=x


        if self.cfg.input_injection and self.cfg.inject_mode == "norm_only":
            mean_norm = x_embed.norm(dim=-1).mean().detach()   
            x_norm = mean_norm * self.inject_dir                 

        for i in range(self.cfg.n_layers):

            if self.cfg.input_injection and i > 0:
                if self.cfg.inject_mode == "full":
                    x = x + x_embed

                elif self.cfg.inject_mode == "norm_only":
                    x = x + x_norm

                elif self.cfg.inject_mode == "input_only":
                    x = x + 0.25 * x_embed

                else:
                    raise ValueError(f"unknown inject_mode: {self.cfg.inject_mode}")

            if self.cfg.step_signal:
                x = x + self.step_signal[i]

            attn=self.layers[0 if self.cfg.tie_weights else i] ##If i tie the weights we have to select 0 i.e tha same layer every time.

            x=self.hook_resid[i](x) ##pick the object i'th out of 3 in hook_resid, and pass it through that object do that the tensor gets hooked.
            x= x + attn(x, self.hook_pattern[i], self.hook_q[i], self.hook_k[i], self.hook_v[i], self.hook_z[i])

        x=self.hook_resid[self.cfg.n_layers](x)

        return self.unembed(self.ln_final(x))

if __name__ == "__main__":
    torch.manual_seed(0)
    cfg = Config()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AOT(cfg).to(device)
 
    B, P = 2, 2
    exemplars = torch.randn(B, P + 1, cfg.d_resnet, device=device)   
    labels = torch.randint(0, cfg.d_vocab, (B, P), device=device)    
    logits, cache = model.run_with_cache(exemplars, labels)

    print("logits:", tuple(logits.shape))                            
    print("hooks:", list(model.hook_dict.keys()))
    #print("layer-1 pattern:", tuple(cache["hook_pattern.1"].shape))  
    print("params:", sum(p.numel() for p in model.parameters()))     

    W_O = model.layers[0].W_O.weight
    head_sum = sum(cache["hook_z.0"][:, h] @ W_O[:, h * cfg.d_head:(h + 1) * cfg.d_head].T
                   for h in range(cfg.n_heads))
    
    resid1_expected = cache["hook_resid.0"] + head_sum
    if cfg.input_injection:
        resid1_expected = resid1_expected + model.embed(exemplars, labels)
    if cfg.step_signal:
        resid1_expected = resid1_expected + model.step_signal[1]
    print("head outputs sum to layer-0 output:",
          torch.allclose(resid1_expected, cache["hook_resid.1"], atol=1e-5))

    def build(mode, **kw):
        torch.manual_seed(0)
        return AOT(Config(tie_weights=True, step_signal=True, step_mode=mode, **kw))

    ex = torch.randn(4, 3, 512)
    lb = torch.randint(0, 5, (4, 2))

    old = build("norm_only")
    new = build("shared")                              # r = 5.334, direction of m
    print((old(ex, lb) - new(ex, lb)).abs().max())     # expect about 1e-5 or smaller

    t = build("sign_flip").step_signal
    print(t[0].norm(), (t[0] + t[1]).norm())           # expect 5.334 and 10.668