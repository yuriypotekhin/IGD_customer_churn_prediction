"""Small event transformer experiment for Gender. Inspired by HT-Transformer (IJCAI 2026).
This is an adaptation with a CPU-sized backbone, not the authors' PreTPP configuration.
"""
import argparse
import math
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from benchmark import inputs
from igd import OUT, train
from igd_events import Events


def allowed_mask(length, positions, rng=None):
    """Attention support for events followed by virtual history tokens in memory.

    positions[j] is the last event summarized by history j. Each subsequent
    event selects one preceding summary, then reads events after that boundary.
    The summary itself can only read its own state and its real prefix.
    """
    t = torch.arange(length)
    count = len(positions)
    mask = torch.zeros((length+count, length+count), dtype=torch.bool)
    mask[:length, :length] = t[None, :] <= t[:, None]
    if count:
        pos = torch.as_tensor(positions, dtype=torch.long)
        mask[length:, :length] = t[None, :] <= pos[:, None]
        mask[length:, length:] = torch.eye(count, dtype=torch.bool)
        available = (pos[None, :] < t[:, None]).sum(1)
        if available.any():
            rows = t[available > 0]
            picked = torch.tensor(rng.integers(0, available[rows].numpy()))
            mask[rows, :length] &= t[None, :] > pos[picked, None]
            mask[rows, length+picked] = True
    return mask


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, width*3)
        self.proj = nn.Linear(width, width)
        self.ff = nn.Sequential(nn.LayerNorm(width), nn.Linear(width,width*2),
                                nn.GELU(), nn.Linear(width*2,width))

    def forward(self, x, mask):
        b, length, width = x.shape
        q,k,v = self.qkv(self.norm(x)).view(b,length,3,2,width//2).permute(2,0,3,1,4)
        y = F.scaled_dot_product_attention(q,k,v,attn_mask=mask)
        x = x + self.proj(y.transpose(1,2).reshape(b,length,width))
        return x + self.ff(x)


class EventTransformer(nn.Module):
    def __init__(self, classes, width=16):
        super().__init__()
        self.emb = nn.Embedding(classes, width)
        self.numeric = nn.Linear(3, width)
        self.history = nn.Parameter(torch.randn(width)*.1)
        self.blocks = nn.ModuleList(Block(width) for _ in range(2))
        self.norm = nn.LayerNorm(width)
        self.label = nn.Linear(width, classes)
        self.next_values = nn.Linear(width, 2)
        theta = torch.arange(256.)[:, None] * torch.exp(
            torch.arange(0,width,2)*(-math.log(10000.)/width))
        self.register_buffer("position",torch.cat([theta.sin(),theta.cos()],1))

    def forward(self, mcc, values, sizes, kind, rng=None, extract=False):
        b, length = mcc.shape
        time = self.position[:length] + self.numeric(values)
        x = self.emb(mcc) + time
        hpos = []
        if kind == "D6" and extract:
            hpos = [length-1]
        elif kind == "D6" and length >= 3 and rng.random() < .5:
            start = min(int(sizes.float().mean()/2),length-2)
            candidates = np.arange(start,length-1)
            hpos = np.sort(rng.choice(candidates, min(len(candidates),max(1,round(.1*length))), replace=False))
        mask = allowed_mask(length,hpos,rng)
        valid = torch.arange(length)[None,:] < sizes[:,None]
        if len(hpos):
            if extract:
                index = sizes[:,None]-1
            else:
                index = torch.tensor(hpos)[None,:].expand(b,-1)
            # Stamp each history token at its prefix end. Give it no future attributes.
            stamp = self.position[index] + self.numeric(values[torch.arange(b)[:,None],index])
            x = torch.cat([x, self.history+stamp],dim=1)
            valid = torch.cat([valid, index < sizes[:,None]], dim=1)
        mask = mask[None,None,:,:] & valid[:,None,None,:]
        states = []
        for block in self.blocks:
            x = block(x, mask)
            if extract:
                summary = x[:, -1] if kind == "D6" else x[torch.arange(b), sizes-1]
                states.append(self.norm(summary))
        if extract:
            return torch.stack(states).mean(0)
        return self.norm(x[:, :length])


def batches(lo, hi, rng=None):
    groups = []
    order = np.argsort(hi-lo,kind="stable")
    for start in range(0,len(order),128):
        groups.append(order[start:start+128])
    if rng is not None:
        rng.shuffle(groups)
    return groups


def tokens(events, lo, hi):
    return [torch.from_numpy(a) for a in events.batch(lo,hi)]


def pretrain(events, kind, seed, epochs):
    net = EventTransformer(events.classes)
    opt = torch.optim.AdamW(net.parameters(),lr=.003)
    lo,hi = events.bounds(inputs("train"),pretrain=True)
    crop = np.random.default_rng(seed)
    rng = np.random.default_rng(seed+1000)
    start = time.monotonic()
    for epoch in range(epochs):
        left = lo + crop.integers(np.maximum(hi-lo-65,0)+1)
        right = np.minimum(left+65,hi)
        total = count = 0
        for ids in batches(left,right,crop):
            mcc, values, sizes = tokens(events,left[ids],right[ids])
            opt.zero_grad(set_to_none=True)
            z = net(mcc[:,:-1],values[:,:-1],sizes-1,kind,rng)
            valid = torch.arange(z.shape[1])[None,:] < (sizes-1)[:,None]
            selected = z[valid]
            loss = F.cross_entropy(net.label(selected),mcc[:,1:][valid])
            loss = loss + F.l1_loss(net.next_values(selected),values[:,1:,:2][valid])
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
            opt.step()
            total += loss.item()*len(selected)
            count += len(selected)
        print(kind,seed,"epoch",epoch+1,"targets",count,"ntp",total/count,
              "elapsed",round(time.monotonic()-start,1),flush=True)
    return net


@torch.no_grad()
def extract(events, net, frame, kind):
    net.eval()
    lo,hi = events.bounds(frame)
    z = torch.empty((len(frame),16))
    for ids in batches(lo,hi):
        z[ids] = net(*tokens(events,lo[ids],hi[ids]),kind,extract=True)
    assert torch.isfinite(z).all()
    return z


def frozen_features(events, kind, seed, frame, output=OUT):
    encoder = EventTransformer(events.classes)
    encoder.load_state_dict(torch.load(output/f"{kind}_{seed}_encoder.pt",
                                       map_location="cpu",weights_only=True))
    return extract(events,encoder,frame,kind)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind",choices=["D6","D6c"])
    p.add_argument("seed",type=int)
    args = p.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    events = Events()
    OUT.mkdir(exist_ok=True,parents=True)
    begin = time.monotonic()
    encoder = pretrain(events,args.kind,args.seed,epochs=4)
    torch.save(encoder.state_dict(),OUT/f"{args.kind}_{args.seed}_encoder.pt")
    data = {}
    for split in ("train","val"):
        data[split] = extract(events,encoder,inputs(split),args.kind)
        print("encoded", split, data[split].shape,"elapsed",round(time.monotonic()-begin,1),flush=True)
    train(args.kind,args.seed,20,OUT,embeddings=data)
