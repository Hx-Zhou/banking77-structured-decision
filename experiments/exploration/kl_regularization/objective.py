"""Pack branching answer prefixes after each prompt, with independent attention."""
import torch
from experiments.training.objectives import ListwiseObjective, legal_tokens_by_prefix

class KL(ListwiseObjective):
    def __init__(self, candidates, device, weight):
        super().__init__(candidates, device)
        self.weight = weight
        self.checked = False
        branches = legal_tokens_by_prefix(candidates)
        # Single-child transitions have probability one. Only project branching nodes.
        self.nodes = [p for p in branches if len(branches[p]) > 1]
        assert self.nodes[0] == ()
        self.prefixes = sorted({p[:i] for p in self.nodes for i in range(1,len(p)+1)}, key=lambda p:(len(p),p))
        self.paths = []
        for p in self.nodes:
            ids = sorted(branches[p])
            rows = [i for i,c in enumerate(candidates) if tuple(c[:len(p)]) == p]
            cols = [ids.index(candidates[i][len(p)]) for i in rows]
            self.paths.append(tuple(torch.tensor(v, device=device) for v in (ids,rows,cols)))

    def distribution(self, model, batch, device):
        lengths = batch.attention_mask.sum(1) - torch.bincount(batch.answer_rows)
        b, n, extra = len(lengths), int(lengths.max()), len(self.prefixes)
        ids = batch.input_ids[:,:n].clone()
        ids[torch.arange(n)[None,:] >= lengths[:,None]] = 0
        ids = torch.cat([ids,torch.tensor([p[-1] for p in self.prefixes],dtype=torch.long).expand(b,-1)],1)
        pos = torch.arange(n+extra).repeat(b,1)
        valid = torch.ones(n+extra,n+extra,dtype=torch.bool).tril().repeat(b,1,1)
        valid[:,:,:n] &= torch.arange(n)[None,None,:] < lengths[:,None,None]
        valid[:,n:,n:] = False
        for j,p in enumerate(self.prefixes):
            pos[:,n+j] = lengths + len(p)-1
            for k in range(1,len(p)+1):
                valid[:,n+j,n+self.prefixes.index(p[:k])] = True
        mask = torch.zeros_like(valid,dtype=model.dtype).masked_fill_(~valid,torch.finfo(model.dtype).min)
        positions = [lengths-1]+[torch.full_like(lengths,n+self.prefixes.index(p)) for p in self.nodes[1:]]
        keep, col = torch.unique(torch.stack(positions,1),return_inverse=True)
        logits = model(input_ids=ids.to(device), position_ids=pos.to(device),
                       attention_mask=mask[:,None].to(device),use_cache=False,
                       logits_to_keep=keep.to(device)).logits
        result = torch.zeros(b,77,device=device)
        for j,(tokens,rows,cols) in enumerate(self.paths):
            scores = logits[torch.arange(b,device=device)[:,None],col[:,j,None].to(device),tokens]
            result = result.index_add(1,rows,scores.float().log_softmax(1)[:,cols])
        return result

    def __call__(self,model,batch,device):
        model.eval()
        try:
            with torch.no_grad(), model.disable_adapter():
                ref = self.distribution(model,batch,device)
                if not self.checked:
                    gold = super().__call__(model,batch,device)
                    actual = -ref.gather(1,batch.label_ids.to(device)[:,None]).sum()
                    print('Gold path check',actual.item(),gold.item(),flush=True)
                    torch.testing.assert_close(actual,gold,atol=.08,rtol=.02)
                    torch.testing.assert_close(ref.exp().sum(1),torch.ones(len(ref),device=device))
        finally:
            model.train()
        logp = self.distribution(model,batch,device)
        nll = -logp.gather(1,batch.label_ids.to(device)[:,None]).sum()
        kl = (ref.exp()*(ref-logp)).sum()
        loss = nll + self.weight*kl
        if not self.checked:
            assert kl.requires_grad and torch.isfinite(loss)
            print('KL smoke check',kl.item(),'weight',self.weight,flush=True)
            self.checked=True
        return loss
