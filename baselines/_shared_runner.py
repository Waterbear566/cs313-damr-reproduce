"""Shared training/evaluation loop for E3b paper-guided baseline adapters."""
import argparse, csv, os, random, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path: sys.path.insert(0, ROOT)
from common.data import load_split
from common.results import record_epoch

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def loaders(sp, batch):
    kw=dict(batch_size=batch, num_workers=0, pin_memory=torch.cuda.is_available())
    return (DataLoader(sp.train, shuffle=True, **kw), DataLoader(sp.val, shuffle=False, **kw), DataLoader(sp.test, shuffle=False, **kw))

def x_tc(x, device):
    return x.to(device=device, dtype=torch.float32).transpose(1,2).contiguous()

def duplicate_guard(csv_path, model, dataset, seed):
    if not os.path.exists(csv_path): return
    with open(csv_path, newline='', encoding="utf-8-sig") as f: rows=list(csv.DictReader(f))
    if any(r.get('model')==model and r.get('dataset')==dataset and r.get('seed')==str(seed) for r in rows):
        raise RuntimeError(f'Da co ket qua {model}/{dataset}/seed {seed} trong {csv_path}; sao luu va xoa run cu neu muon chay lai.')

def run_adapter(model_name, Model, train_loss_fn, score_fn, args):
    seed_all(args.seed)
    device=torch.device(args.device if not args.device.startswith('cuda') or torch.cuda.is_available() else 'cpu')
    sp=load_split(args.dataset, args.data_path, seed=args.seed)
    tr,va,te=loaders(sp,args.batch_size)
    model=Model(n_sensor=sp.n_sensor, win_size=60, d_model=args.d_model, dropout=args.dropout).to(device)
    opt=torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    run_dir=os.path.join(ROOT,'checkpoints',args.exp,model_name,f'{args.dataset}_seed_{args.seed}')
    csv_path=os.path.join(ROOT,'results',f'{args.exp}_{model_name}.csv')
    os.makedirs(run_dir,exist_ok=True); duplicate_guard(csv_path,model_name,args.dataset,args.seed)
    for epoch in range(1,args.epochs+1):
        t0=time.time(); model.train(); losses=[]
        for x,_ in tr:
            x=x_tc(x,device); opt.zero_grad(set_to_none=True)
            loss=train_loss_fn(model,x,args)
            if not torch.isfinite(loss): raise RuntimeError(f'Loss khong huu han: {loss.item()}')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step(); losses.append(float(loss.detach().cpu()))
        def infer(loader):
            model.eval(); vals=[]
            with torch.no_grad():
                for x,_ in loader: vals.append(score_fn(model,x_tc(x,device),args).detach().cpu().numpy().reshape(-1))
            return np.concatenate(vals) if vals else np.empty(0)
        val_scores=infer(va); test_scores=infer(te)
        m=record_epoch(run_dir,csv_path,model=model_name,variant=args.variant,dataset=args.dataset,seed=args.seed,epoch=epoch,test_scores=test_scores,test_labels=sp.test_labels,val_scores=val_scores,runtime_s=time.time()-t0)
        torch.save({'model_state_dict':model.state_dict(),'epoch':epoch,'args':vars(args),'n_sensor':sp.n_sensor},os.path.join(run_dir,'model_last.pt'))
        print(f"[EPOCH {epoch:02d}/{args.epochs}] loss={np.mean(losses):.6f} | AUROC={m['auroc']:.4f} AUPRC={m['auprc']:.4f} F1={m['f1']:.4f} flagged_rate={m['flagged_rate']:.4f}",flush=True)
    print('[DONE]',model_name); print('[CSV]',csv_path); print('[CHECKPOINT]',os.path.join(run_dir,'model_last.pt'))

def base_parser(description):
    p=argparse.ArgumentParser(description=description)
    p.add_argument('--dataset',required=True,choices=['PSM','MSL','SMD'])
    p.add_argument('--data_path',required=True)
    p.add_argument('--seed',type=int,default=16); p.add_argument('--device',default='cpu')
    p.add_argument('--epochs',type=int,default=10); p.add_argument('--batch_size',type=int,default=32)
    p.add_argument('--lr',type=float,default=1e-4); p.add_argument('--weight_decay',type=float,default=1e-5)
    p.add_argument('--d_model',type=int,default=64); p.add_argument('--dropout',type=float,default=0.1)
    p.add_argument('--variant',default='paper_adapted'); p.add_argument('--exp',default='E3')
    return p
