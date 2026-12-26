#!/usr/bin/env python3
"""CIFAR-100 Figure 9 training engine for the portable GPU follow-up.

Use run_matrix.py with configs/original-width.json for the registered
training. The shared engine keeps its historical protocol label for provenance.
Every epoch uses all training examples, monitoring uses a fixed balanced
subset, and the final epoch is evaluated on the three full splits.
"""

import argparse
import copy
from portable_lock import exclusive
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import torch
from torch import nn
import torch.nn.functional as F

from dropout_project.data import prepare_data, load_test_data

PIPELINE = 'presentation_compact_v3'
GRID = [.1, .3, .5, .7, 1.0]
FORMAL_SEEDS = [2026, 2027, 2028]


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def tensor_digest(tensors):
    hasher = hashlib.sha256()
    for tensor in tensors:
        value = tensor.detach().cpu().contiguous()
        hasher.update(str((str(value.dtype), list(value.shape))).encode())
        hasher.update(value.numpy().tobytes())
    return hasher.hexdigest()


def replace_file(temporary, path):
    # A Windows reader may briefly hold an existing history/manifest file open.
    for attempt in range(10):
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if os.name != "nt" or attempt == 9:
                raise
            time.sleep(0.05)


def atomic_json(path, value):
    temporary = Path(str(path) + f'.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')
    replace_file(temporary, path)


def atomic_torch(path, value):
    temporary = Path(str(path) + f'.{os.getpid()}.tmp')
    torch.save(value, temporary)
    replace_file(temporary, path)


def protocol(args):
    value = dict(pipeline=PIPELINE, dataset='cifar100', split_seed=4163,
                 train_n=45000, validation_n=5000, test_n=10000,
                 normalization='training_only_channel_mean_std', augmentation=False,
                 epochs=args.epochs, batch_size=args.batch_size, lr_start=args.lr, lr_end=args.lr_end,
                 schedule='cosine_epoch_1_to_final', momentum=.9, weight_decay=0.0,
                 max_norm=args.max_norm, max_norm_scope='hidden_incoming_weights',
                 checkpoint_selection='final_epoch', width_divisor=args.width_divisor,
                 panel_a_widths=[2048//args.width_divisor]*3,
                 panel_b_expected_widths=[x//args.width_divisor for x in (256,256,512)],
                 extension_widths=[2048//args.width_divisor]*3,
                 retention_grid=GRID, formal_seeds=FORMAL_SEEDS, pilot_seed=2025,
                 initialization='kaiming_hidden_xavier_output_common_downstream_scale',
                 downstream_initial_scale=args.init_scale, bias_initialization='zeros',
                 monitoring_train_per_class=20, monitoring_validation_per_class=10,
                 monitoring_seed=4164, evaluation_batch_size=2048,
                 shuffle_seed_offset=1, dropout_seed_offset=2)
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError('epochs and batch size must be positive')
    for key in ('lr_start', 'lr_end', 'max_norm', 'downstream_initial_scale'):
        if not math.isfinite(value[key]) or value[key] <= 0:
            raise ValueError(f'{key} must be finite and positive')
    if args.lr_end > args.lr:
        raise ValueError('Require lr_end <= lr')
    return value


def condition(common, panel, keep, placement, seed, kind):
    if panel not in ('a', 'b', 'extension') or keep not in GRID:
        raise ValueError('Unsupported panel or retention probability')
    if kind not in ('pilot', 'formal') or seed not in ([2025] if kind == 'pilot' else FORMAL_SEEDS):
        raise ValueError('Use seed 2025 only for pilots, and 2026/2027/2028 only for formal runs')
    if panel != 'extension' and placement != 'all':
        raise ValueError('Figure panels always apply the mask to all three hidden layers')
    if panel == 'extension' and keep != .5:
        raise ValueError('Position extension keeps nominal p=.5 for every placement, including none')
    layers = {'all': [0, 1, 2], 'first': [0], 'last': [2], 'none': []}[placement]
    if panel == 'a':
        widths = common['panel_a_widths']
    elif panel == 'b':
        widths = [int(math.floor(x / keep + .5)) for x in common['panel_b_expected_widths']]
    else:
        widths = common['extension_widths']
    name = f'{panel}_p{keep:g}_{placement}_seed{seed}'
    result = dict(common=copy.deepcopy(common), panel=panel, keep_probability=keep,
                  placement=placement, dropout_layers=layers, hidden_widths=widths,
                  seed=seed, run_kind=kind, run_id=name, protocol_hash=digest(common))
    dimensions = [3072] + widths + [100]
    result['parameter_count'] = sum((a+1)*b for a,b in zip(dimensions[:-1], dimensions[1:]))
    result['resolved_config_hash'] = digest(result)
    return result


def make_plan(common, panels, keeps, placements, seeds, kind):
    plan = []
    for panel in panels:
        for keep in ([.5] if panel == 'extension' else keeps):
            for placement in (placements if panel == 'extension' else ['all']):
                for seed in seeds:
                    plan.append(condition(common, panel, keep, placement, seed, kind))
    if len({x['run_id'] for x in plan}) != len(plan):
        raise ValueError('Duplicate run filters are not allowed')
    return plan


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        dims = [3072] + cfg['hidden_widths'] + [100]
        self.layers = nn.ModuleList([nn.Linear(a,b) for a,b in zip(dims[:-1],dims[1:])])
        self.keep = cfg['keep_probability']
        self.masked = set(cfg['dropout_layers'])
        for index, layer in enumerate(self.layers):
            if index < 3:
                nn.init.kaiming_normal_(layer.weight, nonlinearity='relu')
            else:
                nn.init.xavier_uniform_(layer.weight)
            if index > 0:
                with torch.no_grad():
                    layer.weight.mul_(cfg['common']['downstream_initial_scale'])
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        for index, layer in enumerate(self.layers[:3]):
            x = F.relu(layer(x))
            if index in self.masked:
                x = F.dropout(x, p=1-self.keep, training=self.training)
        return self.layers[-1](x)


@torch.no_grad()
def project(model, maximum):
    # No per-layer .item() synchronization in the training inner loop.
    for layer in model.layers[:3]:
        norm = torch.linalg.vector_norm(layer.weight, dim=1, keepdim=True)
        layer.weight.mul_((maximum/norm.clamp_min(1e-12)).clamp_max(1))


def normalized(images, mean, std, device):
    output = torch.empty((len(images), 3072), dtype=torch.float32, device=device)
    mean = mean.to(device, torch.float32).view(1,3,1)
    std = std.to(device, torch.float32).view(1,3,1)
    for start in range(0,len(images),4096):
        values = images[start:start+4096].to(device, torch.float32).view(-1,3,1024)
        output[start:start+4096] = ((values/255.0-mean)/std).view(-1,3072)
    return output


def balanced_indices(labels, per_class, seed):
    generator = torch.Generator().manual_seed(seed)
    selected = []
    for label in range(100):
        candidates = torch.where(labels.cpu() == label)[0]
        if len(candidates) < per_class:
            raise ValueError('Too few samples for the balanced monitoring subset')
        selected.append(candidates[torch.randperm(len(candidates),generator=generator)[:per_class]])
    return torch.cat(selected).sort().values


def prepare(common, data_dir, device, download=False):
    raw = prepare_data(data_dir, split_seed=common['split_seed'], download=download)
    data = {'train_x': normalized(raw['train_x'],raw['mean'],raw['std'],device),
            'train_y': raw['train_y'].to(device),
            'val_x': normalized(raw['val_x'],raw['mean'],raw['std'],device),
            'val_y': raw['val_y'].to(device), 'mean': raw['mean'], 'std': raw['std']}
    if len(data['train_y']) != 45000 or len(data['val_y']) != 5000:
        raise ValueError('Expected the fixed 45000/5000 training/validation split')
    for split, count in [('train',common['monitoring_train_per_class']),('val',common['monitoring_validation_per_class'])]:
        ids = balanced_indices(raw[f'{split}_y'],count,common['monitoring_seed'])
        data[f'{split}_monitor_indices'] = ids.to(device)
    data['identity'] = dict(archive_md5=raw['archive_md5'], synthetic=False,
        split_sha256=tensor_digest([raw['train_indices'],raw['val_indices']]),
        normalization_sha256=tensor_digest([raw['mean'],raw['std']]),
        channel_mean=raw['mean'].tolist(), channel_std=raw['std'].tolist(),
        monitor_indices_sha256=tensor_digest([data['train_monitor_indices'],data['val_monitor_indices']]),
        train_n=45000, validation_n=5000, test_records_parsed=False)
    return data


def cuda_cross_entropy(logits, labels, reduction="mean"):
    """Unweighted hard-label CE with deterministic CUDA-supported operators."""
    losses = -F.log_softmax(logits, dim=1).gather(1, labels.unsqueeze(1)).squeeze(1)
    if reduction == "sum":
        return losses.sum()
    if reduction == "mean":
        return losses.mean()
    raise ValueError("Use mean or sum reduction")


@torch.inference_mode()
def evaluate(model, x, y, batch_size=2048):
    model.eval()
    loss_fn = cuda_cross_entropy if x.is_cuda else F.cross_entropy
    incorrect = torch.zeros((),device=x.device,dtype=torch.int64)
    total_loss = torch.zeros((),device=x.device,dtype=torch.float64)
    predicted_counts = torch.zeros(100,dtype=torch.int64)
    for start in range(0,len(y),batch_size):
        logits = model(x[start:start+batch_size])
        target = y[start:start+batch_size]
        total_loss += loss_fn(logits,target,reduction='sum').double()
        predicted = logits.argmax(1)
        incorrect += (predicted != target).sum()
        predicted_counts += torch.bincount(predicted.cpu(),minlength=100)
    wrong, ce = int(incorrect.item()), float(total_loss.item()/len(y))
    if not math.isfinite(ce):
        raise FloatingPointError('Nonfinite evaluation loss')
    return dict(n=len(y),incorrect=wrong,error_percent=100*wrong/len(y),
                accuracy_percent=100*(1-wrong/len(y)),cross_entropy=ce,
                num_predicted_classes=int((predicted_counts>0).sum().item()))


def learning_rate(common, epoch):
    if common['epochs'] == 1:
        return common['lr_start']
    return common['lr_end'] + .5*(common['lr_start']-common['lr_end'])*(1+math.cos(math.pi*(epoch-1)/(common['epochs']-1)))


def configure_runtime(device, threads):
    if device.type == 'cuda':
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if os.environ["CUBLAS_WORKSPACE_CONFIG"] not in {":4096:8", ":16:8"}:
            raise ValueError("A deterministic CUBLAS_WORKSPACE_CONFIG is required (:4096:8 or :16:8)")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable. Check the NVIDIA driver and CUDA-enabled PyTorch wheel.")
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def runtime(device, threads):
    details = dict(device=str(device), torch_version=torch.__version__, threads=threads,
                   source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   deterministic_algorithms=torch.are_deterministic_algorithms_enabled())
    if device.type == "cuda":
        details.update(cuda_version=torch.version.cuda, gpu_name=torch.cuda.get_device_name(device),
                       gpu_capability=list(torch.cuda.get_device_capability(device)),
                       float32_matmul_precision=torch.get_float32_matmul_precision(),
                       cublas_workspace=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                       cudnn_tf32=torch.backends.cudnn.allow_tf32)
    return details


def _run_one(cfg, data, output, device, threads, *, resume=False, stop_after_epochs=None,
            timebox_seconds=None, data_dir=None, checkpoint_every=10):
    common = cfg['common']
    directory = Path(output)/cfg['run_id']
    expected_identity = data['identity']
    if cfg['run_kind'] == 'formal' and expected_identity.get('synthetic') is not False:
        raise ValueError('Synthetic data cannot be used for formal evidence')
    run_runtime = runtime(device,threads)
    run_runtime['checkpoint_every'] = checkpoint_every
    if directory.exists():
        saved = json.loads((directory/'config.json').read_text())
        if saved != cfg:
            raise ValueError(f'Existing run differs from this configuration: {directory}')
        if (directory/'results.json').exists():
            result = json.loads((directory/'results.json').read_text())
            if (result['resolved_config_hash'] != cfg['resolved_config_hash'] or result['data_identity'] != expected_identity
                    or result.get('runtime') != run_runtime or result.get('config') != cfg or result.get('status') != 'completed'
                    or result.get('completed_epochs') != common['epochs'] or result.get('selected_epoch') != common['epochs']
                    or result.get('train',{}).get('n') != len(data['train_y'])
                    or result.get('validation',{}).get('n') != len(data['val_y'])
                    or (cfg['run_kind']=='formal' and (result.get('test') or {}).get('n') != common['test_n'])
                    or (cfg['run_kind']=='pilot' and result.get('test') is not None)):
                raise ValueError('Completed result identity mismatch')
            print(f"already complete {cfg['run_id']}",flush=True)
            return result
        if not resume:
            raise ValueError('Incomplete existing run requires --resume; never silently restart it')
        if not (directory/'checkpoint.pt').exists():
            raise ValueError('No committed epoch checkpoint; preserve failure and use a new output directory')
    else:
        directory.mkdir(parents=True)
        atomic_json(directory/'config.json',cfg)
        atomic_json(directory/'data_identity.json',expected_identity)
        atomic_json(directory/'runtime.json',run_runtime)
    started = time.perf_counter()
    completed, updates, prior_seconds, last_checkpoint_epoch = 0,0,0.0,0
    history = []
    attempted_epoch = 0
    initial_hash = None
    try:
        torch.manual_seed(cfg['seed'])
        model = MLP(cfg).to(device)
        initial_hash = tensor_digest(model.state_dict().values())
        optimizer = torch.optim.SGD(model.parameters(),lr=common['lr_start'],momentum=common['momentum'])
        shuffle = torch.Generator().manual_seed(cfg['seed']+common['shuffle_seed_offset'])
        torch.manual_seed(cfg['seed']+common['dropout_seed_offset'])
        if device.type == 'cuda':
            torch.cuda.manual_seed_all(cfg['seed']+common['dropout_seed_offset'])
        if resume and (directory/'checkpoint.pt').exists():
            saved = torch.load(directory/'checkpoint.pt',map_location='cpu',weights_only=False)
            if saved['config'] != cfg or saved['data_identity'] != expected_identity or saved['runtime'] != run_runtime:
                raise ValueError('Resume config/data/source/device/threads mismatch')
            model.load_state_dict(saved['model'])
            optimizer.load_state_dict(saved['optimizer'])
            shuffle.set_state(saved['shuffle_rng'].cpu())
            torch.set_rng_state(saved['torch_rng'].cpu())
            if device.type == 'cuda':
                torch.cuda.set_rng_state(saved['cuda_rng'].cpu(), device)
            history,completed,updates = saved['history'],saved['completed_epochs'],saved['optimizer_updates']
            last_checkpoint_epoch = completed
            prior_seconds = saved['elapsed_seconds']
            initial_hash = saved['initial_model_state_sha256']
            del saved
            if (directory/'failed.json').exists():
                archived = directory/f'failed_before_resume_{time.time_ns()}.json'
                os.replace(directory/'failed.json',archived)
        limit = min(common['epochs'], stop_after_epochs or common['epochs'])
        train_x, train_y = data['train_x'],data['train_y']
        loss_fn = cuda_cross_entropy if train_x.is_cuda else F.cross_entropy
        monitor = {split:(data[f'{split}_x'][data[f'{split}_monitor_indices']],
                          data[f'{split}_y'][data[f'{split}_monitor_indices']]) for split in ('train','val')}
        for epoch in range(completed+1,limit+1):
            attempted_epoch = epoch
            epoch_started = time.perf_counter()
            lr = learning_rate(common,epoch)
            for group in optimizer.param_groups:
                group['lr'] = lr
            order = torch.randperm(len(train_y),generator=shuffle)
            order_hash = tensor_digest([order])
            order = order.to(device)
            loss_sum = torch.zeros((),dtype=torch.float64,device=device)
            model.train()
            for start in range(0,len(train_y),common['batch_size']):
                ids = order[start:start+common['batch_size']]
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(model(train_x[ids]),train_y[ids])
                # Check per minibatch on CPU; on CUDA reduce synchronization to
                # epoch end. Nonfinite work is never committed as an epoch.
                if device.type == 'cpu' and not torch.isfinite(loss).item():
                    raise FloatingPointError(f'Nonfinite loss at epoch {epoch}, batch {start//common["batch_size"]}')
                loss.backward()
                optimizer.step()
                project(model,common['max_norm'])
                loss_sum += loss.detach().double()*len(ids)
                updates += 1
            stochastic_ce = float(loss_sum.item()/len(train_y))
            if not math.isfinite(stochastic_ce):
                raise FloatingPointError(f'Nonfinite training loss at epoch {epoch}')
            train_monitor = evaluate(model,*monitor['train'],common['evaluation_batch_size'])
            val_monitor = evaluate(model,*monitor['val'],common['evaluation_batch_size'])
            row = dict(epoch=epoch,learning_rate=lr,optimizer_updates=updates,
                       stochastic_training_cross_entropy=stochastic_ce,training_examples_seen=len(train_y),
                       train_monitor=train_monitor,validation_monitor=val_monitor,
                       minibatch_order_sha256=order_hash,epoch_seconds=time.perf_counter()-epoch_started)
            history.append(row)
            completed = epoch
            timed_out = timebox_seconds is not None and time.perf_counter()-started >= timebox_seconds
            if epoch == 1 or epoch % checkpoint_every == 0 or epoch == limit or timed_out:
                payload = dict(config=cfg,data_identity=expected_identity,runtime=run_runtime,
                               model=model.state_dict(),optimizer=optimizer.state_dict(),
                               torch_rng=torch.get_rng_state(),shuffle_rng=shuffle.get_state(),
                               cuda_rng=torch.cuda.get_rng_state(device) if device.type=='cuda' else None,
                               history=history,completed_epochs=completed,optimizer_updates=updates,
                               initial_model_state_sha256=initial_hash,
                               elapsed_seconds=prior_seconds+time.perf_counter()-started)
                atomic_torch(directory/'checkpoint.pt',payload)
                last_checkpoint_epoch = epoch
            atomic_json(directory/'history.json',history)
            print(f"{cfg['run_id']} epoch={epoch}/{common['epochs']} lr={lr:.5g} train_monitor={train_monitor['error_percent']:.2f}% val_monitor={val_monitor['error_percent']:.2f}% sec={row['epoch_seconds']:.2f}",flush=True)
            if timed_out:
                break
        identity = {key:cfg[key] for key in ('panel','keep_probability','placement','seed','run_kind','protocol_hash','resolved_config_hash','parameter_count')}
        base = dict(record_type='executed_run',pipeline=PIPELINE,**identity,config=cfg,
                    data_identity=expected_identity,runtime=run_runtime,synthetic=expected_identity['synthetic'],
                    completed_epochs=completed,optimizer_updates=updates,
                    initial_model_state_sha256=initial_hash,
                    minibatch_order_sha256=digest([row['minibatch_order_sha256'] for row in history]),
                    timing={'total_seconds':prior_seconds+time.perf_counter()-started,
                            'training_monitor_seconds':sum(row['epoch_seconds'] for row in history)},
                    test=None)
        if completed < common['epochs']:
            interrupted = dict(base,status='interrupted',full_epoch_budget=common['epochs'],interrupted_utc=now())
            atomic_json(directory/'interrupted.json',interrupted)
            return interrupted
        final_train = evaluate(model,data['train_x'],data['train_y'],common['evaluation_batch_size'])
        final_val = evaluate(model,data['val_x'],data['val_y'],common['evaluation_batch_size'])
        final_test = None
        if cfg['run_kind']=='formal':
            # No test images/labels are parsed until the fixed final epoch.
            if 'test_x' not in data:
                test_x,test_y = load_test_data(data_dir)
                if len(test_y) != common['test_n']:
                    raise ValueError('Expected the complete official 10,000-image test split')
                data['test_x'] = normalized(test_x,data['mean'],data['std'],device)
                data['test_y'] = test_y.to(device)
            final_test = evaluate(model,data['test_x'],data['test_y'],common['evaluation_batch_size'])
        result = dict(base,status='completed',selected_epoch=common['epochs'],
                      train=final_train,validation=final_val,test=final_test,
                      selection_metric='fixed final epoch, no test-based selection',completed_utc=now())
        result['timing']['total_seconds'] = prior_seconds+time.perf_counter()-started
        atomic_json(directory/'results.json',result)
        if (directory/'interrupted.json').exists():
            (directory/'interrupted.json').unlink()
        return result
    except KeyboardInterrupt:
        atomic_json(directory/'interrupted.json', dict(status='interrupted', config=cfg,
                    last_checkpoint_epoch=last_checkpoint_epoch, interrupted_utc=now()))
        raise
    except Exception as error:
        atomic_json(directory/'failed.json',dict(status='failed',record_type='executed_run',pipeline=PIPELINE,
                    config=cfg,completed_epochs=completed,last_epoch_attempted=attempted_epoch,
                    optimizer_updates=updates,last_checkpoint_epoch=last_checkpoint_epoch,
                    resume_note='Resume rolls back to the last checkpoint and deterministically replays later epochs.',
                    error_type=type(error).__name__,error=str(error),
                    synthetic=expected_identity['synthetic'],failed_utc=now()))
        raise


def run_one(cfg, data, output, device, threads, **kwargs):
    """Serialize writers for one condition without stale-lock failures after a crash."""
    locks = Path(output)/'.locks'
    locks.mkdir(parents=True,exist_ok=True)
    with exclusive(locks/(cfg['run_id']+'.lock')):
        return _run_one(cfg,data,output,device,threads,**kwargs)


def parser():
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument('--kind',choices=['pilot','formal'],required=True)
    value.add_argument('--output',type=Path,required=True)
    value.add_argument('--panel',choices=['a','b','extension','all'],default='all')
    value.add_argument('--keeps',type=float,nargs='+',default=GRID)
    value.add_argument('--seeds',type=int,nargs='+')
    value.add_argument('--placements',choices=['all','first','last','none'],nargs='+',default=['all','first','last','none'])
    value.add_argument('--epochs',type=int,default=100)
    value.add_argument('--batch-size',type=int,default=256)
    value.add_argument('--lr',type=float,default=.01)
    value.add_argument('--lr-end',type=float,default=.001)
    value.add_argument('--max-norm',type=float,default=3.0)
    value.add_argument('--init-scale',type=float,default=.32)
    value.add_argument('--width-divisor',type=int,choices=[1,2,4,8,16,32],default=16,
                       help='Divide original Figure 9 width rules by this factor; extension width matches panel a.')
    value.add_argument('--checkpoint-every',type=int,default=10)
    value.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    value.add_argument('--threads',type=int,default=4)
    value.add_argument('--data-dir',type=Path,default=Path('data'))
    value.add_argument('--download',action='store_true')
    value.add_argument('--stop-after-epochs',type=int)
    value.add_argument('--timebox-seconds',type=float)
    value.add_argument('--resume',action='store_true')
    value.add_argument('--list',action='store_true')
    value.add_argument('--frozen',type=Path,help='A precommitted JSON protocol from the selected pilot, required for formal work.')
    return value


def main(argv=None):
    arguments = parser()
    args = arguments.parse_args(argv)
    try:
        common = protocol(args)
        if args.threads < 1 or args.checkpoint_every < 1 or (args.stop_after_epochs is not None and not 1 <= args.stop_after_epochs <= args.epochs):
            raise ValueError('Invalid threads or absolute stop epoch')
        if args.timebox_seconds is not None and (not math.isfinite(args.timebox_seconds) or args.timebox_seconds <= 0):
            raise ValueError('timebox_seconds must be finite and positive')
        if args.kind=='formal':
            if args.frozen is None or json.loads(args.frozen.read_text()) != common:
                raise ValueError('Formal runs require --frozen containing exactly the selected common protocol')
        seeds = args.seeds or ([2025] if args.kind=='pilot' else FORMAL_SEEDS)
        plan = make_plan(common,['a','b','extension'] if args.panel=='all' else [args.panel],
                         args.keeps,args.placements,seeds,args.kind)
        if args.list:
            print(json.dumps(plan,indent=2))
            return 0
        args.output.mkdir(parents=True,exist_ok=True)
        protocol_path = args.output/'protocol.json'
        if protocol_path.exists() and json.loads(protocol_path.read_text()) != common:
            raise ValueError('Output root already belongs to a different protocol; use a new output directory')
        atomic_json(protocol_path,common)
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
        torch.set_num_threads(args.threads)
        torch.use_deterministic_algorithms(True)
        if hasattr(torch.backends,'cudnn'):
            torch.backends.cudnn.benchmark=False
        device = torch.device(args.device)
        if device.type=='cuda' and not torch.cuda.is_available():
            raise ValueError('CUDA was requested but is unavailable')
        prepared = prepare(common,args.data_dir,device,args.download)
        for cfg in plan:
            run_one(cfg,prepared,args.output,device,args.threads,resume=args.resume,
                    stop_after_epochs=args.stop_after_epochs,timebox_seconds=args.timebox_seconds,
                    data_dir=args.data_dir,checkpoint_every=args.checkpoint_every)
        return 0
    except (OSError,ValueError) as error:
        arguments.error(str(error))


if __name__=='__main__':
    raise SystemExit(main())
