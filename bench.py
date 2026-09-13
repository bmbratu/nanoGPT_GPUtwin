"""
A much shorter version of train.py for benchmarking
"""
import os
from contextlib import nullcontext
import numpy as np
import time
import torch
from model import GPTConfig, GPT

# -----------------------------------------------------------------------------
batch_size = 8
block_size = 1024
seed = 1337
device = 'cuda' # examples: 'cpu', 'cuda', 'cuda:0', 'cuda:1', etc.
dtype = 'bfloat16' # 'float32' or 'bfloat16' or 'float16'
compile = True # use PyTorch 2.0 to compile the model to be faster
capture = False # set True to record GPU power/latency metrics with gpu_twin
capture_dir = 'gpu_twin/captures'
capture_nvml_hz = 30
exec(open('configurator.py').read()) # overrides from command line or config file
# -----------------------------------------------------------------------------

torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.backends.cuda.matmul.allow_tf32 = True # allow tf32 on matmul
torch.backends.cudnn.allow_tf32 = True # allow tf32 on cudnn
device_type = 'cuda' if 'cuda' in device else 'cpu' # for later use in torch.autocast
ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
ctx = nullcontext() if device_type == 'cpu' else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

# data loading init
real_data = True
if real_data:
    dataset = 'openwebtext'
    data_dir = os.path.join('data', dataset)
    train_data = np.memmap(os.path.join(data_dir, 'train.bin'), dtype=np.uint16, mode='r')
    def get_batch(split):
        data = train_data # note ignore split in benchmarking script
        ix = torch.randint(len(data) - block_size, (batch_size,))
        x = torch.stack([torch.from_numpy((data[i:i+block_size]).astype(np.int64)) for i in ix])
        y = torch.stack([torch.from_numpy((data[i+1:i+1+block_size]).astype(np.int64)) for i in ix])
        x, y = x.to(device), y.to(device)
        return x, y
else:
    # alternatively, if fixed data is desired to not care about data loading
    x = torch.randint(50257, (batch_size, block_size), device=device)
    y = torch.randint(50257, (batch_size, block_size), device=device)
    get_batch = lambda split: (x, y)

# model init
gptconf = GPTConfig(
    block_size = block_size, # how far back does the model look? i.e. context size
    n_layer = 12, n_head = 12, n_embd = 768, # size of the model
    dropout = 0, # for determinism
)
model = GPT(gptconf)
model.to(device)

optimizer = model.configure_optimizers(weight_decay=1e-2, learning_rate=1e-4, betas=(0.9, 0.95))

if compile:
    print("Compiling model...")
    model = torch.compile(model) # pytorch 2.0

run_capture = None
if capture:
    from gpu_twin.instrument import RunCapture
    run_capture = RunCapture(
        out_dir=capture_dir,
        device=device,
        nvml_poll_hz=capture_nvml_hz,
        run_config=dict(
            script='bench.py',
            model_config=dict(
                n_layer=gptconf.n_layer, n_head=gptconf.n_head, n_embd=gptconf.n_embd,
                block_size=gptconf.block_size, dropout=gptconf.dropout, vocab_size=gptconf.vocab_size,
            ),
            workload_config=dict(
                batch_size=batch_size, dtype=dtype, compile=compile,
                allow_tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                allow_tf32_cudnn=torch.backends.cudnn.allow_tf32,
                real_data=real_data, device=device, seed=seed,
            ),
        ),
    )
    run_capture.start()

def iter_ctx(iter_num, is_warmup):
    return run_capture.iteration(iter_num, is_warmup) if run_capture is not None else nullcontext()

def phase_ctx(name):
    return run_capture.phase(name) if run_capture is not None else nullcontext()

profile = False # use pytorch profiler, or just simple benchmarking?
if profile:
    # useful docs on pytorch profiler:
    # - tutorial https://pytorch.org/tutorials/intermediate/tensorboard_profiler_tutorial.html
    # - api https://pytorch.org/docs/stable/profiler.html#torch.profiler.profile
    wait, warmup, active = 5, 5, 5
    num_steps = wait + warmup + active
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        schedule=torch.profiler.schedule(wait=wait, warmup=warmup, active=active, repeat=1),
        on_trace_ready=torch.profiler.tensorboard_trace_handler('./bench_log'),
        record_shapes=True,
        profile_memory=True,
        with_stack=True, # incurs an additional overhead, disable if not needed
        with_flops=True,
        with_modules=False, # only for torchscript models atm
    ) as prof:

        for k in range(num_steps):
            X, Y = get_batch('train')
            with ctx:
                logits, loss = model(X, Y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            lossf = loss.item()
            print(f"{k}/{num_steps} loss: {lossf:.4f}")

            prof.step() # notify the profiler at end of each step

else:

    # simple benchmarking
    torch.cuda.synchronize()
    for stage, num_steps in enumerate([10, 20]): # burnin, then benchmark
        t0 = time.time()
        for k in range(num_steps):
            iter_num = k if stage == 0 else 10 + k
            with iter_ctx(iter_num, is_warmup=(stage == 0)):
                if run_capture is not None and compile and stage == 0 and k == 0:
                    run_capture.event('compile_triggered', iter_num=iter_num)
                with phase_ctx('data_load'):
                    X, Y = get_batch('train')
                with phase_ctx('forward'), ctx:
                    logits, loss = model(X, Y)
                with phase_ctx('zero_grad'):
                    optimizer.zero_grad(set_to_none=True)
                with phase_ctx('backward'):
                    loss.backward()
                with phase_ctx('optimizer_step'):
                    optimizer.step()
                lossf = loss.item()
                if run_capture is not None:
                    run_capture.record_scalar('loss', lossf)
                    run_capture.record_scalar('lr', optimizer.param_groups[0]['lr'])
                print(f"{k}/{num_steps} loss: {lossf:.4f}")
        torch.cuda.synchronize()
        t1 = time.time()
        if stage == 1:
            print(f"time per iteration: {(t1-t0)/num_steps*1000:.4f}ms")

    if run_capture is not None:
        run_id, run_dir = run_capture.stop_and_write()
        print(f"gpu_twin capture written to {run_dir} (run_id={run_id})")
