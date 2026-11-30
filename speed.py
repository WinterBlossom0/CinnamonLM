"""Step times and fused-kernel configurations on the current GPU: `python speed.py <arm> [<arm> ...]`.

Per arm: the compiled training step's wall time at the full batch and at half of it (one process's share of a 2-GPU
run), and the 15 slowest kernels per step. Then the attention kernels on strided and contiguous q, k, v. For the
Hyperloop, GRT, MeSH, Ouroboros, DCA, Mamba-3 and LOOM kernels that a named arm uses: GPU times over BLOCK_M, warps
and programs or splits, and the fastest setting of each (the CONFIGS entry for this GPU).
"""
from __future__ import annotations

import collections
import itertools
import sys
import time
from collections.abc import Callable

import torch
import triton.testing

import check
import train
import triton_kernels.dca as dca_kernel
from triton_kernels import (
    grt as grt_kernel,
)
from triton_kernels import (
    hyperloop as hyperloop_kernel,
)
from triton_kernels import (
    loom as loom_kernel,
)
from triton_kernels import (
    mamba as mamba_kernel,
)
from triton_kernels import (
    mesh as mesh_kernel,
)
from triton_kernels import (
    ouroboros as ouroboros_kernel,
)
from triton_kernels.attention import attention_backward, attention_forward

ROWS = train.BATCH_SIZE * train.CONTEXT_LENGTH
# BLOCK_M is a tl.dot dimension in every kernel, so a power of 2 and at least 16.
SWEEP_CONFIGS = [(block, warps) for block in (16, 32, 64, 128) for warps in (1, 2, 4)]
# BLOCK_M 128 is left out: each Ouroboros mlp backward kernel would need 68 KB of shared memory on sm_75 (limit 64 KB).
OUROBOROS_BLOCKS = (16, 32, 64)
OUROBOROS_WARPS = (1, 2, 4, 8)
OUROBOROS_PROGRAMS = 480
KERNELS = {"hyperloop": hyperloop_kernel, "grt": grt_kernel, "mesh": mesh_kernel}
MESH_PASSES = train.ARMS["mesh_x8"].passes
MESH_STEPS = MESH_PASSES + 1  # the first layer and each pass
MESH_SLOTS = MESH_PASSES + 3  # the paper's B = N_loop + 3 (App. E.2)
DISTINCT_BATCHES = 40


def wall_ms(function: Callable[[], object], repeats: int) -> float:
    for _ in range(3):
        function()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        function()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / repeats * 1e3


def gpu_ms(function: Callable[[], object]) -> float:
    # A kernel call takes microseconds, so a CUDA graph replay removes the Python dispatch time from the measurement.
    return triton.testing.do_bench_cudagraph(function, return_mode="median")


def step_times(arm: str, blocks: torch.Tensor) -> None:
    torch.manual_seed(0)
    torch._dynamo.reset()
    model = train.build_model(train.ARMS[arm], check.VOCAB_SIZE).cuda()
    compiled = torch.compile(model)
    optimizers = train.make_optimizers(model, train.ARMS[arm])
    for rows in (train.BATCH_SIZE, train.BATCH_SIZE // 2):
        batch_indices = itertools.cycle([*range(1, DISTINCT_BATCHES), 0])

        def step() -> None:
            index = next(batch_indices)
            batch = blocks[index * rows:(index + 1) * rows].long()
            compiled(input_ids=batch, labels=batch).loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            for optimizer in optimizers:
                optimizer.step()
            model.zero_grad(set_to_none=True)

        rounds = [wall_ms(step, 30) for _ in range(2)]
        print(f"{torch.cuda.get_device_name()} step {arm} batch {rows}: "
              + " / ".join(f"{value:.1f}" for value in rounds) + " ms", flush=True)
        kernel_profile(arm, rows, step)


def kernel_profile(arm: str, rows: int, step: Callable[[], None], steps: int = 3) -> None:
    """GPU time per step of the 15 slowest kernels, from torch.profiler over a few steps."""
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as profiler:
        for _ in range(steps):
            step()
        torch.cuda.synchronize()
    totals, counts = collections.Counter(), collections.Counter()
    for event in profiler.events():
        if event.device_type == torch.autograd.DeviceType.CUDA:
            totals[event.name] += event.device_time / steps / 1e3
            counts[event.name] += 1
    print(f"{torch.cuda.get_device_name()} profile {arm} batch {rows}: GPU {sum(totals.values()):.2f} ms per step",
          flush=True)
    for name, value in totals.most_common(15):
        print(f"    {value:8.3f} ms  x{counts[name] // steps:4d}  {name[:100]}", flush=True)


def kernel_calls() -> dict[str, tuple[str, Callable[[], object]]]:
    """Each timed call by name, with the kernel module whose BLOCK_M and WARPS it reads."""
    width, streams, slots = train.HIDDEN_SIZE, train.HYPERLOOP_STREAMS, MESH_SLOTS
    flat = torch.randn(ROWS, streams * width, device="cuda")
    weight = torch.randn(3 * streams, streams * width, device="cuda") * 0.1
    gate, bias, norm = (torch.ones(3 * streams, device="cuda"), torch.zeros(3 * streams, device="cuda"),
                        torch.ones(streams * width, device="cuda"))
    grads = (torch.randn(ROWS, width, device="cuda"), torch.randn(ROWS, streams, device="cuda"),
             torch.randn(ROWS, streams, device="cuda"))
    state, output, normed = (torch.randn(ROWS, width, device="cuda") for _ in range(3))
    gains = (torch.ones(width, device="cuda"), torch.ones(2 * width, device="cuda"))
    gate_hidden_weight, gate_out_weight, gate_out_bias = (
        torch.randn(width, 2 * width, device="cuda") * 0.1, torch.randn(width, width, device="cuda") * 0.1,
        torch.full((width,), train.GRT_GATE_BIAS_INIT, device="cuda"))
    gate_noise = torch.randn(ROWS, device="cuda") * train.GRT_NOISE_STD
    eps = train.LAYER_NORM_EPS
    kept = [torch.randn(ROWS, width, device="cuda") for _ in range(MESH_STEPS)]
    writes = [torch.softmax(torch.randn(ROWS, slots, device="cuda"), -1) for _ in range(MESH_STEPS)]
    read = torch.softmax(torch.randn(ROWS, slots, device="cuda"), -1)
    router_weight = torch.randn(2 * slots, width, device="cuda") * 0.1
    router_bias = torch.zeros(2 * slots, device="cuda")
    mesh_steps = []
    for count in range(1, MESH_STEPS + 1):
        has_next = count < MESH_STEPS
        outputs = mesh_kernel.mesh_step(state, kept[:count], writes[:count], read, router_weight, router_bias, slots,
                                        has_next)
        grad_slots = torch.randn(ROWS if has_next else 0, slots, device="cuda")
        mesh_steps.append((count, has_next, outputs, grad_slots))

    def mesh_forward() -> None:
        for count, has_next, _, _ in mesh_steps:
            mesh_kernel.mesh_step(state, kept[:count], writes[:count], read, router_weight, router_bias, slots,
                                  has_next)

    def mesh_backward() -> None:
        for count, has_next, outputs, grad_slots in mesh_steps:
            mesh_kernel.mesh_step_backward(state, kept[:count], writes[:count], read, router_weight, *outputs, state,
                                           grad_slots, grad_slots, slots, has_next)

    grt_weights = (*gains, gate_hidden_weight, gate_out_weight, gate_out_bias)
    return {
        "hyperloop forward": ("hyperloop", lambda: hyperloop_kernel.hyperloop_read(flat, weight, gate, bias, norm,
                                                                                   streams, train.RMS_NORM_EPS)),
        "hyperloop backward": ("hyperloop", lambda: hyperloop_kernel.hyperloop_read_backward(
            flat, weight, gate, bias, norm, *grads, streams, train.RMS_NORM_EPS)),
        "grt forward": ("grt", lambda: grt_kernel.grt_update(state, output, normed, *grt_weights, eps, gate_noise)),
        "grt backward": ("grt", lambda: grt_kernel.grt_update_backward(state, output, normed, *grt_weights, state, eps,
                                                                       gate_noise)),
        "mesh forward": ("mesh", mesh_forward),
        "mesh backward": ("mesh", mesh_backward),
    }


def kernel_configs() -> None:
    calls = kernel_calls()
    times = {name: {} for name in calls}
    device = torch.cuda.get_device_name()
    for block, warps in SWEEP_CONFIGS:
        for module in KERNELS.values():
            module.BLOCK_M, module.WARPS = block, warps
        for name, (_, function) in calls.items():
            times[name][block, warps] = gpu_ms(function)
        print(f"{device} BLOCK_M {block:3d} warps {warps}: "
              + "  ".join(f"{name} {times[name][block, warps]:.4f}" for name in calls) + " ms", flush=True)
    for name, by_config in times.items():
        (block, warps), best = min(by_config.items(), key=lambda item: item[1])
        print(f"{device} fastest {name}: BLOCK_M {block} warps {warps} ({best:.4f} ms)", flush=True)
    # Forward and backward of one module share its BLOCK_M and WARPS, so their sum decides the setting.
    for kernel in KERNELS:
        names = [name for name, (owner, _) in calls.items() if owner == kernel]
        (block, warps), best = min(((config, sum(times[name][config] for name in names)) for config in SWEEP_CONFIGS),
                                   key=lambda item: item[1])
        print(f"{device} fastest {kernel} forward + backward: BLOCK_M {block} warps {warps} ({best:.4f} ms)",
              flush=True)


def ouroboros_calls() -> dict[str, tuple[Callable[[], object], Callable[[], object]]]:
    """The forward and the backward op of each Ouroboros kernel on check.py's off-init inputs."""
    calls = {}
    cases = check.ouroboros_kernel_cases(torch.device("cuda"), train.BATCH_SIZE, train.CONTEXT_LENGTH, True,
                                         torch.Generator().manual_seed(0))
    for name, op, _, tensors, others in cases:
        if "xIELU" in name:
            continue  # the same kernels as gelu_new's
        with torch.no_grad():
            outputs = op(*tensors, *others)
        outputs = outputs if isinstance(outputs, tuple) else (outputs,)
        grads = [torch.randn_like(output) for output in outputs]
        if name == "out":
            inputs = [tensors[0], *tensors[2:]]  # the out backward takes no hidden
        elif name in ("mlp", "style"):
            # These backwards also take the activations that the forward saves.
            saving = getattr(ouroboros_kernel, f"ouroboros_{name}_saving")
            with torch.no_grad():
                inputs = [*tensors, *saving(*tensors, *others)[1:]]
        else:
            inputs = tensors
        scalars = [others[0], *others[2:]] if name == "qkv" else others  # the qkv backward takes no num_heads
        backward_op = getattr(ouroboros_kernel, f"ouroboros_{name}_backward")
        calls[name] = (lambda op=op, tensors=tensors, others=others: op(*tensors, *others),
                       lambda op=backward_op, args=(*inputs, *grads, *scalars): op(*args))
        if name in ("qkv", "out", "mlp"):
            calls[f"{name} mixed"] = mixed_calls(name, op, backward_op, others, scalars)
        if name == "qkv":
            calls["qkv mixed split"] = mixed_calls(name, op, backward_op, others, scalars, split=True)
            calls["qkv mixed extra"] = mixed_calls(name, ouroboros_kernel.ouroboros_qkv_extra, backward_op, others,
                                                   scalars, split=True, extra=True)
    return calls


def mixed_calls(name: str, op: Callable, backward_op: Callable, others: list, scalars: list, split: bool = False,
                extra: bool = False) -> tuple[Callable[[], object], Callable[[], object]]:
    """The forward and backward op of one kernel with the mixture's experts, MIXTURE_TOP_K per token; split: qkv with
    separate q, k and v inputs; extra: with the extra outputs of Mamba-3 too."""
    mixed = {case[0]: case for case in check.ouroboros_kernel_cases(
        torch.device("cuda"), train.BATCH_SIZE, train.CONTEXT_LENGTH, True, torch.Generator().manual_seed(0), True)}
    _, _, _, values, (experts,) = mixed[f"{name} mixed"]
    *tensors, weights = values
    tensors = [tensor.contiguous() for tensor in check.expert_kernel_inputs(name, tensors)]
    routing = dict(zip(("slots", "block_pairs", "weights"),
                       ouroboros_kernel.group_tokens(experts, weights, check.MIXTURE_EXPERTS)))
    if split:
        hidden, style, ln_weight, ln_bias, *rest = tensors
        tensors = [hidden, style, ln_weight.repeat(3), ln_bias.repeat(3), *rest]
        routing |= {"key_hidden": torch.randn_like(hidden), "value_hidden": torch.randn_like(hidden)}
    if extra:
        routing["extra_weight"] = torch.randn(mamba_kernel.EXTRA, train.HIDDEN_SIZE, device="cuda")
    with torch.no_grad():
        outputs = op(*tensors, *others, **routing)
    outputs = outputs if isinstance(outputs, tuple) else (outputs,)
    grads = [torch.randn_like(output) for output in outputs]
    backward_routing = dict(routing)
    if extra:
        backward_routing["grad_extra"] = grads.pop()
    if name == "out":
        inputs = [tensors[0], *tensors[2:]]
    elif name == "mlp":
        with torch.no_grad():
            inputs = [*tensors, *ouroboros_kernel.ouroboros_mlp_saving(*tensors, *others, **routing)[1:]]
    else:
        inputs = tensors
    return (lambda: op(*tensors, *others, **routing),
            lambda: backward_op(*inputs, *grads, *scalars, **backward_routing))


def time_ouroboros_direction(device: str, kernel: str, directions: dict, direction: str,
                             function: Callable[[], object]) -> None:
    """Times one direction over block and warps (then backward programs) and leaves its fastest setting in place."""
    times = {}
    backward = direction != "forward"
    # With experts, a block is one group_tokens block.
    blocks = (ouroboros_kernel.GROUP_BLOCK,) if "mixed" in kernel else OUROBOROS_BLOCKS
    for block, warps in itertools.product(blocks, OUROBOROS_WARPS):
        setting = (block, warps, OUROBOROS_PROGRAMS) if backward else (block, warps)
        directions[direction] = setting
        times[setting] = gpu_ms(function)
        print(f"{device} ouroboros {kernel} {direction} {setting}: {times[setting]:.4f} ms", flush=True)
    if backward:
        block, warps, _ = min(times, key=times.get)
        for programs in (240, 960, 1920):
            setting = (block, warps, programs)
            directions[direction] = setting
            times[setting] = gpu_ms(function)
            print(f"{device} ouroboros {kernel} {direction} {setting}: {times[setting]:.4f} ms", flush=True)
    directions[direction] = min(times, key=times.get)
    print(f"{device} fastest ouroboros {kernel} {direction}: {directions[direction]} "
          f"({times[directions[direction]]:.4f} ms)", flush=True)


def ouroboros_configs() -> None:
    table = ouroboros_kernel.CONFIGS.setdefault(torch.cuda.get_device_capability(torch.device("cuda")),
                                                {kernel: dict(directions)
                                                 for kernel, directions in ouroboros_kernel.DEFAULT.items()})
    device = torch.cuda.get_device_name()
    calls = ouroboros_calls()
    for kernel, directions in table.items():
        forward_call, backward_call = calls[kernel]
        # A later direction (the second mlp backward kernel) is timed with the earlier ones at their fastest.
        for direction in list(directions):
            function = forward_call if direction == "forward" else backward_call
            time_ouroboros_direction(device, kernel, directions, direction, function)
    print(f"{device} ouroboros CONFIGS entry: {table}", flush=True)


def dca_configs() -> None:
    """Times the DCA read kernel, summed over reads of 2, 5 and 9 entries (the loop's range), over its settings."""
    table = dca_kernel.CONFIGS.setdefault(torch.cuda.get_device_capability(), dict(dca_kernel.DEFAULT))
    device, width = torch.cuda.get_device_name(), train.HIDDEN_SIZE
    cases = []
    for count in (2, 5, 9):
        entries = [torch.randn(ROWS, width, device="cuda") for _ in range(count)]
        parameters = [1 + 0.1 * torch.randn(3, count, width, device="cuda"), torch.randn(3, width, device="cuda") * 0.1,
                      1 + 0.1 * torch.randn(3, width, device="cuda"), torch.randn(3, width, device="cuda") * 0.1]
        grads = [torch.randn(ROWS, width, device="cuda") for _ in range(3)]
        cases.append((entries, parameters, grads))
    eps = train.LAYER_NORM_EPS
    functions = {"forward": lambda: [dca_kernel.grn_read(entries, *parameters, eps)
                                     for entries, parameters, _ in cases],
                 "backward": lambda: [dca_kernel.grn_read_backward(entries, *parameters, grads, eps)
                                      for entries, parameters, grads in cases]}
    for direction, function in functions.items():
        times = {}
        for block, warps in itertools.product((16, 32, 64), (1, 2, 4)):
            table[direction] = (block, warps, *table[direction][2:])
            times[table[direction]] = gpu_ms(function)
        if direction == "backward":
            block, warps, _ = min(times, key=times.get)
            for programs in (240, 960, 1920):
                table[direction] = (block, warps, programs)
                times[table[direction]] = gpu_ms(function)
        table[direction] = min(times, key=times.get)
        print(f"{device} fastest dca {direction}: {table[direction]} ({times[table[direction]]:.4f} ms)", flush=True)
    print(f"{device} dca CONFIGS entry: {table}", flush=True)


def mamba_configs() -> None:
    """Times the Mamba-3 scan kernels at the full batch over the sequences per program and the warps."""
    table = mamba_kernel.CONFIGS.setdefault(torch.cuda.get_device_capability(), dict(mamba_kernel.DEFAULT))
    device, shape = torch.cuda.get_device_name(), (train.BATCH_SIZE, train.NUM_HEADS, train.CONTEXT_LENGTH, 4)
    inputs = [*(torch.randn(*shape, device="cuda") for _ in range(3)),
              torch.randn(ROWS, mamba_kernel.EXTRA, device="cuda"), *(torch.ones(16, device="cuda") for _ in range(2)),
              *(torch.ones(4, 1, 16, device="cuda") for _ in range(2)), torch.ones(4, device="cuda"),
              torch.full((4,), -2.0, device="cuda")]
    _, states = mamba_kernel.mamba_scan_saving(*inputs)
    grad = torch.randn(*shape, device="cuda")
    functions = {"forward": lambda: mamba_kernel.mamba_scan_saving(*inputs),
                 "backward": lambda: mamba_kernel.mamba_scan_backward(*inputs, states, grad)}
    for direction, function in functions.items():
        times = {}
        for block, warps in itertools.product((1, 2, 4, 8), (1, 2, 4)):
            table[direction] = (block, warps)
            times[table[direction]] = gpu_ms(function)
            print(f"{device} mamba {direction} {table[direction]}: {times[table[direction]]:.4f} ms", flush=True)
        table[direction] = min(times, key=times.get)
        print(f"{device} fastest mamba {direction}: {table[direction]} ({times[table[direction]]:.4f} ms)", flush=True)
    print(f"{device} mamba CONFIGS entry: {table}", flush=True)


def loom_calls() -> dict[str, Callable[[], object]]:
    """The four LOOM ops at the full batch, off init, keyed by their loom_kernel.CONFIGS direction."""
    rows, width, routed, top_k = ROWS, train.HIDDEN_SIZE, train.LOOM_ROUTED_EXPERTS, train.LOOM_ROUTED_TOP_K
    experts = routed + train.LOOM_SHARED_EXPERTS
    generator = torch.Generator(device="cuda").manual_seed(0)
    tokens = torch.randn(rows, width, device="cuda", generator=generator)
    router = torch.randn(routed, width, device="cuda", generator=generator) * 0.5
    bias = torch.zeros(routed, device="cuda")
    chosen, weights, _ = loom_kernel.loom_route(tokens, router, bias, top_k)
    shared = torch.arange(routed, experts, device="cuda", dtype=torch.int32).expand(rows, -1)
    slot_expert = torch.cat([chosen, shared], -1)
    slot_weight = torch.cat([weights, torch.ones(rows, train.LOOM_SHARED_EXPERTS, device="cuda")], -1)
    parameters = [torch.randn(experts * train.LOOM_EXPERT_WIDTH, width, device="cuda") * 0.3,
                  torch.zeros(experts * train.LOOM_EXPERT_WIDTH, device="cuda"),
                  torch.randn(width, experts * train.LOOM_EXPERT_WIDTH, device="cuda") * 0.3,
                  torch.zeros(experts, width, device="cuda")]
    _, order, offsets, counts = loom_kernel.loom_experts_saving(tokens, slot_expert, slot_weight, *parameters)
    grad_weights, grad_out = torch.randn_like(weights), torch.randn_like(tokens)
    return {
        "route": lambda: loom_kernel.loom_route(tokens, router, bias, top_k),
        "route_backward": lambda: loom_kernel.loom_route_backward(tokens, router, chosen, grad_weights),
        "forward": lambda: loom_kernel.loom_experts_saving(tokens, slot_expert, slot_weight, *parameters),
        "backward": lambda: loom_kernel.loom_experts_backward(tokens, slot_expert, slot_weight, *parameters, order,
                                                              offsets, counts, grad_out),
    }


def loom_configs() -> None:
    table = loom_kernel.CONFIGS.setdefault(torch.cuda.get_device_capability(), dict(loom_kernel.DEFAULT))
    device = torch.cuda.get_device_name()
    # The third entry: splits per expert of the expert ops, programs of the router backward, unused for the router.
    third = {"route": (0,), "route_backward": (240, 480, 960), "forward": (64, 128, 256), "backward": (64, 128, 256)}
    for direction, function in loom_calls().items():
        times = {}
        for block, warps in itertools.product((16, 32, 64, 128), (1, 2, 4)):
            table[direction] = (block, warps, table[direction][2])
            times[table[direction]] = gpu_ms(function)
        block, warps, _ = min(times, key=times.get)
        for value in third[direction]:
            table[direction] = (block, warps, value)
            times[table[direction]] = gpu_ms(function)
        table[direction] = min(times, key=times.get)
        print(f"{device} fastest loom {direction}: {table[direction]} ({times[table[direction]]:.4f} ms)", flush=True)
    print(f"{device} loom CONFIGS entry: {table}", flush=True)


def attention_layout() -> None:
    """Forward and backward attention GPU time at the full batch for both q, k, v layouts, global and local window."""
    batch, length, heads, width = train.BATCH_SIZE, train.CONTEXT_LENGTH, train.NUM_HEADS, train.HIDDEN_SIZE
    head_dim = width // heads
    qkv = torch.randn(batch, length, 3 * width, device="cuda")
    grad = torch.randn(batch, heads, length, head_dim, device="cuda")
    strided = [part.view(batch, length, heads, head_dim).transpose(1, 2) for part in qkv.split(width, dim=-1)]
    contiguous = [part.contiguous() for part in strided]
    device = torch.cuda.get_device_name()
    copy_ms = gpu_ms(lambda: [part.contiguous() for part in strided])
    print(f"{device} attention copy of q, k, v to contiguous heads: {copy_ms:.3f} ms", flush=True)
    for window in (length, train.WINDOW_SIZE):
        for layout, (query, key, value) in (("strided", strided), ("contiguous", contiguous)):
            out, lse = attention_forward(query, key, value, window)
            forward = gpu_ms(lambda: attention_forward(query, key, value, window))
            backward = gpu_ms(lambda: attention_backward(query, key, value, out, lse, grad, window))
            print(f"{device} attention window {window} {layout}: forward {forward:.3f} ms, backward {backward:.3f} ms",
                  flush=True)


def main() -> None:
    blocks = train.to_blocks(train.load_packed("validation")).cuda()
    arms = sys.argv[1:]
    for arm in arms:
        step_times(arm, blocks)
    attention_layout()
    loops = {train.ARMS[arm].loop for arm in arms}
    if loops & set(KERNELS):
        kernel_configs()
    if loops & set(check.OUROBOROS_LOOPS):
        ouroboros_configs()
    if "ouroboros_mixture_dca" in loops:
        dca_configs()
    if any(train.ARMS[arm].mamba3 for arm in arms):
        mamba_configs()
    if "loom" in loops:
        loom_configs()


if __name__ == "__main__":
    main()
