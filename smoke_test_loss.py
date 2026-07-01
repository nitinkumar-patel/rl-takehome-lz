"""
Smoke test for main.compute_loss: runs a real generate -> compute_loss -> backward()
pass on a tiny number of chains, to verify the GRPO loss works end-to-end on actual
hardware (requires a CUDA GPU with flash-attn installed; cannot run on this dev Mac).

Usage (on the GPU box): uv run python smoke_test_loss.py
"""
import torch
from types import SimpleNamespace

import llms
import main as grpo_main

device = "cuda"
model, tok = llms.get_llm_tokenizer("Qwen/Qwen2-0.5B-Instruct", device)
base_model, _ = llms.get_llm_tokenizer("Qwen/Qwen2-0.5B-Instruct", device)
args = SimpleNamespace(num_chains=4, max_prompt_length=64, max_completion_length=32,
                        temperature=0.9, kl_weight_beta=0.04, clamp_epsilon=0.2)

print("attn_implementation:", model.config._attn_implementation)

prompt = [{"role": "user", "content": "What is 2+2?"}]
prompt_text = tok.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
prompt_ids = tok(prompt_text, return_tensors="pt").input_ids.repeat(args.num_chains, 1).to(device)
attn = torch.ones_like(prompt_ids)
gen = model.generate(prompt_ids, attention_mask=attn, max_new_tokens=args.max_completion_length, do_sample=True)
completion_ids = gen[:, prompt_ids.size(1):]
full_attn = torch.ones_like(gen)
completion_mask = torch.ones_like(completion_ids)  # simplified: no EOS trimming for this smoke test
advantages = torch.randn(args.num_chains, device=device)  # fake advantages, just exercising shapes

loss, metrics = grpo_main.compute_loss(model, base_model, gen, prompt_ids, completion_ids,
                                        full_attn, completion_mask, advantages, args)
print("loss:", loss.item(), "requires_grad:", loss.requires_grad)
print("metrics:", metrics)
loss.backward()
print("backward() OK, sample grad norm:",
      next(p for p in model.parameters() if p.grad is not None).grad.norm().item())
