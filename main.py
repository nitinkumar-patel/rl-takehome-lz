"""
Implementation of GRPO, DeepSeek style training without external libraries 
"""
import os
import json
import torch
import argparse
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm
from collections import defaultdict
from transformers import PreTrainedModel, PreTrainedTokenizerBase, GenerationConfig, AutoModelForCausalLM

import llms
import utils
import evaluator
import rl_datasets

def eval_on_test_set(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    test_loader: rl_datasets.DataLoader,
    eval_class: evaluator.RewardEvaluator,
    device: str,
    args: argparse.Namespace,
    round_num: int
) -> tuple[dict[str, float], float]:
    """
    Evaluate model performance on test set.
    
    Args:
        model: The model to evaluate
        tokenizer: Tokenizer for the model
        test_loader: DataLoader for test set
        eval_class: Evaluator for computing rewards
        device: Device to run on
        args: Training arguments
        round_num: Current training round number
        
    Returns:
        total_scores: Dictionary of average metrics
        accuracy: Accuracy on test set
    """
    print("Running evaluation on test set...")

    model.eval()  # Set model to evaluation mode

    # Track metrics across all test examples
    total_scores = defaultdict(float)
    num_examples = 0
    total_accuracy = 0.0

    # Create log file for this evaluation round
    log_file = os.path.join(args.output_dir, f'eval_metrics_{round_num}.txt')
    test_loader.reset()

    with open(log_file, 'w') as f, torch.inference_mode():
        # Run through test set
        for question, answer in tqdm(test_loader, desc="Evaluating on test set"):
            # Generate completions using same function as training
            _, _, _, _, completions_text, _ = generate_completions(
                model, tokenizer, question, device, args
            )
            
            # Score completions using evaluator
            mock_prompts = [[{'content': question}]] * len(completions_text)
            mock_completions = [[{'content': completion}] for completion in completions_text]
            # Make answer array same length as completions
            answers = [answer] * len(completions_text)
            rewards_per_func, metrics = eval_class.compute_rewards(
                prompts=mock_prompts,
                completions=mock_completions, 
                answer=answers,
                device=device
            )
            
            # Track accuracy and accumulate metrics
            total_accuracy += metrics['accuracy']
                
            for k, v in metrics.items():
                total_scores[k] += v
            num_examples += 1

            # Log this example
            f.write("\n" + "="*50 + "\n")
            f.write(f"Q# {num_examples}\n")
            f.write(f"Question: {question}\n")
            f.write(f"Response: {completions_text[0]}\n") # Log first completion
            f.write(f"Ground Truth: {answer}\n")
            f.write("Metrics:\n")
            for metric, value in metrics.items():
                f.write(f"{metric}: {value}\n")
            f.write(f"Total Score: {rewards_per_func.sum().item()}\n")


    model.train()  # Restore training mode

    # Calculate averages
    avg_scores = {k: v/num_examples for k,v in total_scores.items()}
    accuracy = total_accuracy / num_examples * 100

    # Save metrics
    metrics_path = os.path.join(args.output_dir, f'eval_metrics_{round_num}.json')
    with open(metrics_path, 'w') as f:
        json.dump({**avg_scores, 'accuracy': accuracy}, f, indent=4)

    if args.verbose:
        print("\nEvaluation Results:")
        print("-" * 20)
        print(f"Accuracy: {accuracy:.2f}%")
        for metric, value in avg_scores.items():
            print(f"{metric:15s}: {value:.4f}")
        print("-" * 20)

    return avg_scores, accuracy

def generate_completions(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase, 
    question: str,
    device: str,
    args: argparse.Namespace
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[str], str]:
    """
    Generate multiple completion sequences for a given prompt using a language model.
    
    Args:
        model: The language model to use for generation
        tokenizer: Tokenizer corresponding to the model
        question: The input question/prompt to generate completions for
        device: Device to run generation on ('cpu' or 'cuda')
        args: Namespace containing generation parameters
        
    Returns:
        prompt_completion_ids: Tensor containing the full sequence of prompt + completion token IDs
        prompt_ids: Tensor containing just the prompt token IDs
        completion_ids: Tensor containing just the completion token IDs
        attention_mask: Attention mask tensor for the full sequence
        completions_text: List of decoded completion texts
        prompt_text: The full formatted prompt text
    """
    # 1. Prepare prompting
    prompt = [
        {'role': 'system', 'content': train_loader.pre_prompt},
        {'role': 'user', 'content': question}
    ]
    prompt_text = tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
    prompt_inputs = tokenizer(prompt_text, return_tensors="pt", padding=True, padding_side="left", add_special_tokens=False)
    prompt_ids, prompt_mask = prompt_inputs["input_ids"], prompt_inputs["attention_mask"]

    # Truncate prompt to max length and repeat for number of generations
    prompt_ids = prompt_ids[:, -args.max_prompt_length:]
    prompt_mask = prompt_mask[:, -args.max_prompt_length:]
    
    # Repeat for number of chains/generations
    prompt_ids = prompt_ids.repeat(args.num_chains, 1)
    prompt_mask = prompt_mask.repeat(args.num_chains, 1)

    # Move tensors to device
    prompt_ids = prompt_ids.to(device)
    prompt_mask = prompt_mask.to(device)

    # Set up generation config
    generation_config = GenerationConfig(
        max_new_tokens=args.max_completion_length,
        do_sample=True, 
        temperature=args.temperature,
        pad_token_id=tokenizer.pad_token_id
    )

    # Generate completions
    prompt_completion_ids = model.generate(
        prompt_ids,
        attention_mask=prompt_mask,
        generation_config=generation_config
    )

    # Extract completion ids
    prompt_length = prompt_ids.size(1)
    prompt_ids = prompt_completion_ids[:, :prompt_length]
    completion_ids = prompt_completion_ids[:, prompt_length:]

    # Do masking 
    is_eos = completion_ids == tokenizer.eos_token_id
    eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
    eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
    sequence_indices = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
    completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()

    attention_mask = torch.cat([prompt_mask, completion_mask], dim=1)

    # Decode completions
    completions_text = tokenizer.batch_decode(completion_ids, skip_special_tokens=True)

    return prompt_completion_ids, prompt_ids, completion_ids, attention_mask, completions_text, prompt_text
    
def score_completions(
    completions_text: list[str],
    question: str,
    answer: str,
    eval_class: evaluator.RewardEvaluator,
    device: str,
    args: argparse.Namespace
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, float], dict]:
    """
    Score model completions and compute advantages for training.
    
    Args:
        completions_text: List of generated completion strings
        question: Original input question/prompt
        answer: Ground truth answer
        eval_class: Evaluator class for computing rewards
        device: Device to place tensors on
        args: Training arguments
        
    Returns:
        rewards: Raw reward scores for each completion
        advantages: Computed advantages for policy gradient
        rewards_per_func: Rewards broken down by individual reward functions
        metrics: Dictionary of aggregated metrics
        log_data: Dictionary containing detailed generation and scoring data
    """
    # Build log data dictionary
    log_data = {
        'prompt': {
            'text': question,
            'answer': answer
        },
        'generations': []
    }

    # Format inputs as expected by evaluator
    mock_prompts = [[{'content': question}]] * len(completions_text)
    mock_completions = [[{'content': completion}] for completion in completions_text]
    answers = [answer] * len(completions_text)
    
    # Get rewards and metrics from evaluator
    rewards_per_func, metrics = eval_class.compute_rewards(
        prompts=mock_prompts,
        completions=mock_completions,
        answer=answers,
        device=device
    )
    rewards = rewards_per_func.sum(dim=1)

    # Store generation data
    for i, (completion, reward_scores) in enumerate(zip(completions_text, rewards_per_func)):
        generation_data = {
            'response': completion,
            'scores': {
                **eval_class.get_reward_breakdown(reward_scores),
                'total_reward': rewards[i].item()
            }
        }
        log_data['generations'].append(generation_data)

    # Compute advantages
    mean_grouped_rewards = rewards.view(-1, args.num_chains).mean(dim=1)
    std_grouped_rewards = rewards.view(-1, args.num_chains).std(dim=1)

    mean_grouped_rewards = mean_grouped_rewards.repeat_interleave(args.num_chains, dim=0)
    std_grouped_rewards = std_grouped_rewards.repeat_interleave(args.num_chains, dim=0)

    advantages = (rewards - mean_grouped_rewards) / (std_grouped_rewards + 1e-4)
    metrics["reward_std"] = std_grouped_rewards.mean().item()

    # Store summary statistics
    log_data['summary_stats'] = {
        'mean_rewards_per_group': mean_grouped_rewards.tolist(),
        'std_rewards_per_group': std_grouped_rewards.tolist(),
        'advantages': advantages.tolist()
    }

    return rewards, advantages, rewards_per_func, metrics, log_data

def compute_loss(
    model: PreTrainedModel,
    base_model: PreTrainedModel, 
    prompt_completion_ids: torch.Tensor,
    prompt_ids: torch.Tensor,
    completion_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    completion_mask: torch.Tensor,
    advantages: torch.Tensor,
    args: argparse.Namespace
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Compute the GRPO loss between current and base model.
    
    Args:
        model: The current model being trained
        base_model: The reference model to compare against
        prompt_completion_ids: Combined prompt and completion token IDs
        prompt_ids: Token IDs for just the prompt
        completion_ids: Token IDs for just the completion
        attention_mask: Attention mask for the full sequence
        completion_mask: Mask indicating which tokens are from the completion
        advantages: Advantage values for each sequence
        args: Training arguments
        
    Returns:
        loss: The computed GRPO loss
        metrics: Dictionary containing additional metrics (response length and kl divergence)
    """
    # Per-token log probs under the policy currently being trained (grad-enabled).
    per_token_logps = utils.get_per_token_logps(
        model, prompt_completion_ids, attention_mask,
        logits_to_keep=completion_ids.size(1)
    )

    # Per-token log probs under the frozen reference model — no grad needed, it's a constant for this loss.
    # base_model may live on a different device than model (DDP mode puts policy+reference on
    # separate GPUs), so hop tensors over and bring the result back; this is a no-op .to() when
    # they already share a device (single-GPU mode).
    with torch.inference_mode():
        ref_per_token_logps = utils.get_per_token_logps(
            base_model,
            prompt_completion_ids.to(base_model.device),
            attention_mask.to(base_model.device),
            logits_to_keep=completion_ids.size(1)
        )
        ref_per_token_logps = ref_per_token_logps.to(per_token_logps.device)

    # Per-token KL divergence, Schulman approximation exp(r) - r - 1 (r = ref - policy logp): always >= 0,
    # smoother near r=0 than log(p/q). Same formula DeepSeek-R1/TRL use for GRPO.
    log_ratio = ref_per_token_logps - per_token_logps
    kl = torch.exp(log_ratio) - log_ratio - 1

    # Importance-sampling ratio: how much the current policy already favors each token vs. the reference.
    # advantages is (B,) — one scalar per sampled completion — broadcast over the completion's tokens.
    ratio = torch.exp(per_token_logps - ref_per_token_logps)
    policy_objective = ratio * advantages.unsqueeze(1)

    # Maximize the advantage-weighted objective while penalizing drift from the reference; PyTorch
    # minimizes, so negate.
    per_token_loss = -(policy_objective - args.kl_weight_beta * kl)

    # Zero out padding-after-EOS tokens, normalize per-sequence by completion length (so longer
    # completions don't dominate just by having more tokens), then average over the sampled group.
    masked = per_token_loss * completion_mask
    loss = (masked.sum(dim=1) / completion_mask.sum(dim=1)).mean()

    # Per-completion (not batch-aggregate) length/KL, to correlate against advantages: do completions
    # that scored higher tend to be longer, or to have drifted further from the reference?
    per_completion_length = completion_mask.sum(dim=1).float()
    per_completion_kl = (kl * completion_mask).sum(dim=1) / completion_mask.sum(dim=1)

    metrics = {
        "kl": (kl * completion_mask).sum(dim=1).mean().item() / completion_mask.sum(dim=1).float().mean().item(),
        "response_length": completion_mask.sum(dim=1).float().mean().item(),
        "corr_advantage_length": utils.correlation(advantages, per_completion_length),
        "corr_advantage_kl": utils.correlation(advantages, per_completion_kl),
    }
    return loss, metrics

def grpo_loss(
        gen_model: PreTrainedModel,
        train_model: PreTrainedModel,
        base_model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        question: str,
        answer: str,
        eval_class: evaluator.RewardEvaluator,
        device: str,
        round_num: int,
        training_log_dir: str,
        args: argparse.Namespace,
        rank: int = 0
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Compute GRPO loss between the current model and base model.

    Args:
        gen_model: The raw (unwrapped) policy model used for .generate() rollouts — a DDP
            wrapper doesn't proxy custom HF methods like generate(), so this must always be
            the underlying nn.Module, not the DDP wrapper.
        train_model: The model used for the loss forward/backward pass — the DDP wrapper in
            multi-GPU mode (so gradients sync across ranks), or the same object as gen_model
            in single-GPU mode.
        base_model: The reference model to compare against
        tokenizer: Tokenizer for the models
        question: Input question/prompt
        answer: Ground truth answer
        eval_class: Evaluator for computing rewards
        device: Device to run on ('cpu' or 'cuda')
        round_num: Current training round number
        training_log_dir: Directory to save training logs
        args: Training arguments
        rank: Distributed rank of this process — only rank 0 writes the per-round generation
            log, since all ranks share the same output_dir and would otherwise clobber each
            other's {round_num}_generations.txt.

    Returns:
        loss: The computed GRPO loss
        metrics: Dictionary containing training metrics
    """
    # Generate completions
    prompt_completion_ids, prompt_ids, completion_ids, attention_mask, completions_text, prompt_text = generate_completions(
        gen_model, tokenizer, question, device, args
    )

    # Score completions
    rewards, advantages, rewards_per_func, metrics, log_data = score_completions(
        completions_text, question, answer, eval_class, device, args
    )

    # Write log data
    if rank == 0:
        log_file = os.path.join(training_log_dir, f'{round_num}_generations.txt')
        utils.write_generation_log(log_data, log_file)

    # Compute loss
    completion_mask = attention_mask[:, prompt_ids.size(1):]
    loss, loss_metrics = compute_loss(
        train_model, base_model, prompt_completion_ids, prompt_ids, completion_ids,
        attention_mask, completion_mask, advantages, args
    )

    # Combine metrics
    metrics.update(loss_metrics)

    return loss, metrics


def parse_args():
    parser = argparse.ArgumentParser(description="GRPO training arguments")
    
    # Model configuration
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-1.5B-Instruct", help="Name/path of base model")
    parser.add_argument("--dataset_name", type=str, default="gsm8k", help="Dataset to use for training")
    parser.add_argument("--evaluator", type=str, default="gsm8k", help="Evaluator to use for scoring")
    parser.add_argument("--continue_train", type=bool, default=False, help="Continue training from last checkpoint")

    # Output and logging
    parser.add_argument("--output_dir", type=str, default="output", help="Directory to save outputs")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose logging")
    parser.add_argument("--save_steps", type=int, default=100, help="Save model every N steps")
    parser.add_argument("--eval_iterations", type=int, default=20, help="Number of iterations for evaluation")

    # Optimization hyperparameters
    parser.add_argument("--learning_rate", type=float, default=5e-6, help="Learning rate")
    parser.add_argument("--adam_beta1", type=float, default=0.9, help="Adam beta1")
    parser.add_argument("--adam_beta2", type=float, default=0.99, help="Adam beta2") 
    parser.add_argument("--weight_decay", type=float, default=0.1, help="Weight decay")
    parser.add_argument("--max_grad_norm", type=float, default=0.1, help="Max gradient norm for clipping")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4, help="Number of gradient accumulation steps")
    parser.add_argument("--warmup_percent", type=float, default=0.18, help="Percentage of total steps for warmup")
    parser.add_argument("--update_ref_model", action="store_true", help="Whether to update reference model")
    parser.add_argument("--update_ref_model_freq", type=int, default=200, help="How often to update reference model")
    parser.add_argument("--ref_model_mixup_alpha", type=float, default=0.1, help="Alpha parameter for reference model mixup")


    # Generation parameters
    parser.add_argument("--temperature", type=float, default=0.9, help="Sampling temperature")
    parser.add_argument("--num_chains", type=int, default=16, help="Number of parallel generation chains")
    parser.add_argument("--max_prompt_length", type=int, default=256, help="Maximum prompt length")
    parser.add_argument("--max_completion_length", type=int, default=786, help="Maximum completion length")

    # Training parameters
    parser.add_argument("--num_train_iters", type=int, default=1000, help="Number of training iterations")
    parser.add_argument("--clamp_epsilon", type=float, default=0.2, help="Clamp parameter in GRPO loss function")
    parser.add_argument("--kl_weight_beta", type=float, default=0.04, help="KL penalty weight")
    parser.add_argument("--seed", type=int, default=7111994, help="Random seed")

    args = parser.parse_args()
    return args

if __name__ == "__main__":

    # Get all args
    args = parse_args()

    # Distributed setup: enables `torchrun --standalone --nproc_per_node=N main.py ...` for
    # multi-GPU data-parallel training. GRPO already needs two full model copies (policy +
    # frozen reference) per worker, so each rank owns a policy/reference GPU *pair* rather than
    # sharding a single model across GPUs — no FSDP/model-parallelism needed. Falls back to the
    # original single-process, single-GPU behavior when launched as plain `python main.py`
    # (no torchrun env vars set), so the existing 0.5B/1.5B workflow is untouched.
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    is_distributed = world_size > 1

    if is_distributed:
        dist.init_process_group(backend="nccl")
        policy_gpu = rank * 2
        ref_gpu = rank * 2 + 1
        torch.cuda.set_device(policy_gpu)
        policy_device = f"cuda:{policy_gpu}"
        ref_device = f"cuda:{ref_gpu}"
    else:
        policy_device = ref_device = "cuda" if torch.cuda.is_available() else "cpu"

    device = policy_device  # kept for the many call sites that just need "the policy device"

    # Seed everything with the SHARED seed first so every rank derives the identical GSM8K
    # train/test split below (rl_datasets uses `random.sample` for the split — if ranks seeded
    # differently before this, they'd each get a different held-out test set, silently breaking
    # both eval validity and comparability with the 0.5B/1.5B baseline runs).
    utils.seed_everything(args.seed)

    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    torch.set_float32_matmul_precision('high')

    ###############################
    ## Main Experiment settings ##
    ###############################

    ## Set which data set (must happen under the shared seed, before per-rank reseeding below)
    train_loader, test_loader = rl_datasets.get_dataloaders(args.dataset_name)

    ## Set which evaluation criteria to use
    eval_class = evaluator.get_evaluator(args.evaluator)

    # Now reseed per-rank so each rank samples different training questions and different
    # generation samples (do_sample=True) rather than duplicating identical rollouts.
    utils.seed_everything(args.seed + rank)

    ## Set which model to train
    policy_model, tokenizer = llms.get_llm_tokenizer(args.model_name, policy_device)
    base_model, _ = llms.get_llm_tokenizer(args.model_name, ref_device)
    # Recompute activations during backward instead of storing all layers' worth — cuts peak
    # activation memory substantially at some throughput cost. Needed at 7B scale (verified via
    # OOM on a 93GB H100 NVL without it); harmless for smaller models too, since it doesn't
    # change the computed gradients, only when the activations are materialized.
    policy_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # `model` is what forward/backward runs through: the DDP wrapper (syncs policy gradients
    # across ranks) in multi-GPU mode, or just policy_model itself in single-GPU mode — same
    # object, so single-GPU behavior is unchanged. `policy_model` (never wrapped) is what
    # .generate()/.save_pretrained() run through, since DDP doesn't proxy those HF-specific methods.
    model = DDP(policy_model, device_ids=[policy_gpu]) if is_distributed else policy_model

    ###############################


    # Setup logging (rank 0 only for the shared output_dir — avoid concurrent writes racing)
    os.makedirs(args.output_dir, exist_ok=True)
    if rank == 0:
        args_dict = vars(args)
        args_path = os.path.join(args.output_dir, 'args.json')
        with open(args_path, 'w') as f:
            json.dump(args_dict, f, indent=4)
    eval_log_dir = os.path.join(args.output_dir, 'eval_logs')
    os.makedirs(eval_log_dir, exist_ok=True)
    train_log_dir = os.path.join(args.output_dir, 'training_logs')
    os.makedirs(train_log_dir, exist_ok=True)
    checkpoint_dir = os.path.join(args.output_dir, 'checkpoints')
    os.makedirs(checkpoint_dir, exist_ok=True)


    # Setup optimizer for trainer agent with GRPO config settings
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        betas=(args.adam_beta1, args.adam_beta2),
        weight_decay=args.weight_decay,
        eps=1e-8
    )

    # Add linear warmup learning rate scheduler
    warmup_steps = int(args.warmup_percent * args.num_train_iters / args.gradient_accumulation_steps)
    def get_lr(step):
        if step < warmup_steps:
            return (step / warmup_steps)
        return 1.0
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer,lr_lambda=get_lr)

    # Resume from checkpoint if continue_train is enabled
    start_step = 0
    train_metrics_total = {}
    if args.continue_train:
        # Find latest checkpoint
        checkpoint_steps = []
        if os.path.exists(checkpoint_dir):
            for name in os.listdir(checkpoint_dir):
                if name.startswith('step_'):
                    try:
                        step_num = int(name.split('_')[1])
                        checkpoint_steps.append(step_num)
                    except ValueError:
                        continue

        if checkpoint_steps:
            latest_step = max(checkpoint_steps)
            latest_checkpoint_dir = os.path.join(checkpoint_dir, f'step_{latest_step}')
            print(f"Resuming from checkpoint at step {latest_step}")

            # Load model weights
            policy_model = AutoModelForCausalLM.from_pretrained(
                latest_checkpoint_dir,
                torch_dtype=torch.bfloat16,
                attn_implementation="flash_attention_2",
                device_map=None,
            ).to(policy_device)
            policy_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model = DDP(policy_model, device_ids=[policy_gpu]) if is_distributed else policy_model

            # Reinitialize optimizer with new model parameters
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=args.learning_rate,
                betas=(args.adam_beta1, args.adam_beta2),
                weight_decay=args.weight_decay,
                eps=1e-8
            )
            scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=get_lr)

            # Load optimizer and scheduler state
            training_state_path = os.path.join(latest_checkpoint_dir, 'training_state.pt')
            if os.path.exists(training_state_path):
                training_state = torch.load(training_state_path, map_location=policy_device)
                optimizer.load_state_dict(training_state['optimizer_state_dict'])
                scheduler.load_state_dict(training_state['scheduler_state_dict'])
                start_step = training_state['step']
            else:
                start_step = latest_step

            # Load previous training logs if they exist
            train_logs_path = os.path.join(train_log_dir, "train_logs.json")
            if os.path.exists(train_logs_path):
                with open(train_logs_path, 'r') as f:
                    train_metrics_total = json.load(f)
        else:
            print("No checkpoints found, starting from scratch")


    # Begin training
    accumulated_loss = 0
    optimizer.zero_grad()
    for round_num in tqdm(range(start_step, args.num_train_iters), desc="Training Progress", disable=(rank != 0)):

        # Evaluate on test set every so often — rank 0 only. Other ranks skip straight through;
        # they'll simply block on the next DDP-synced backward() until rank 0 catches up, which
        # is fine (a shared, if implicit, sync point rather than a hang).
        if rank == 0 and args.eval_iterations != 0 and round_num % args.eval_iterations == 0:
            eval_metrics, eval_accuracy = eval_on_test_set(
                model=policy_model,
                tokenizer=tokenizer,
                test_loader=test_loader,
                eval_class=eval_class,
                device=policy_device,
                args=args,
                round_num=round_num
            )

            # Save metrics to eval log dir
            metrics_path = os.path.join(eval_log_dir, f'metrics_{round_num}.json')
            with open(metrics_path, 'w') as f:
                json.dump({
                    'metrics': eval_metrics,
                    'accuracy': eval_accuracy
                }, f, indent=4)

        # Slowly update ref model
        if args.update_ref_model and (round_num+1) % args.update_ref_model_freq == 0:
            with torch.no_grad():
                for param, ref_param in zip(policy_model.parameters(), base_model.parameters()):
                    ref_param.data = args.ref_model_mixup_alpha * param.data.to(ref_param.device) + (1 - args.ref_model_mixup_alpha) * ref_param.data

        # Get next question
        question, answer = next(train_loader)

        # Do GRPO - generate chains, score, compute advantage, compute loss
        total_loss, train_metrics = grpo_loss(
            policy_model, model, base_model, tokenizer, question, answer, eval_class,
            policy_device, round_num, train_log_dir, args, rank=rank
        )

        # Gradient accumulation
        total_loss = total_loss / args.gradient_accumulation_steps
        total_loss.backward()
        accumulated_loss += total_loss.item()

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float('inf')).item()
        # Step optimizer — every rank steps (each holds its own optimizer/scheduler instance
        # operating on its own local param copy; since DDP already averaged gradients to be
        # identical across ranks, and params started identical via DDP's constructor-time
        # broadcast, applying the same deterministic AdamW update on each rank keeps all ranks'
        # weights in sync without needing an explicit post-step broadcast).
        if (round_num + 1) % args.gradient_accumulation_steps == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()

        # Defensive: at 7B scale, varying per-round completion lengths (786-token cap, actual
        # length depends on when each sampled response hits EOS) mean each round's logits/
        # log-softmax intermediates are a slightly different shape. The caching allocator can't
        # always reuse a freed block of a different size, so it keeps requesting fresh memory
        # from the driver instead — confirmed via cuda_mem_reserved_gb telemetry: allocated
        # (live tensors) stayed flat at ~46GB across rounds while reserved ballooned
        # 58->77->98GB in 4 rounds, eventually exceeding the 93GB card and OOMing. Emptying the
        # cache every round (not just at the optimizer boundary) forces the allocator to give
        # back unused-but-reserved blocks so it doesn't snowball.
        torch.cuda.empty_cache()

        # Logs — rank 0 only, so the log stream is at the same one-question-per-round
        # granularity as the existing 0.5B/1.5B logs (directly comparable, not averaged across
        # ranks). Other ranks still contribute their gradients via DDP; their local loss/metric
        # values simply aren't recorded.
        if rank == 0:
            train_metrics["learning_rate"] = scheduler.get_last_lr()[0]
            train_metrics["loss"] = total_loss.item() * args.gradient_accumulation_steps
            train_metrics["grad_norm"] = grad_norm
            train_metrics["cuda_mem_allocated_gb"] = torch.cuda.memory_allocated(policy_device) / 1e9
            train_metrics["cuda_mem_reserved_gb"] = torch.cuda.memory_reserved(policy_device) / 1e9
            train_metrics_total[round_num] = train_metrics
            utils.find_tensors(train_metrics_total)
            with open(os.path.join(train_log_dir, "train_logs.json"), "w") as f:
                json.dump(train_metrics_total, f, indent=4)

            # Save checkpoint every save_steps
            if args.save_steps > 0 and (round_num + 1) % args.save_steps == 0:
                step_checkpoint_dir = os.path.join(checkpoint_dir, f'step_{round_num + 1}')
                policy_model.save_pretrained(step_checkpoint_dir)
                tokenizer.save_pretrained(step_checkpoint_dir)
                # Save optimizer and scheduler state
                torch.save({
                    'optimizer_state_dict': optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict(),
                    'step': round_num + 1
                }, os.path.join(step_checkpoint_dir, 'training_state.pt'))
                print(f"Saved checkpoint at step {round_num + 1}")

    if is_distributed:
        dist.destroy_process_group()
