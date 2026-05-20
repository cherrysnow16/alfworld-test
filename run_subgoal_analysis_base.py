"""
Subgoal Decomposition & Belief Assignment — 학습 없는 베이스 모델 비교

- trajectories.json 재사용 (rollout 생략)
- Qwen2.5-1.5B-Instruct (RL 학습 전) 로 SUBGOAL_DECOMPOSITION + BELIEF_ASSIGNMENT 실행
- 결과를 results/subgoal_analysis_base/ 에 저장
"""
import os
import sys
import re
import json
import logging
import torch
from datetime import datetime

os.environ.setdefault("ALFWORLD_DATA", "/workspace/verl-agent/alfworld_data")
sys.path.insert(0, "/workspace/RewardFlow")

from transformers import AutoModelForCausalLM, AutoTokenizer
from agent_system.environments.prompts.alfworld import (
    SUBGOAL_DECOMPOSITION_TEMPLATE,
    BELIEF_ASSIGNMENT_TEMPLATE,
)

# ── Config ────────────────────────────────────────────────────────────────
BASE_MODEL_PATH  = "/root/.cache/huggingface/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
TRAJECTORIES_JSON = "/workspace/results/subgoal_analysis/trajectories.json"
RESULTS_DIR       = "results/subgoal_analysis_base"

TRIVIAL_ACTION_PATTERN = re.compile(r"^(look|examine|inventory)\b", re.IGNORECASE)
NOTHING_PATTERN        = re.compile(r"Nothing happens\.", re.IGNORECASE)


# ── Logging ───────────────────────────────────────────────────────────────

def setup_logging(results_dir: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path  = os.path.join(results_dir, f"run_{timestamp}.log")
    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_path, encoding="utf-8"),
        ],
    )
    import builtins
    def _print(*args, **kwargs):
        logging.info(" ".join(str(a) for a in args))
    builtins.print = _print
    return log_path


# ── Model ─────────────────────────────────────────────────────────────────

def load_model(path: str, device: str):
    print(f"Loading base model from {path} ...")
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch.bfloat16, device_map=device
    )
    model.eval()
    print("Base model loaded.")
    return model, tokenizer


def generate_response(model, tokenizer, prompt: str, device: str,
                      max_new_tokens: int = 512, temperature: float = 0.0) -> str:
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0),
            temperature=temperature if temperature > 0 else None,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)


# ── Trajectory filtering (동일 기준 적용) ─────────────────────────────────

def is_meaningful(step: dict) -> bool:
    if step.get("filtered"):  # 원본에서 이미 필터된 것 (Nothing happens)
        return False
    if TRIVIAL_ACTION_PATTERN.match(step.get("action", "")):
        return False
    return True


def format_success_trajectories(trajectories: list) -> str:
    blocks = []
    for t in trajectories:
        meaningful = [s for s in t["steps"] if is_meaningful(s)]
        lines = [f"step {i}: {s['action']}" for i, s in enumerate(meaningful)]
        blocks.append(f"Trajectory {t['traj_idx']} (success):\n" + "\n".join(lines))
    return "\n\n".join(blocks)


def format_full_trajectory(trajectory: dict) -> str:
    meaningful = [s for s in trajectory["steps"] if is_meaningful(s)]
    lines = [f"step {i}: {s['action']}" for i, s in enumerate(meaningful)]
    return "\n".join(lines)


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    log_path = setup_logging(RESULTS_DIR)
    print(f"Log → {log_path}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tokenizer = load_model(BASE_MODEL_PATH, device)

    # ── 기존 trajectories 로드 ──
    with open(TRAJECTORIES_JSON) as f:
        trajectories = json.load(f)

    task_desc     = trajectories[0]["task"]
    success_trajs = [t for t in trajectories if t["success"]]

    print(f"\nTask: {task_desc}")
    print(f"Total trajectories: {len(trajectories)} | Success: {len(success_trajs)}")

    if not success_trajs:
        print("[!] 성공 trajectory 없음 — 가장 긴 trajectory 사용.")
        success_trajs = [max(trajectories,
                             key=lambda t: sum(1 for s in t["steps"] if is_meaningful(s)))]

    # ── SUBGOAL_DECOMPOSITION ──
    success_traj_str = format_success_trajectories(success_trajs)
    decomp_prompt = SUBGOAL_DECOMPOSITION_TEMPLATE.format(
        task_description=task_desc,
        success_trajectories=success_traj_str,
    )

    print(f"\n{'='*60}")
    print("SUBGOAL DECOMPOSITION PROMPT")
    print("="*60)
    print(decomp_prompt)

    decomp_full = generate_response(model, tokenizer, decomp_prompt, device, max_new_tokens=512)

    subgoals_match = re.search(r"<subgoals>(.*?)</subgoals>", decomp_full, re.DOTALL)
    subgoals_text  = subgoals_match.group(1).strip() if subgoals_match else decomp_full.strip()

    print(f"\n{'='*60}")
    print("SUBGOAL DECOMPOSITION RESULT (full)")
    print("="*60)
    print(decomp_full)
    print(f"\n--- Parsed subgoals ---")
    print(subgoals_text)

    with open(f"{RESULTS_DIR}/subgoal_decomposition.txt", "w") as f:
        f.write(f"Task: {task_desc}\n")
        f.write(f"Success trajectories used: {[t['traj_idx'] for t in success_trajs]}\n\n")
        f.write("=== PROMPT ===\n")
        f.write(decomp_prompt)
        f.write("\n=== FULL RESULT ===\n")
        f.write(decomp_full)
        f.write("\n=== PARSED SUBGOALS ===\n")
        f.write(subgoals_text)

    # ── BELIEF_ASSIGNMENT (8개 전체) ──
    belief_results = []
    for traj in trajectories:
        full_traj_str = format_full_trajectory(traj)
        if not full_traj_str.strip():
            belief_text = "(no meaningful steps)"
        else:
            belief_prompt = BELIEF_ASSIGNMENT_TEMPLATE.format(
                task_description=traj["task"],
                subgoals=subgoals_text,
                full_trajectory=full_traj_str,
            )

            print(f"\n{'='*60}")
            print(f"BELIEF ASSIGNMENT — Traj {traj['traj_idx']} "
                  f"({'success' if traj['success'] else 'fail'})")
            print("="*60)
            print(belief_prompt)

            belief_text = generate_response(
                model, tokenizer, belief_prompt, device, max_new_tokens=512
            )

            print("\n--- Result ---")
            print(belief_text)

        belief_results.append({
            "traj_idx":        traj["traj_idx"],
            "task":            traj["task"],
            "success":         traj["success"],
            "belief_assignment": belief_text,
        })

    with open(f"{RESULTS_DIR}/belief_assignments.json", "w") as f:
        json.dump(belief_results, f, indent=2, ensure_ascii=False)

    print(f"\nSaved → {RESULTS_DIR}/")
    print("Done.")


if __name__ == "__main__":
    main()
