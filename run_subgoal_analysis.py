"""
ALFWorld Subgoal Decomposition & Belief Assignment Analysis

- 동일 task에서 8개 trajectory를 독립적으로 생성 (env_num=1, group_n=8)
- SUBGOAL_DECOMPOSITION_TEMPLATE: 성공 trajectory 기반 subgoal 추출
- BELIEF_ASSIGNMENT_TEMPLATE: 8개 trajectory 각각에 subgoal 할당
- 결과를 results/subgoal_analysis/ 에 저장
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

import ray
from types import SimpleNamespace
from transformers import AutoModelForCausalLM, AutoTokenizer

from agent_system.environments.env_manager import AlfWorldEnvironmentManager
from agent_system.environments.env_package.alfworld import build_alfworld_envs, alfworld_projection
from agent_system.environments.prompts.alfworld import (
    SUBGOAL_DECOMPOSITION_TEMPLATE,
    BELIEF_ASSIGNMENT_TEMPLATE,
)

# ── Config ────────────────────────────────────────────────────────────────
REPO_ROOT   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH  = "/tmp/qwen2_merged"
ALF_CONFIG  = os.path.join(REPO_ROOT, "agent_system/environments/env_package/alfworld/configs/config_tw.yaml")
MAX_STEPS   = 25
N_TRAJ      = 8          # 동일 task에서 독립 실행할 trajectory 수
RESULTS_DIR = "results/subgoal_analysis"

# TextWorld이 no-op 액션에 반환하는 메시지
NOTHING_PATTERN = re.compile(r"Nothing happens\.", re.IGNORECASE)

# 환경 상태를 변화시키지 않는 정보성 액션
TRIVIAL_ACTION_PATTERN = re.compile(r"^(look|examine|inventory)\b", re.IGNORECASE)


# ── Environment & Model ────────────────────────────────────────────────────

def build_env(n_traj: int = 8, seed: int = 1) -> AlfWorldEnvironmentManager:
    """env_num=1, group_n=n_traj → 동일 seed로 n_traj개 worker 생성 (같은 task)"""
    envs = build_alfworld_envs(
        ALF_CONFIG,
        seed=seed,
        env_num=1,
        group_n=n_traj,
        is_train=False,
        env_kwargs={"eval_dataset": "eval_in_distribution"},
        resources_per_worker={"num_cpus": 0.05, "num_gpus": 0.0},
    )
    config = SimpleNamespace(
        env=SimpleNamespace(env_name="alfworld/AlfredTWEnv", history_length=2)
    )
    return AlfWorldEnvironmentManager(envs, alfworld_projection, config)


def load_model(path: str, device: str):
    print(f"Loading model from {path} ...")
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=torch.bfloat16, device_map=device
    )
    model.eval()
    print("Model loaded.")
    return model, tokenizer


# ── Inference helpers ──────────────────────────────────────────────────────

def generate_response(model, tokenizer, prompt: str, device: str,
                      max_new_tokens: int = 512, temperature: float = 0.7) -> str:
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0),
            temperature=temperature,
            pad_token_id=tokenizer.eos_token_id,
        )
    return tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)


def extract_action(response: str) -> str:
    match = re.search(r"<action>(.*?)</action>", response, re.DOTALL)
    if match:
        return match.group(1).strip()
    lines = [l.strip() for l in response.splitlines() if l.strip()]
    return lines[-1] if lines else response.strip()


def is_meaningful(anchor_obs: str, action: str) -> bool:
    """Return False for no-op responses or informational actions."""
    if NOTHING_PATTERN.search(anchor_obs):
        return False
    if TRIVIAL_ACTION_PATTERN.match(action):
        return False
    return True


# ── Parallel rollout (8 envs, same task) ──────────────────────────────────

def run_rollouts(env_manager: AlfWorldEnvironmentManager, model, tokenizer,
                 device: str, n_traj: int) -> list[dict]:
    """
    동일 task에서 n_traj개 trajectory를 동시에 수집.
    각 step에서 active env마다 action을 생성하고 env_manager.step() 호출.
    """
    obs, infos = env_manager.reset({})
    task_desc = env_manager.tasks[0]  # 모든 env가 동일 task

    print(f"\n{'='*60}")
    print(f"Task: {task_desc}")
    print(f"Running {n_traj} independent trajectories...")
    print(f"{'='*60}")

    # 각 trajectory의 step 기록
    steps_raw = [[] for _ in range(n_traj)]
    dones = [False] * n_traj
    success = [False] * n_traj

    for step_idx in range(MAX_STEPS):
        actions = []
        for i in range(n_traj):
            if dones[i]:
                # 이미 종료된 env에는 dummy 액션
                actions.append("<think>done</think><action>look</action>")
            else:
                response = generate_response(model, tokenizer, obs["text"][i], device)
                actions.append(response)

        obs_next, rewards, dones_next, infos_next = env_manager.step(actions)

        for i in range(n_traj):
            if dones[i]:
                continue
            action = extract_action(actions[i])
            anchor_next = obs_next["anchor"][i]
            meaningful = is_meaningful(anchor_next, action)

            steps_raw[i].append({
                "step": step_idx,
                "action": action,
                "response": actions[i],
                "next_obs": anchor_next,
                "reward": float(rewards[i]),
                "done": bool(dones_next[i]),
                "filtered": not meaningful,
            })

            if dones_next[i]:
                dones[i] = True
                success[i] = bool(infos_next[i].get("won", False))

        obs = obs_next

        active = sum(1 for d in dones if not d)
        print(f"  step {step_idx:2d} | active: {active}/{n_traj} | "
              f"done: {sum(dones)} | success so far: {sum(success)}")

        if all(dones):
            break

    trajectories = []
    for i in range(n_traj):
        n_meaningful = sum(1 for s in steps_raw[i] if not s["filtered"])
        n_filtered   = sum(1 for s in steps_raw[i] if     s["filtered"])
        result = "SUCCESS" if success[i] else "FAIL"
        print(f"  Traj {i}: {result} | meaningful={n_meaningful} | filtered={n_filtered}")
        trajectories.append({
            "traj_idx": i,
            "task": task_desc,
            "success": success[i],
            "steps": steps_raw[i],
        })

    return trajectories


# ── Prompt formatting ──────────────────────────────────────────────────────

def format_success_trajectories(trajectories: list[dict]) -> str:
    """성공 trajectory의 의미있는 액션만 나열 (SUBGOAL_DECOMPOSITION 입력)."""
    blocks = []
    for t in trajectories:
        meaningful = [s for s in t["steps"] if not s["filtered"]]
        lines = [f"step {i}: {s['action']}" for i, s in enumerate(meaningful)]
        blocks.append(f"Trajectory {t['traj_idx']} (success):\n" + "\n".join(lines))
    return "\n\n".join(blocks)


def format_full_trajectory(trajectory: dict) -> str:
    """의미있는 step만 재번호 매겨 나열 (BELIEF_ASSIGNMENT 입력)."""
    meaningful = [s for s in trajectory["steps"] if not s["filtered"]]
    lines = [f"step {i}: {s['action']}" for i, s in enumerate(meaningful)]
    return "\n".join(lines)


# ── Main ──────────────────────────────────────────────────────────────────

def setup_logging(results_dir: str) -> str:
    """콘솔 + 파일 동시 출력. 타임스탬프 로그 파일 반환."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(results_dir, f"run_{timestamp}.log")

    logging.basicConfig(
        level=logging.INFO,
        format="%(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_path, encoding="utf-8"),
        ],
    )
    # print() 를 logging.info() 로 리디렉션
    builtins_print = print

    def _print(*args, **kwargs):
        msg = " ".join(str(a) for a in args)
        logging.info(msg)

    import builtins
    builtins.print = _print

    return log_path


def main():
    ray.init(ignore_reinit_error=True, num_cpus=4, logging_level="ERROR")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    log_path = setup_logging(RESULTS_DIR)
    print(f"Log → {log_path}")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    env_manager = build_env(n_traj=N_TRAJ, seed=1)
    model, tokenizer = load_model(MODEL_PATH, device)

    # ── Step 1: 동일 task에서 8개 trajectory 수집 ──
    trajectories = run_rollouts(env_manager, model, tokenizer, device, n_traj=N_TRAJ)

    with open(f"{RESULTS_DIR}/trajectories.json", "w") as f:
        json.dump(trajectories, f, indent=2, ensure_ascii=False)
    print(f"\nSaved trajectories → {RESULTS_DIR}/trajectories.json")

    # ── Step 2: SUBGOAL_DECOMPOSITION (성공 trajectory만 사용) ──
    task_desc = trajectories[0]["task"]
    success_trajs = [t for t in trajectories if t["success"]]

    if not success_trajs:
        print("\n[!] 성공 trajectory 없음 — 가장 많은 의미있는 step을 가진 trajectory 사용.")
        success_trajs = [max(trajectories,
                             key=lambda t: sum(1 for s in t["steps"] if not s["filtered"]))]

    success_traj_str = format_success_trajectories(success_trajs)
    decomp_prompt = SUBGOAL_DECOMPOSITION_TEMPLATE.format(
        task_description=task_desc,
        success_trajectories=success_traj_str,
    )

    print(f"\n{'='*60}")
    print("SUBGOAL DECOMPOSITION PROMPT")
    print("="*60)
    print(decomp_prompt)

    decomp_full = generate_response(
        model, tokenizer, decomp_prompt, device, max_new_tokens=512, temperature=0.0
    )

    # <subgoals>...</subgoals> 파싱
    subgoals_match = re.search(r"<subgoals>(.*?)</subgoals>", decomp_full, re.DOTALL)
    subgoals_text = subgoals_match.group(1).strip() if subgoals_match else decomp_full.strip()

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

    # ── Step 3: BELIEF_ASSIGNMENT (8개 trajectory 전체) ──
    belief_results = []
    for traj in trajectories:
        full_traj_str = format_full_trajectory(traj)
        if not full_traj_str.strip():
            belief_text = "(no meaningful steps)"
        else:
            belief_prompt = BELIEF_ASSIGNMENT_TEMPLATE.format(
                task_description=traj["task"],
                subgoals=subgoals_text,   # <think> 제외한 파싱된 subgoal만 전달
                full_trajectory=full_traj_str,
            )

            print(f"\n{'='*60}")
            print(f"BELIEF ASSIGNMENT — Traj {traj['traj_idx']} "
                  f"({'success' if traj['success'] else 'fail'})")
            print("="*60)
            print(belief_prompt)

            belief_text = generate_response(
                model, tokenizer, belief_prompt, device, max_new_tokens=512, temperature=0.0
            )

            print("\n--- Result ---")
            print(belief_text)

        belief_results.append({
            "traj_idx": traj["traj_idx"],
            "task": traj["task"],
            "success": traj["success"],
            "belief_assignment": belief_text,
        })

    with open(f"{RESULTS_DIR}/belief_assignments.json", "w") as f:
        json.dump(belief_results, f, indent=2, ensure_ascii=False)
    print(f"\nSaved belief assignments → {RESULTS_DIR}/belief_assignments.json")
    print("\nDone.")


if __name__ == "__main__":
    main()
