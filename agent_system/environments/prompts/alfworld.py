# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# --------------------- ALFWorld --------------------- #
ALFWORLD_TEMPLATE_NO_HIS = """
You are an expert agent operating in the ALFRED Embodied Environment.
Your current observation is: {current_observation}
Your admissible actions of the current situation are: [{admissible_actions}].

Now it's your turn to take an action.
You should first reason step-by-step about the current situation. This reasoning process MUST be enclosed within <think> </think> tags. 
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
"""

ALFWORLD_TEMPLATE = """
You are an expert agent operating in the ALFRED Embodied Environment. Your task is to: {task_description}
Prior to this step, you have already taken {step_count} step(s). Below are the most recent {history_length} observations and the corresponding actions you took: {action_history}
You are now at step {current_step} and your current observation is: {current_observation}
Your admissible actions of the current situation are: [{admissible_actions}].

Now it's your turn to take an action.
You should first reason step-by-step about the current situation. This reasoning process MUST be enclosed within <think> </think> tags. 
Once you've finished your reasoning, you should choose an admissible action for current step and present it within <action> </action> tags.
"""


SUBGOAL_DECOMPOSITION_TEMPLATE = """
You are analyzing successful trajectories of a goal-directed task.

Your task is: {task_description}

Below are successful trajectories that completed the task:
{success_trajectories}

Based on the task description and successful trajectories, identify the minimal 
set of high-level subgoals that are necessary and sufficient to complete the task.

To do this:
1. First, carefully read the task description and understand what the final 
   goal state must be
2. Then, look for common patterns across all successful trajectories — 
   which key actions appear in every success?
3. Abstract these common key actions into high-level subgoals that reflect 
   meaningful progress toward the task goal

Requirements:
- Focus only on actions that directly advance the task goal
- Each subgoal should be a short phrase (at most 5 words)
- There should be at most 5 subgoals

First, reason about the task and trajectories step by step within 
<think> </think> tags.
Then, output the subgoals within <subgoals> </subgoals> tags.

Output format:
<think>
your think here
</think>
<subgoals>
1. <subgoal>
2. <subgoal>
...
</subgoals>
"""

BELIEF_ASSIGNMENT_TEMPLATE = """
You are analyzing a trajectory of a goal-directed task.

Your task is: {task_description}

The task is decomposed into the following ordered subgoals:
{subgoals}

Below is the full trajectory:
{full_trajectory}

Assign each step to the most appropriate subgoal number.

To do this:
1. Read through the full trajectory and understand the overall progress
2. Identify which steps correspond to which subgoal based on the actions taken

First, reason about the trajectory within <think> </think> tags.
Then, output the assignments within <assignments> </assignments> tags.

Output format:
<think>
...
</think>
<assignments>
step 0: <subgoal_number>
step 1: <subgoal_number>
...
</assignments>
"""