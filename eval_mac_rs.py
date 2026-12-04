"""Best-of-N Direct-Chunk WM planning on the frozen evaluation harness."""

import argparse
import json

import torch

from envs import TASKS, make_eval_env
from eval import evaluate
from goal_features import encode_observation


class MACRSPolicy:
    """Sample behavioral action chunks and execute the first action of the best one."""

    def __init__(self, agent, device, seed, num_candidates=16):
        if not getattr(agent, "chunk_wm", False):
            raise ValueError("MAC-RS requires a Direct-Chunk world model.")
        if num_candidates < 1:
            raise ValueError("MAC-RS requires at least one candidate.")
        self.agent = agent
        self.device = device
        self.num_candidates = num_candidates
        self.goal_features = getattr(agent, "goal_features", "full")
        self.candidate_generator = torch.Generator(device=device).manual_seed(seed)
        self.tail_generator = torch.Generator(device=device).manual_seed(seed ^ (1 << 62))

    @torch.inference_mode()
    def batch_policy(self, obs):
        observations = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        features = encode_observation(observations, self.goal_features)
        batch_size = features.shape[0]
        # Each contiguous block contains one candidate for every evaluation slot.
        repeated = features.repeat(self.num_candidates, 1)
        chunks = self.agent.sample_chunk(repeated, generator=self.candidate_generator)
        chunks = chunks.reshape(-1, self.agent.horizon, self.agent.action_dim)
        member_returns = self.agent.direct_member_returns(repeated, chunks, generator=self.tail_generator)
        scores = member_returns.mean(dim=0).reshape(self.num_candidates, batch_size)
        winners = scores.argmax(dim=0)
        slots = torch.arange(batch_size, device=features.device)
        chunks = chunks.reshape(self.num_candidates, batch_size, self.agent.horizon, self.agent.action_dim)
        return chunks[winners, slots, 0].cpu().numpy()

    def __call__(self, obs):
        return self.batch_policy(obs[None])[0]


def main():
    from train import load_policy

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-candidates", type=int, default=16)
    args = parser.parse_args()

    base = load_policy(args.checkpoint, device=args.device)
    policy = MACRSPolicy(base.agent, args.device, base.generator.initial_seed(), args.num_candidates)
    env = make_eval_env(args.task)
    try:
        metrics = evaluate(env, policy, device=args.device, batch_policy=policy.batch_policy,
                           env_factory=lambda: make_eval_env(args.task))
    finally:
        env.close()
    print(json.dumps({"task": args.task, "checkpoint": args.checkpoint, "eval_mode": "mac_rs",
                      "num_candidates": args.num_candidates, **metrics}, allow_nan=False))


if __name__ == "__main__":
    main()
