import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from algos.qf3_clipped import clipped_endpoint
from algos.wm_qf3 import Agent, blend_chunk_gradients


def agent_for_test(*, hybrid=True, arch="mlp", warmup=0):
    config = SimpleNamespace(
        horizon=4, flow_steps=10, prox_delta=None, cap=None, tau_min=0.0,
        lambda_wm=1.0, wm_warmup=warmup, hidden_dim=16, goal_dim=3, gamma=0.99,
        target_tau=0.005, lr=0.0003, chunk_wm=True, wm_arch=arch,
        wm_obs_norm=arch == "resln", hybrid_qf3_fallback=hybrid,
    )
    return Agent(6, 2, config, "cpu")


class HybridGradientTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_blend_endpoints_and_detach(self):
        wm = torch.tensor([[[1.0, -3.0]], [[2.0, 4.0]], [[1.0, -1.0]]], requires_grad=True)
        qf3 = torch.tensor([[[0.3, 0.2]], [[-0.2, 0.4]], [[0.3, -0.5]]], requires_grad=True)
        weights = torch.tensor([0.0, 1.0, 0.25], requires_grad=True)
        blended, wm_part, wm_rms, qf3_rms = blend_chunk_gradients(wm, qf3, weights)
        scaled = wm * (qf3.square().mean().sqrt() + 1e-8) / (wm.square().mean().sqrt() + 1e-8)
        torch.testing.assert_close(blended[0], qf3[0], rtol=0, atol=0)
        torch.testing.assert_close(blended[1], scaled[1])
        torch.testing.assert_close(blended[2], 0.25 * scaled[2] + 0.75 * qf3[2])
        torch.testing.assert_close(wm_part[2], 0.25 * scaled[2])
        self.assertTrue(all(not value.requires_grad for value in (blended, wm_part, wm_rms, qf3_rms)))
        all_zero, *_ = blend_chunk_gradients(torch.zeros_like(wm), torch.zeros_like(qf3), weights)
        self.assertTrue(torch.equal(all_zero, torch.zeros_like(all_zero)))

    def test_zero_consensus_reproduces_online_qf3_actor_gradient(self):
        agent = agent_for_test()
        for parameter in agent.target_critic.parameters():
            parameter.zero_()
        batch_size = 3
        obs = torch.randn(batch_size, 6)
        replay_actions = torch.randn(batch_size, 8)
        velocity_gap = torch.tensor([0, 1, -1, -1.5, 2, 0.01, 0.2, -0.5]).repeat(batch_size, 1)
        velocity_gap.requires_grad_(True)
        tau = torch.linspace(0.2, 0.8, batch_size)[:, None]
        query, keep = clipped_endpoint(replay_actions, velocity_gap, tau, 1.0)
        member_axes = torch.eye(8)[:3, None].expand(-1, batch_size, -1).reshape(3, batch_size, 4, 2)
        with patch.object(agent, "member_return_gradients", return_value=member_axes) as wm_call:
            hybrid = agent._hybrid_gradient(obs, query.reshape(batch_size, 4, 2))
        torch.testing.assert_close(wm_call.call_args.args[1].flatten(1), query, rtol=0, atol=0)
        self.assertTrue(torch.equal(hybrid.weights, torch.zeros_like(hybrid.weights)))
        expected_loss = -agent.critic.minimum(obs, query).mean()
        hybrid_loss = -(hybrid.blended.flatten(1) * query).sum(1).mean()
        expected = torch.autograd.grad(expected_loss, velocity_gap, retain_graph=True)[0]
        actual = torch.autograd.grad(hybrid_loss, velocity_gap)[0]
        torch.testing.assert_close(actual, expected)
        self.assertTrue(torch.equal(actual[~keep], torch.zeros_like(actual[~keep])))
        self.assertGreater(actual[keep].abs().sum().item(), 0)

    def test_warmup_uses_q_only_but_diagnostics_keep_raw_magnitudes(self):
        agent = agent_for_test(warmup=10)
        batch = {
            "chunk_obs": torch.randn(8, 6),
            "chunk_actions": torch.randn(8, 4, 2),
            "chunk_next_obs": torch.randn(8, 4, 6),
            "chunk_rewards": torch.randn(8, 4, 1),
            "chunk_terminals": torch.zeros(8, 4, 1),
        }
        with patch.object(agent, "member_return_gradients", side_effect=AssertionError("WM actor gradient in warmup")):
            result = agent.update(batch)
        self.assertEqual(result["hybrid_weight_mean"].item(), 0.0)
        metrics = agent.diagnostics(batch)
        self.assertEqual(metrics["actor_grad_ratio_effective"].item(), 0.0)
        self.assertGreater(metrics["hybrid_actor_grad_ratio_effective"].item(), 0)
        self.assertGreater(metrics["hybrid_wm_rms_raw"].item(), 0)
        self.assertGreater(metrics["hybrid_qf3_rms_raw"].item(), 0)

    def test_inference_still_samples_flow_without_wm_or_critic(self):
        legacy = agent_for_test(hybrid=False)
        hybrid = agent_for_test(arch="resln")
        hybrid.flow.load_state_dict(legacy.flow.state_dict())
        obs = torch.randn(8, 6)
        with patch.object(hybrid.world_model, "step", side_effect=AssertionError("WM used at inference")), \
                patch.object(hybrid.critic, "minimum", side_effect=AssertionError("critic used at inference")):
            old_action = legacy.act(obs, torch.Generator().manual_seed(50))
            new_action = hybrid.act(obs, torch.Generator().manual_seed(50))
        torch.testing.assert_close(new_action, old_action, rtol=0, atol=0)
