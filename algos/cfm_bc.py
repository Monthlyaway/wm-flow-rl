"""Flow-policy control with conditional flow matching as the sole objective."""

from algos.qf3 import Agent as QF3Agent
from models.flow_policy import conditional_flow_loss


class Agent(QF3Agent):
    def update(self, batch):
        batch = self.critic_batch(batch)
        loss, _, _ = conditional_flow_loss(self.flow, batch["obs"], batch["actions"])
        self.actor_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.actor_optimizer.step()
        return {"actor_loss": loss.detach(), "cfm_loss": loss.detach()}
