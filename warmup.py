"""Critic warm-up: train the value estimate alone before PPO may change the policy.

PPO improves a policy by asking, of each key press, whether things went
better or worse after it than the critic expected (the advantage). A policy
that was not trained by PPO has no critic that fits it. A student from
dagger.py copied its teachers' value estimates, but it does not play exactly
as they do, and no reward was ever used to fit it; a policy given new inputs
has a critic that has never seen them matter. Until the critic is right for
this policy on these courses, the advantages are mostly its own error, and
the first updates push the policy around at random. A skill that needs exact
play, like the 3-block neo, does not survive that, and with a sparse reward
it does not come back.

So for the first `steps` decisions the policy's own weights are frozen: it
plays, the critic is fitted to the returns it actually gets, and nothing
else changes. After that PPO runs as usual.

The policy and the critic here are separate networks (SB3's MlpPolicy with no
shared layers), so freezing one leaves the other free.
"""

from stable_baselines3.common.callbacks import BaseCallback


class CriticWarmup(BaseCallback):
    def __init__(self, steps):
        super().__init__()
        self.steps, self.frozen = steps, False

    def _policy_weights(self):
        policy = self.model.policy
        return [*policy.mlp_extractor.policy_net.parameters(), *policy.action_net.parameters()]

    def _freeze(self, frozen):
        for weight in self._policy_weights():
            weight.requires_grad_(not frozen)
        self.frozen = frozen

    def _on_training_start(self):
        self._freeze(self.steps > 0)

    def _on_rollout_start(self):
        # checked before each round is gathered, so the update after the last frozen round is frozen too
        if self.frozen and self.num_timesteps >= self.steps:
            self._freeze(False)
        self.logger.record("warmup/policy_frozen", int(self.frozen))

    def _on_step(self):
        return True
