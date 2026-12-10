import torch.nn as nn
from stable_baselines3.td3.policies import TD3Policy

# --OPTION--
# Mutated seed with deeper critic networks:

HIDDEN_PI = [128, 128]
HIDDEN_QF = [256, 256, 128]  # Added another layer to the critic network
ACTIVATION = nn.ReLU
N_CRITICS = 2

class GenePolicy(TD3Policy):
    def __init__(self, *args, **kwargs):
        super().__init__(
            *args,
            **kwargs,
            activation_fn=ACTIVATION,
            net_arch=dict(
                pi=HIDDEN_PI,
                qf=HIDDEN_QF
            ),
            n_critics=N_CRITICS,
        )

def get_policy_kwargs():
    return {
        "policy_class": GenePolicy
    }

def get_td3_kwargs():
    # Adjusted learning rate and increased buffer size for more stable learning
    return dict(
        learning_rate=2e-4,
        buffer_size=2_000_000,
        learning_starts=50_000,
        batch_size=256,
        tau=0.005,
        gamma=0.99,
        train_freq=1,
        gradient_steps=1,
        policy_delay=2,
        target_policy_noise=0.2,
        target_noise_clip=0.5,
        exploration_noise=0.1,
        verbose=0,
    )
