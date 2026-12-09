ALGO = "xqc"

def get_architecture_kwargs():
    return dict(
        hidden_dims_critic=[64, 64],
        hidden_dims_actor=[32, 32],
        n_critics=2,
        use_batch_norm=False,
        use_weight_norm=False,
        use_layer_norm=False,
        pre_activation_bn=False,
        normalize_last_layer=False,
        skip_connections=False,
    )

def get_xqc_kwargs():
    return dict(
        actor_lr=1e-4,
        critic_lr=1e-4,
        temp_lr=1e-4,
        lr_end=1e-5,
        tau=0.01,
        policy_delay=2,
        init_temperature=0.1,
        weight_decay=0.0,
        batch_size=128,
        updates_per_step=2,
    )
