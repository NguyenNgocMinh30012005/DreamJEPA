# DreamJEPA Project Report

DreamJEPA studies whether action-conditioned future latent prediction can help
rerank action chunks produced by an offline imitation policy.

The prototype uses a CPU-friendly PushT-lite environment to keep the repository
self-contained. The policy is an ACT-lite MLP trained with behavior cloning. The
world model uses an online state encoder, an EMA target encoder, an
action-conditioned latent predictor, and a scalar progress head. Candidate
action chunks are sampled around the policy output and scored by predicted
progress.

This is a runnable research scaffold. The toy environment can be replaced by
LeRobot/PushT while keeping the same policy, world model, and reranker APIs.

