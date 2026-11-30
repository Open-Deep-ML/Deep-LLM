# Slot: config (v18, by anonymous)

def configure_model(cfg):
    # Force a long context (max allowed) and a tiny train batch so the
    # no-op train_step loop finishes quickly. Our task is the eval metric.
    cfg.block_size = 1024
    cfg.batch_size = 1
    cfg.n_layer = 1
    cfg.n_head = 1
    cfg.n_embd = 8
    return cfg
