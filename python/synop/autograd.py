"""Removed legacy `synop.autograd` module — prints explicit SynOP migration guide."""

raise ImportError(
    "SynOP does not use `synop.autograd`. SynOP separates mathematical analysis/taping from optimization:\n"
    "  - Taping & training loop : `with synop.tape() as t: loss = ...; grads = t.grad(loss, model.parameters())`\n"
    "  - Analysis engine / AD   : `synop.analysis` (`AnalysisEngine`, `Tape`, `jvp`, `hvp`, `checkpoint_sequential`, `NeuralOdeAdjoint`)\n"
    "  - Optimizers / Schedulers: `synop.optim` (`AdamW`, `Adam`, `Sgd`, `Lion`, `Muon`, `Sam`, `GradScaler`, `CosineWarmupScheduler`)\n"
    "  - Inference / No-track   : `with synop.no_grad(): ...`"
)
