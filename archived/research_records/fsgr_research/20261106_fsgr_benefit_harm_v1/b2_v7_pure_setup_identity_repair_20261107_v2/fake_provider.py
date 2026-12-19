from nerfstudio.engine.trainer import Trainer

def build_config():
    class B2DiagnosticTrainer(Trainer):
        def train(self, *args, **kwargs):
            raise RuntimeError('diagnostic trainer cannot train')
        def train_iteration(self, *args, **kwargs):
            raise RuntimeError('diagnostic trainer cannot run ordinary training')
    return B2DiagnosticTrainer
