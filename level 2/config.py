# configs.py

TINY = {
    "name": "tiny",
    "num_layers": 2,
    "d_model": 64,
    "num_heads": 2,
    "context_length": 128,
    "batch_size": 64,
    "max_iters": 3000,
    "learning_rate": 3e-4
}

SMALL = {
    "name": "small",
    "num_layers": 4,
    "d_model": 128,
    "num_heads": 4,
    "context_length": 256,
    "batch_size": 32,
    "max_iters": 3000,
    "learning_rate": 3e-4
}

MEDIUM = {
    "name": "medium",
    "num_layers": 6,
    "d_model": 256,
    "num_heads": 8,
    "context_length": 256,
    "batch_size": 16,
    "max_iters": 3000,
    "learning_rate": 3e-4
}

# TRAIN_TOKENS = len(train_data)
