from model.gpt import GPTConfig, GPT
from training.cross_entropy import CrossEntropyLoss

def gradient_checking():
    config = GPTConfig(
        vocab_size=5,
        embedding_dim=4,
        hidden_dim=8,
        num_layers=2,
        num_heads=2,
    )
    model = GPT.random(config)
    X = [0, 1, 2, 1]
    Y = [1, 2, 1, 3]
    logits = model.forward(X, training=True)
    L = CrossEntropyLoss.forward(logits, Y)
    G = CrossEntropyLoss.backward(logits, Y)
    back = model.backward(G)
    W_out_back = back["W_out"]
    block1_back = back["blocks"][0]
    block2_back = back["blocks"][1]
    gamma_back = back["gamma"]
    emb_back = back["emb"]
    block1_ffn = block1_back["ffn_matrices"]
    block2_ffn = block2_back["ffn_matrices"]
    block1_gamma1 = block1_back["gamma1"]
    block1_gamma2 = block1_back["gamma2"]
    block2_gamma1 = block2_back["gamma1"]
    block2_gamma2 = block2_back["gamma2"]
    block1_attention = block1_back["attention_matrices"]
    block2_attention = block2_back["attention_matrices"]