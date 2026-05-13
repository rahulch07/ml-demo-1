import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def pre_training():
    vocab = ["cat", "fur", "dog", "scale", "has", "fish"]
    embeddings = torch.tensor([
        [1.0, 1.0, 0.0, 0.0],  # cat
        [1.0, 1.0, 0.0, 0.0],  # fur
        [1.0, 1.0, 0.0, 0.0],  # dog
        [0.0, 0.0, 1.0, 1.0],  # scale
        [0.5, 0.5, 0.5, 0.5],  # has
        [0.0, 0.0, 1.0, 1.0],  # fish
    ], dtype=torch.float32)
    return vocab, embeddings

class TinyLanguageModel(nn.Module):
    def __init__(self, embed_dim, hidden_dim, vocab_size, head_dim):
        super().__init__()
        self.Wq = nn.Linear(embed_dim, head_dim, bias=False)
        self.Wk = nn.Linear(embed_dim, head_dim, bias=False)
        self.Wv = nn.Linear(embed_dim, head_dim, bias=False)
        self.hidden_layer = nn.Linear(head_dim, hidden_dim)
        self.output_layer = nn.Linear(hidden_dim, vocab_size)
        
        with torch.no_grad():
            for layer in (self.Wq, self.Wk, self.Wv):
                nn.init.eye_(layer.weight)
            
            nn.init.zeros_(self.hidden_layer.bias)
            nn.init.zeros_(self.output_layer.bias)
            
            # Map mammal input features (cols 0,1) to hidden units 0..2
            # Map aquatic input features (cols 2,3) to hidden units 3..5
            self.hidden_layer.weight.copy_(torch.tensor([
                [5.0, 5.0, 0.0, 0.0],
                [5.0, 5.0, 0.0, 0.0],
                [5.0, 5.0, 0.0, 0.0],
                [0.0, 0.0, 5.0, 5.0],
                [0.0, 0.0, 5.0, 5.0],
                [0.0, 0.0, 5.0, 5.0]
            ]))
            
            # If hidden units 0..2 are active, fire vocab index 1 ("fur")
            # If hidden units 3..5 are active, fire vocab index 3 ("scale")
            self.output_layer.weight.copy_(torch.tensor([
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],     # cat
                [10.0, 10.0, 10.0, 0.0, 0.0, 0.0],  # fur
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],     # dog
                [0.0, 0.0, 0.0, 10.0, 10.0, 10.0],  # scale
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],     # has
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]      # fish
            ]))

    def attention_head(self, input_tensor):
        q = self.Wq(input_tensor)
        k = self.Wk(input_tensor)
        v = self.Wv(input_tensor)
        scores = q @ k.transpose(-2, -1) / math.sqrt(k.size(-1))
        weights = F.softmax(scores, dim=-1)
        context = weights @ v
        return context, weights

    def forward(self, input_tensor):
        context, attn_weights = self.attention_head(input_tensor)
        hidden = torch.sigmoid(self.hidden_layer(context.mean(dim=0)))
        probs = F.softmax(self.output_layer(hidden), dim=0)
        return hidden, probs, attn_weights, context

# Global variables
vocab, embeddings = pre_training()

# Instantiating with the precise integer shape index
model = TinyLanguageModel(
    embed_dim=embeddings.shape[1],
    hidden_dim=6,
    vocab_size=len(vocab),
    head_dim=4
)

def predict_next_token(prompt):
    indices = [vocab.index(token) for token in prompt.lower().split()]
    input_tensor = embeddings[indices]

    model.eval()
    with torch.no_grad():
        _, probs, _, _ = model(input_tensor)

    return vocab[torch.argmax(probs).item()]

# Verification Tests
print("=" * 60)
print("NEXT TOKEN PREDICTION TEST SUITE")
print("=" * 60)
for test_prompt in ["cat has", "dog has", "fish has"]:
    predicted_token = predict_next_token(test_prompt)
    print(f"Prompt: '{test_prompt:<8}' -> Predicted: '{predicted_token}'")
