import torch
import torch.nn as nn 
import torch.nn.functional as F 

class LinearAlgebraActivation(nn.Module):
    def __init__ (self, size):
        super().__init__()
        self.W = nn.Parameter(torch.randn(size, size))

    def forward(self, x):
        transformed = torch.matmul(x, self.W)
        norm = torch.norm(transformed, p=2, dim=-1, keepdim=True) + 1e-6
        scaled = transformed / norm
        return torch.tanh(scaled)
    

class LinearAlgebraLayer(nn.Module):
    def __init__ (self, input_dim, output_dim):
        super().__init__()
        self.W1 = nn.Parameter(torch.randn(input_dim, output_dim))
        self.W2 = nn.Parameter(torch.randn(input_dim, output_dim))

    def forward(self, x):
        P = torch.matmul(x, self.W1)
        PtP = torch.matmul(P.T, P)
        inv_sqrt = torch.linalg.inv(torch.sqrt(PtP))
        Q = torch.matmul(P, inv_sqrt)
        Y = torch.matmul(Q, self.W2)
        return torch.relu(Y)
    
class CustomModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.custom_layer = LinearAlgebraLayer(input_dim, hidden_dim)
        self.custom_activation = LinearAlgebraActivation(hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        x = self.custom_layer(x)
        x = self.custom_activation(x)
        return self.fc_out(x)
    
model = CustomModel(input_dim=16, hidden_dim=16, output_dim=16)
sample_input = torch.randn(5, 16)
output = model(sample_input)
print(output)