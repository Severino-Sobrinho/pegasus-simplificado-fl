"""
PEGASUS Simplificado: Aprendizado Federado com Privacidade Diferencial
e selecao de clientes baseada em perda local com ruido.

Correcoes em relacao a versao anterior do artigo:
  1. __init__ / __name__ == "__main__" (o Word removia os sublinhados duplos).
  2. Clipping e ruido gaussiano sao aplicados na ATUALIZACAO do cliente
     (delta = pesos_locais - pesos_globais), como no DP-FedAvg
     [McMahan et al. 2018], e nao nos pesos absolutos. Na versao anterior,
     o clipping com C = 1 limitava |w| <= 1 e |b| <= 1, impedindo o modelo
     de aprender y = 2x + 3.
  3. O clipping usa a norma L2 do vetor de atualizacao inteiro (w e b juntos).
  4. Taxa de aprendizado reduzida para 0.001: com X ~ N(0, 10^2) e particao
     nao-IID, lr = 0.01 faz o SGD local divergir nos clientes das extremidades.
  5. Funcao run() parametrizada para permitir os experimentos comparativos
     (sem DP, diferentes sigmas, selecao aleatoria, todos os clientes).
"""
import copy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# --- 1. Hiperparametros padrao ---
NUM_CLIENTS = 10
NUM_ROUNDS = 50
EPOCHS_PER_CLIENT = 5
LEARNING_RATE = 0.001
CLIENTS_PER_ROUND = 3
SELECTION_NOISE_SCALE = 1.0   # desvio-padrao do ruido somado a perda na selecao
CLIPPING_NORM = 1.0           # (C) norma L2 maxima da atualizacao de cada cliente
NOISE_MULTIPLIER = 0.5        # (sigma) desvio-padrao do ruido = sigma * C


# --- 2. Dados sinteticos nao-IID ---
def generate_data(num_clients=NUM_CLIENTS):
    """Gera y = 2x + 3 + ruido e divide os dados ORDENADOS por x entre os
    clientes (cada cliente recebe uma faixa diferente de x: particao nao-IID)."""
    X = torch.randn(500, 1) * 10
    y = 2 * X + 3 + torch.randn(500, 1)
    idx = torch.argsort(X.squeeze())
    Xs, ys = X[idx], y[idx]
    n = len(X) // num_clients
    clients = [(Xs[i * n:(i + 1) * n], ys[i * n:(i + 1) * n]) for i in range(num_clients)]
    return clients, (X, y)


# --- 3. Modelo ---
class LinearModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1)

    def forward(self, x):
        return self.linear(x)


def flatten(state_dict):
    return torch.cat([v.flatten() for v in state_dict.values()])


def unflatten(vec, like):
    out, i = {}, 0
    for k, v in like.items():
        out[k] = vec[i:i + v.numel()].view_as(v).clone()
        i += v.numel()
    return out


# --- 4. Cliente ---
class Client:
    def __init__(self, client_id, data, lr=LEARNING_RATE, epochs=EPOCHS_PER_CLIENT):
        self.client_id = client_id
        self.data_x, self.data_y = data
        self.model = LinearModel()
        self.criterion = nn.MSELoss()
        self.lr, self.epochs = lr, epochs

    def set_model(self, model):
        self.model.load_state_dict(copy.deepcopy(model.state_dict()))

    def get_local_loss(self):
        self.model.eval()
        with torch.no_grad():
            return self.criterion(self.model(self.data_x), self.data_y).item()

    def train(self):
        self.model.train()
        opt = optim.SGD(self.model.parameters(), lr=self.lr)
        for _ in range(self.epochs):
            opt.zero_grad()
            loss = self.criterion(self.model(self.data_x), self.data_y)
            loss.backward()
            opt.step()
        return copy.deepcopy(self.model.state_dict())

    @staticmethod
    def private_update(local_sd, global_sd, clip, sigma):
        """DP-FedAvg: delta = local - global; clipping L2 em C; + N(0, (sigma*C)^2)."""
        delta = flatten(local_sd) - flatten(global_sd)
        if clip is not None:
            delta = delta / max(1.0, delta.norm().item() / clip)
            if sigma > 0:
                delta = delta + torch.randn_like(delta) * sigma * clip
        return delta


# --- 5. Servidor ---
class Server:
    def __init__(self, clients, global_model, all_data, selection="pegasus",
                 k=CLIENTS_PER_ROUND, sel_noise=SELECTION_NOISE_SCALE,
                 clip=CLIPPING_NORM, sigma=NOISE_MULTIPLIER, verbose=False):
        self.clients = clients
        self.global_model = global_model
        self.all_x, self.all_y = all_data
        self.selection, self.k, self.sel_noise = selection, k, sel_noise
        self.clip, self.sigma, self.verbose = clip, sigma, verbose
        self.criterion = nn.MSELoss()
        self.loss_history = []
        self.selection_count = np.zeros(len(clients), dtype=int)

    def select_clients(self):
        if self.selection == "all":
            return list(self.clients)
        if self.selection == "random":
            idx = np.random.choice(len(self.clients), self.k, replace=False)
            return [self.clients[i] for i in idx]
        # "pegasus": maior perda local + ruido gaussiano
        scored = []
        for c in self.clients:
            c.set_model(self.global_model)
            scored.append((c.get_local_loss() + np.random.normal(0, self.sel_noise), c))
        scored.sort(key=lambda t: t[0], reverse=True)
        return [c for _, c in scored[:self.k]]

    def train(self, rounds=NUM_ROUNDS):
        for r in range(rounds):
            selected = self.select_clients()
            for c in selected:
                self.selection_count[c.client_id] += 1
            g_sd = copy.deepcopy(self.global_model.state_dict())
            deltas = []
            for c in selected:
                c.set_model(self.global_model)
                deltas.append(Client.private_update(c.train(), g_sd, self.clip, self.sigma))
            new_vec = flatten(g_sd) + torch.stack(deltas).mean(dim=0)   # FedAvg
            self.global_model.load_state_dict(unflatten(new_vec, g_sd))
            self.evaluate(r + 1, [c.client_id for c in selected])

    def evaluate(self, rnd, ids):
        with torch.no_grad():
            loss = self.criterion(self.global_model(self.all_x), self.all_y).item()
        self.loss_history.append(loss)
        if self.verbose:
            w, b = self.coefs()
            print(f"Rodada {rnd:2d} | clientes {ids} | y = {w:.2f}x + {b:.2f} | MSE = {loss:.4f}")

    def coefs(self):
        return self.global_model.linear.weight.item(), self.global_model.linear.bias.item()


def run(seed=42, selection="pegasus", clip=CLIPPING_NORM, sigma=NOISE_MULTIPLIER,
        sel_noise=SELECTION_NOISE_SCALE, k=CLIENTS_PER_ROUND, rounds=NUM_ROUNDS,
        lr=LEARNING_RATE, verbose=False):
    torch.manual_seed(seed)
    np.random.seed(seed)
    client_data, all_data = generate_data()
    clients = [Client(i, d, lr=lr) for i, d in enumerate(client_data)]
    server = Server(clients, LinearModel(), all_data, selection=selection, k=k,
                    sel_noise=sel_noise, clip=clip, sigma=sigma, verbose=verbose)
    server.train(rounds)
    return server, all_data


def plot_result(server, all_data, path):
    X, y = all_data
    xr = torch.linspace(-20, 20, 100).view(-1, 1)
    with torch.no_grad():
        yp = server.global_model(xr)
    w, b = server.coefs()
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    ax[0].scatter(X.numpy(), y.numpy(), alpha=0.4, label="Dados originais")
    ax[0].plot(xr.numpy(), yp.numpy(), "r-", lw=3, label=f"Aprendida: y = {w:.2f}x + {b:.2f}")
    ax[0].plot(xr.numpy(), 2 * xr.numpy() + 3, "g--", lw=2, label="Verdadeira: y = 2x + 3")
    ax[0].set(xlabel="X", ylabel="Y", xlim=(-20, 20), ylim=(-30, 30),
              title="Regressão federada com DP e seleção PEGASUS simplificada")
    ax[0].legend(); ax[0].grid(True)
    ax[1].plot(range(1, len(server.loss_history) + 1), server.loss_history, "o-")
    ax[1].set(xlabel="Rodada de treinamento", ylabel="Perda global (MSE)", yscale="log",
              title="Convergência do modelo")
    ax[1].grid(True, which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    server, all_data = run(verbose=True)
    w, b = server.coefs()
    print(f"\nModelo final: y = {w:.2f}x + {b:.2f} | MSE final = {server.loss_history[-1]:.4f}")
    plot_result(server, all_data, "figura_resultado.png")
