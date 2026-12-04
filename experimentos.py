"""Experimentos comparativos para a secao 'Resultados Obtidos'.
Gera: resultados.csv, tabela_resultados.md, figura_resultado.png,
figura_comparacao.png e figura_selecao.png."""
import copy

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import pegasus_simplificado as ps

SEEDS = [42, 7, 123, 2024, 99]

# (rotulo, kwargs de run)
CONFIGS = [
    ("FedAvg, todos os clientes, sem DP",        dict(selection="all",     clip=None, sigma=0.0)),
    ("PEGASUS simpl., sem DP",                   dict(selection="pegasus", clip=None, sigma=0.0)),
    ("Aleatória, DP σ=0,5",                      dict(selection="random",  clip=1.0,  sigma=0.5)),
    ("PEGASUS simpl., DP σ=0,1",                 dict(selection="pegasus", clip=1.0,  sigma=0.1)),
    ("PEGASUS simpl., DP σ=0,5 (padrão)",        dict(selection="pegasus", clip=1.0,  sigma=0.5)),
    ("PEGASUS simpl., DP σ=1,0",                 dict(selection="pegasus", clip=1.0,  sigma=1.0)),
]


def run_legacy(seed):
    """Reproduz a versao ORIGINAL do artigo: clipping/ruido nos pesos absolutos
    (por tensor) e lr = 0.01."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    client_data, all_data = ps.generate_data()
    clients = [ps.Client(i, d, lr=0.01) for i, d in enumerate(client_data)]
    srv = ps.Server(clients, ps.LinearModel(), all_data, selection="pegasus")
    for _ in range(ps.NUM_ROUNDS):
        sel = srv.select_clients()
        ups = []
        for c in sel:
            c.set_model(srv.global_model)
            sd = c.train()
            for k in sd:
                p = sd[k]
                p = p / max(1.0, p.norm().item() / 1.0)
                sd[k] = p + torch.randn(p.size()) * 0.5
            ups.append(sd)
        g = {k: torch.stack([u[k] for u in ups]).mean(0) for k in ups[0]}
        srv.global_model.load_state_dict(g)
        srv.evaluate(0, [])
    return srv


def summarize(servers):
    final = np.array([s.loss_history[-1] for s in servers])
    last10 = np.array([np.mean(s.loss_history[-10:]) for s in servers])
    w = np.array([s.coefs()[0] for s in servers])
    b = np.array([s.coefs()[1] for s in servers])
    return final, last10, w, b


def main():
    results = {}
    print("Rodando versão original (com erro)...")
    results["DP sobre pesos absolutos (versão inicial)"] = [run_legacy(s) for s in SEEDS]
    for label, kw in CONFIGS:
        print("Rodando", label)
        results[label] = [ps.run(seed=s, **kw)[0] for s in SEEDS]

    # Tabela
    rows = ["| Configuração | MSE final | MSE médio (últ. 10 rodadas) | w (real = 2) | b (real = 3) |",
            "|---|---|---|---|---|"]
    csv = ["configuracao,mse_final_media,mse_final_dp,mse_ult10_media,mse_ult10_dp,w_media,w_dp,b_media,b_dp"]
    for label, servers in results.items():
        f, l10, w, b = summarize(servers)
        rows.append(f"| {label} | {f.mean():.2f} ± {f.std():.2f} | {l10.mean():.2f} ± {l10.std():.2f} "
                    f"| {w.mean():.2f} ± {w.std():.2f} | {b.mean():.2f} ± {b.std():.2f} |")
        csv.append(f"\"{label}\",{f.mean():.4f},{f.std():.4f},{l10.mean():.4f},{l10.std():.4f},"
                   f"{w.mean():.4f},{w.std():.4f},{b.mean():.4f},{b.std():.4f}")
    open("tabela_resultados.md", "w", encoding="utf-8").write("\n".join(rows) + "\n")
    open("resultados.csv", "w", encoding="utf-8").write("\n".join(csv) + "\n")
    print("\n".join(rows))

    # Figura 1: execucao padrao (seed 42)
    srv, all_data = ps.run(seed=42)
    ps.plot_result(srv, all_data, "figuras/figura_resultado.png")

    # Figura 2: curvas medias (log)
    fig, ax = plt.subplots(figsize=(11, 5))
    for label, servers in results.items():
        H = np.array([s.loss_history for s in servers])
        ax.plot(range(1, H.shape[1] + 1), np.median(H, axis=0), lw=2, label=label)
    ax.set(yscale="log", xlabel="Rodada de treinamento", ylabel="Perda global (MSE, mediana de 5 execuções)",
           title="Convergência por configuração")
    ax.grid(True, which="both", alpha=0.4)
    ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout(); fig.savefig("figuras/figura_comparacao.png", dpi=200); plt.close(fig)

    # Figura 3: frequencia de selecao por cliente (PEGASUS padrao vs aleatoria)
    peg = np.mean([s.selection_count for s in results["PEGASUS simpl., DP σ=0,5 (padrão)"]], axis=0)
    rnd = np.mean([s.selection_count for s in results["Aleatória, DP σ=0,5"]], axis=0)
    x = np.arange(ps.NUM_CLIENTS)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - 0.2, peg, 0.4, label="PEGASUS simplificado")
    ax.bar(x + 0.2, rnd, 0.4, label="Aleatória")
    ax.set(xticks=x, xlabel="Cliente (0 = menores valores de x, 9 = maiores)",
           ylabel="Vezes selecionado (média, 50 rodadas)", title="Frequência de seleção dos clientes")
    ax.legend(); ax.grid(True, axis="y", alpha=0.4)
    fig.tight_layout(); fig.savefig("figuras/figura_selecao.png", dpi=200); plt.close(fig)
    print("\nSeleção PEGASUS por cliente:", np.round(peg, 1))
    print("Seleção aleatória por cliente:", np.round(rnd, 1))
    w, b = srv.coefs()
    print(f"Execução padrão (seed 42): y = {w:.2f}x + {b:.2f}, MSE final = {srv.loss_history[-1]:.2f}")


if __name__ == "__main__":
    main()
