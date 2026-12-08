# PEGASUS Simplificado: Privacidade Diferencial em Aprendizado Federado

Código do artigo **"Análise de Algoritmo PEGASUS Simplificado para Privacidade Diferencial em Aprendizado Federado"**, um estudo prático feito para a disciplina *Tópicos Especiais: Métodos de Ataque e Defesa em Inteligência Artificial* (UFPA, Prof. André Riker).

Autores: Severino Freire de Amorim Sobrinho e João Batista Barbosa e Silva.

## O que o código faz
- Simula aprendizado federado com 10 clientes e dados sintéticos **não-IID** (y = 2x + 3 + ruído).
- **Privacidade diferencial no estilo DP-FedAvg**: cada cliente limita a norma L2 da sua atualização (*clipping*, C = 1,0) e adiciona ruído gaussiano com desvio-padrão σ·C.
- **Seleção de clientes inspirada no PEGASUS** (Alves et al., 2024), em versão simplificada: a cada rodada o servidor escolhe os 3 clientes com maior perda local, depois de somar ruído gaussiano a essa perda. O critério por perda é semelhante ao Power-of-Choice (Cho et al., 2022).
- Agregação por FedAvg e avaliação do MSE global a cada rodada.

## Como executar
```bash
pip install -r requirements.txt
python pegasus_simplificado.py   # uma execução padrão (sigma = 0,5); gera figura_resultado.png
python experimentos.py           # 7 configurações x 5 sementes; gera a tabela e as figuras do artigo
```
Tempo de execução: menos de 1 minuto em CPU.

## Arquivos
| Arquivo | Conteúdo |
|---|---|
| `pegasus_simplificado.py` | Implementação (cliente, servidor, seleção, DP) |
| `experimentos.py` | Experimentos comparativos (Tabela 1 e Figuras 1 a 3 do artigo) |
| `tabela_resultados.md`, `resultados.csv` | Resultados obtidos |
| `figuras/` | Figuras usadas no artigo |

## Limitações
- O orçamento de privacidade (ε, δ) não é contabilizado, portanto a proteção é empírica.
- A seleção usa a perda local, e não o orçamento de privacidade como no PEGASUS original.

## Referências
- Alves, V. R. M., Costa, J. B. D. da, Gonzalez, L. F. G., Souza, A. M. de, and Villas, L. A. (2024). Seleção de clientes adaptativa baseada em privacidade diferencial para aprendizado federado. In *Anais Estendidos do XLII Simpósio Brasileiro de Redes de Computadores e Sistemas Distribuídos (WTG/SBRC)*, pages 225–232. SBC.
- Cho, Y. J., Wang, J., and Joshi, G. (2022). Towards understanding biased client selection in federated learning. In *Proceedings of the 25th International Conference on Artificial Intelligence and Statistics (AISTATS)*, pages 10351–10375. PMLR.
- McMahan, B., Moore, E., Ramage, D., Hampson, S., and Arcas, B. A. y. (2017). Communication-efficient learning of deep networks from decentralized data. In *Proceedings of the 20th International Conference on Artificial Intelligence and Statistics (AISTATS)*, pages 1273–1282. PMLR.
- McMahan, H. B., Ramage, D., Talwar, K., and Zhang, L. (2018). Learning differentially private recurrent language models. In *International Conference on Learning Representations (ICLR)*.

As demais referências do trabalho estão listadas no artigo.
