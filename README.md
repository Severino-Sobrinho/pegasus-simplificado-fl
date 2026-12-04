# PEGASUS Simplificado: Privacidade Diferencial em Aprendizado Federado

Código do artigo **"Análise de Algoritmo PEGASUS Simplificado para Privacidade Diferencial em Aprendizado Federado"**, um estudo prático feito para a disciplina *Tópicos Especiais: Métodos de Ataque e Defesa em Inteligência Artificial* (UFPA, Prof. André Riker).

Autores: Severino Freire de Amorim Sobrinho e João Batista Barbosa e Silva.

## O que o código faz
- Simula aprendizado federado com 10 clientes e dados sintéticos **não-IID** (y = 2x + 3 + ruído).
- **Privacidade diferencial no estilo DP-FedAvg**: cada cliente limita a norma L2 da sua atualização (*clipping*, C = 1,0) e adiciona ruído gaussiano com desvio-padrão σ·C.
- **Seleção de clientes inspirada no PEGASUS** (Alves et al., 2024), em versão simplificada: a cada rodada o servidor escolhe os 3 clientes com maior perda local, depois de somar ruído gaussiano a essa perda.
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
- Alves, V. R. M. et al. (2024). Seleção de clientes adaptativa baseada em privacidade diferencial para aprendizado federado. WTG/SBRC 2024, SBC.
- McMahan, H. B. et al. (2018). Learning differentially private recurrent language models. ICLR.
