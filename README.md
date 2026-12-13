# Detecção de Fraude em Cartão de Crédito com Machine Learning

Projeto de classificação binária em dados altamente desbalanceados para identificar transações fraudulentas e explicar as decisões do modelo utilizando SHAP.

## 1. O Problema e o Impacto do Desbalanceamento
A base contém **284.807 transações**, das quais **99,83% são normais** e apenas **0,17% (492 casos) são fraudes**. 

Nesse cenário, a **acurácia engana**: um modelo que simplesmente classifica todas as compras como legítimas atinge 99,83% de acurácia sem detectar nenhuma fraude. Por isso, a avaliação foi focada na **Classe 1 (Fraude)** usando:
* **Recall:** proporção de fraudes reais que o modelo conseguiu capturar (evita prejuízo financeiro direto).
* **Precision (Precisão):** proporção de alertas de fraude que realmente eram golpes (evita bloquear clientes bons por engano).
* **F1-Score:** equilíbrio harmônico entre Precisão e Recall.

## 2. Preparação dos Dados
* **Carregamento direto via URL:** Leitura remota do dataset sem armazenar arquivos pesados no repositório.
* **Transformação Logarítmica (`np.log1p`):** Aplicada na coluna `Amount` para reduzir a assimetria causada por valores extremos.
* **Divisão Estratificada (`stratify=y`):** Separação de 80% para treino e 20% para teste preservando a proporção exata de 0,17% de fraudes em ambos os conjuntos.
* **Padronização (`StandardScaler`):** Aplicada exclusivamente em `Time` e `Amount_log` (ajustada apenas no treino e encapsulada em um `Pipeline` com `ColumnTransformer` para evitar *data leakage*).

## 3. Comparação entre Modelos (Classe 1 - Fraude)

| Modelo | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: |
| **Regressão Logística (Baseline)** | 82,43% | 62,24% | 0,7093 |
| **Random Forest (`class_weight='balanced'`)** | 96,05% | 74,49% | 0,8391 |
| **XGBoost (`scale_pos_weight`)** | 87,10% | 82,65% | 0,8482 |

* **Curva Precision-Recall vs. Curva ROC:** A Curva Precision-Recall demonstrou de forma muito mais clara a superioridade do XGBoost e do Random Forest sobre o baseline, já que a Curva ROC sofre distorção pelo grande volume de negativos verdadeiros.

## 4. Ajuste de Hiperparâmetros, Limiar de Decisão e Explicabilidade (SHAP)
* **GridSearchCV:** Otimização do Pipeline com XGBoost focada em maximizar o `recall` (`scoring='recall'`).
* **Limiar de Decisão (0,5 vs. 0,3):** Ao reduzir o limiar de probabilidade de `0.5` para `0.3`, o modelo aumentou o **Recall** (capturando mais transações fraudulentas) às custas de uma leve redução na **Precision**. Em detecção de fraude, essa troca é vantajosa porque prioriza barrar um número maior de golpes reais, mesmo gerando alguns alertas preventivos adicionais.
* **Explicabilidade com SHAP:** A análise global (`summary_plot`) revelou que as variáveis `V14`, `V4` e `V10` foram as mais decisivas para identificar fraudes. Além disso, o gráfico individual (`waterfall`) permitiu auditar uma transação fraudulenta específica, detalhando quanto cada variável contribuiu para elevar a probabilidade de fraude.

## 5. Diferenciais Implementados
* Uso de `ColumnTransformer` dentro do `Pipeline` do scikit-learn para escalar apenas `Time` e `Amount_log`, mantendo as componentes PCA (`V1`–`V28`) intactas e eliminando qualquer risco de vazamento de dados na validação cruzada.
* Análise individual de transação fraudulenta com `shap.plots.waterfall`, além da visão global (`summary_plot`).

## Tecnologias Utilizadas
* Python, Pandas, NumPy, Matplotlib
* Scikit-Learn, XGBoost, SHAP

