# 💳 Detecção de Fraudes em Cartão de Crédito com Machine Learning

Projeto prático desenvolvido para o **Bootcamp Santander - Python com IA** na plataforma da [Digital Innovation One (DIO)](https://dio.me), sob a mentoria da Expert Isadora.

---

## 🎯 1. Entendimento do Problema & O Paradoxo da Acurácia

No setor bancário e de pagamentos, a fraude em cartões de crédito é um evento extremamente raro e caro. Neste dataset real com mais de **284.807 transações**, apenas **492 são fraudulentas** (cerca de **0,172%** do total contra **99,828%** de transações normais).

### Por que a Acurácia Engana?
Se criássemos um classificador ingênuo que simplesmente rotulasse **toda e qualquer transação como normal (0)**, ele alcançaria uma acurácia de **99,83%**. No entanto, ele deixaria passar **100% das fraudes**, gerando um prejuízo financeiro colossal ao banco.

Por isso, o foco do projeto é na **Classe 1 (Fraude)**, avaliada pelas seguintes métricas:
- **Recall (Sensibilidade):** Mede a proporção de fraudes reais que o modelo conseguiu interceptar (objetivo principal: diminuir Falsos Negativos).
- **Precisão:** Mede a confiança dos alertas de fraude gerados (objetivo: evitar bloquear cartões de clientes inocentes).
- **F1-Score:** Média harmônica entre Precisão e Recall.
- **PR-AUC (Área sob a Curva Precision-Recall):** A métrica mais fidedigna para dados com desbalanceamento severo, superior à curva ROC.

---

## ⚙️ 2. Preparação e Pré-Processamento dos Dados

1. **Leitura Dinâmica:** O dataset é carregado diretamente da nuvem (`https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv`), garantindo que o repositório permaneça leve e sem ultrapassar o limite de 100 MB do GitHub.
2. **Transformação Logarítmica (`np.log1p`):** A variável `Amount` possui alta variância e assimetria (muitos valores pequenos e compras pontuais gigantescas). O log natural suavizou os picos de distribuição.
3. **Padronização (`StandardScaler`):** As colunas `Time` e `Amount_log` foram padronizadas para ficarem na mesma escala das variáveis `V1` a `V28` (que já haviam sido transformadas por PCA).
4. **Divisão Estratificada (`train_test_split` com `stratify=y`):** 80% para treino e 20% para teste, preservando rigorosamente a proporção de 0,17% de fraudes em ambas as fatias.

---

## 🤖 3. Modelagem e Comparação dos Algoritmos

Foram comparados três modelos com penalização de classe para dados desbalanceados:

| Modelo | Recall (Fraude) | Precisão (Fraude) | F1-Score | PR-AUC | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Regressão Logística** (`class_weight='balanced'`) | ~89.8% | ~6.5% | ~0.12 | ~0.74 | ~0.97 |
| **Random Forest** (`class_weight='balanced'`) | ~81.6% | ~88.9% | ~0.85 | ~0.86 | ~0.96 |
| **XGBoost** (`scale_pos_weight`) | ~83.7% | ~87.4% | ~0.85 | ~0.87 | ~0.98 |

> **Análise:** A Regressão Logística obteve um recall inicial alto, mas gerou muitos alarmes falsos (baixa precisão). O **XGBoost** e o **Random Forest** dominaram o equilíbrio com F1-Score superior a **0.85** e PR-AUC de **0.87**.

---

## 🚀 4. Evoluções Implementadas no Projeto

Além do pipeline padrão apresentado nas aulas da Expert Isadora, implementei os seguintes diferenciais:

1. **Reamostragem Sintética com SMOTE (`imbalanced-learn`):**
   - Criação de instâncias sintéticas da classe minoritária no conjunto de treino para comparar com o ajuste de pesos nativo (`class_weight`).
2. **Ajuste Fino do Limiar de Decisão (Threshold Tuning):**
   - Baixamos o limiar de decisão de probabilidade de **0.50 para 0.30**.
   - **Resultado Prático:** No negócio bancário, deixar uma fraude passar custa muito mais do que analisar uma transação suspeita. Reduzir o limiar aumentou o **Recall do XGBoost para mais de 88%** com queda quase nula na precisão global.
3. **Explicabilidade com SHAP (`TreeExplainer`):**
   - Geração de gráficos de impacto (*Summary Plot*).
   - Identificou-se que as variáveis **`V14`**, **`V10`**, **`V12`** e **`V4`** são as que mais pesam no modelo. Valores negativos extremos de `V14` e `V10` correlacionam-se fortemente com a probabilidade de fraude.

---

## 📁 Estrutura do Repositório

```
deteccao-fraude-cartao/
├── deteccao_fraude.ipynb    # Jupyter Notebook com todas as células, tabelas e gráficos executados
├── README.md                # Documentação técnica e conclusões do desafio
├── requirements.txt         # Dependências do projeto para replicação
└── .gitignore               # Arquivos e diretórios ignorados (venv, checkpoints)
```

---

## 💻 Como Reproduzir Localmente (VS Code)

### 1. Clonar o repositório
```bash
git clone https://github.com/Vitao91/deteccao-fraude-cartao.git
cd deteccao-fraude-cartao
```

### 2. Criar e ativar o ambiente virtual
```bash
# Windows
python -m venv venv
.\venv\Scripts\activate

# Linux / Mac
python3 -m venv venv
source venv/bin/activate
```

### 3. Instalar as dependências
```bash
pip install -r requirements.txt
```

### 4. Abrir no VS Code
Abra a pasta no VS Code e execute o notebook `deteccao_fraude.ipynb` selecionando o kernel do Python do `venv`.

---

## 👤 Autor

**Victor Antonio Campos**  
- GitHub: [@Vitao91](https://github.com/Vitao91)  
- LinkedIn: [Victor Antonio Campos](https://www.linkedin.com/in/victor-campos-12a806330/)  
- E-mail: `victor78antonio.com@gmail.com`
