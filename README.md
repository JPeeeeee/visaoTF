# Trabalho de Visão Computacional (UFPR) — Classificação de Modelos de Carros com ResNet50

Implementação em Python baseada no artigo *"Um sistema para reconhecimento de carros utilizando Deep Learning"* (Santos, Uematsu e Oliveira), adaptada para utilizar **um único modelo ResNet50** (Transfer Learning com pesos pré-treinados na ImageNet) para classificar diretamente os quatro modelos de veículos do dataset público **DVM-CAR**.

---

## 1. Base de Dados (DVM-CAR)

Foram baixadas e extraídas diretamente do repositório oficial do **DVM-CAR** (Huang et al., 2022 — DOI: `10.6084/m9.figshare.19586296`) todas as **21.964 imagens** referentes aos 4 veículos especificados na Tabela 1 e Seção 3.2 do artigo:

| Fabricante / Modelo | Classe | Total de Imagens | Diretório Local |
| :--- | :---: | :---: | :--- |
| **Honda Civic** | `Civic` | 5.353 | `dataset/DVM-CAR/Honda/Civic/` |
| **Volkswagen Polo** | `Polo` | 5.997 | `dataset/DVM-CAR/Volkswagen/Polo/` |
| **Audi Q3** | `Q3` | 8.241 | `dataset/DVM-CAR/Audi/Q3/` |
| **Jeep Renegade** | `Renegade` | 2.373 | `dataset/DVM-CAR/Jeep/Renegade/` |
| **Total** | **4 classes** | **21.964** | `dataset/DVM-CAR/` |

---

## 2. Metodologia e Pré-processamento

Seguindo a metodologia descrita no artigo:
1. **Mapeamento em DataFrame:** Os diretórios estruturados por `Marca/Modelo/Ano/Cor/imagem.jpg` são convertidos em um DataFrame (`pandas`) associando os caminhos das imagens aos seus rótulos.
2. **Divisão Estratificada (60% / 20% / 20%):**
   - **Treino:** 60% das imagens
   - **Validação:** 20% das imagens
   - **Teste:** 20% das imagens
3. **Redimensionamento e Normalização:** Cada imagem (originalmente 300×300 pixels) é redimensionada para **224×224 pixels** e padronizada com a função `preprocess_input` da `ResNet50`.
4. **Data Augmentation:** No conjunto de treino são aplicadas transformações aleatórias de espelhamento horizontal (`RandomFlip`), rotação (`RandomRotation`), zoom (`RandomZoom`) e brilho (`RandomBrightness`).

---

## 3. Arquitetura do Modelo (ResNet50 Única)

- **Backbone:** `ResNet50(weights='imagenet', include_top=False, input_shape=(224, 224, 3))`
- **Topo de Classificação:**
  - `GlobalAveragePooling2D`
  - `Dense(256, activation='relu')` + `Dropout(0.3)`
  - `Dense(4, activation='softmax')` (saída direta para `Civic`, `Polo`, `Q3` e `Renegade`)
- **Otimizador e Loss:** `Adam` e `categorical_crossentropy`.
- **Treinamento em 2 Fases:**
  1. Treinamento das camadas densas do topo com o backbone da ResNet50 congelado (`lr = 1e-3`).
  2. *Fine-tuning* descongelando as últimas 40 camadas da ResNet50 (`lr = 1e-4`).

---

## 4. Como Executar

### Passo 1: Baixar o Dataset (caso ainda não esteja na pasta `dataset/DVM-CAR`)
```bash
python3 download_dataset.py
```

### Passo 2: Treinar e Avaliar o Modelo ResNet50
Para treinar usando todas as imagens:
```bash
python3 train_resnet50.py --epochs-head 5 --epochs-finetune 5 --batch-size 32
```

*(Opcional)* Para rodar o experimento balanceado com 4.000 imagens (3 épocas no topo + 3 de *fine-tuning*):
```bash
python3 train_resnet50.py --max-per-class 1000 --epochs-head 3 --epochs-finetune 3 --batch-size 32
```

*(Opcional)* Para rodar o estudo de ablação sem *fine-tuning* (6 épocas apenas no topo) e gerar as análises complementares (inspeção de erros e limiar de confiança):
```bash
python3 train_resnet50.py --max-per-class 1000 --epochs-head 6 --epochs-finetune 0 --batch-size 32 --output-dir resultados/sem_finetuning
python3 analisar_experimentos.py
```

---

## 5. Resultados e Artefatos Gerados para o Relatório

Ao término da execução, os scripts salvam automaticamente na pasta `resultados/`:
- `resultados/loss_acuracia.png`: Gráficos de curvas de *Loss* e *Acurácia* (treino vs. validação) ao longo das épocas.
- `resultados/matriz_confusao.png`: Matriz de Confusão avaliada no conjunto de teste (20%).
- `resultados/comparacao_finetuning.png`: Comparação entre o modelo sem *fine-tuning* (88,25%) e com *fine-tuning* (91,62%).
- `resultados/exemplos_erros.png`: Prancha qualitativa com exemplos reais de erro no conjunto de teste e graus de confiança.
- `resultados/relatorio_classificacao.txt`, `comparacao_ablacao.txt` e `analise_erros_limiar.txt`: Métricas detalhadas no teste.
- `resultados/resnet50_carros.keras`: Modelo ResNet50 treinado e salvo.
