# ----------------------------------
# BOOSTING METHOD - C/ TUNING TRIPLO
# ----------------------------------
library(gbm)
library(pROC)
library(writexl)
library(openxlsx)

# Parte 1: Tratamento de informacao
# ---------------------------------------
# Criacao de uma dataframe para treino e teste
train_data <- data.frame(X[train, ], Class = Y[train])
test_data <- data.frame(X[test, ], Class = Y[test])

# Verificar os níveis da variável Class
print(levels(train_data$Class))
print(levels(test_data$Class))

# Garantir que a variável Class seja do tipo factor
train_data$Class <- as.factor(train_data$Class)
test_data$Class <- as.factor(test_data$Class)

# Converter os níveis para 0 e 1
train_data$Class <- as.numeric(train_data$Class) - 1
test_data$Class <- as.numeric(test_data$Class) - 1

# Verificar novamente os níveis
print(levels(train_data$Class))
print(levels(test_data$Class))

# Criar pasta onde vão ficar armazenados os plots
dir_path <- "Images/BoostingTuned"

if (!file.exists(dir_path)) {
  dir.create(dir_path, showWarnings = FALSE)
}

# Criar pasta onde vão ficar armazenados os plots
dir_path <- "Images/BoostingTuned/BoostingTunedMax"

if (!file.exists(dir_path)) {
  dir.create(dir_path, showWarnings = FALSE)
}

# Varias Distribuicoes do modelo
gbm_distribution <- c("bernoulli", "gaussian", "laplace", "huberized", "adaboost")

# DataFrame para guardar os resultados futuros
results_BoostingTunedMax <- data.frame(Distribution = character(),
                               Train_nTrees = numeric(),
                               Train_interDepth = numeric(),
                               Train_learnRate = numeric(),
                               Train_Accuracy = numeric(),
                               Train_Precision = numeric(),
                               Train_Recall = numeric(),
                               Train_Specificity = numeric(),
                               Train_AUC = numeric(),
                               Test_nTrees = numeric(),
                               Test_interDepth = numeric(),
                               Test_learnRate = numeric(),
                               Test_Accuracy = numeric(),
                               Test_Precision = numeric(),
                               Test_Recall = numeric(),
                               Test_Specificity = numeric(),
                               Test_AUC = numeric(),
                               stringsAsFactors = FALSE)

varsNames <- c("Distribution", "Train_nTrees", "Train_interDepth", "Train_learnRate",
              "Train_Accuracy", "Train_Precision", "Train_Recall", "Train_Specificity",
              "Train_AUC", "Test_nTrees", "Test_interDepth", "Test_LearnRate", "Test_Accuracy", 
              "Test_Precision", "Test_Recall", "Test_Specificity", "Test_AUC")

results_BoostingTunedMax <- rbind(results_BoostingTunedMax,varsNames)

# Armazena todas as matrizes de contingência geradas para todas as distribuições
arrayTrainConfMats <- list()
arrayTestConfMats <- list()

for (i_dist in gbm_distribution) {

# Função para treinar modelo e retornar o melhor AUC
# Train Set
train_BoostTunedMax_model <- function(learning_rate, n_trees, interaction_depth) {
  BoostTunedMax_model <- gbm(Class ~ ., data = train_data, distribution = i_dist,
                     n.trees = n_trees, interaction.depth = interaction_depth,
                     shrinkage = learning_rate)
  train_probabilities <- predict(BoostTunedMax_model, newdata = train_data, n.trees = n_trees, type = "response")
  roc_train <- roc(train_data$Class, train_probabilities, levels = c(0, 1))
  return(auc(roc_train))
}
# Test Set
test_BoostTunedMax_model <- function(learning_rate, n_trees, interaction_depth) {
  BoostTunedMax_model <- gbm(Class ~ ., data = test_data, distribution = i_dist,
                     n.trees = n_trees, interaction.depth = interaction_depth,
                     shrinkage = learning_rate)
  test_probabilities <- predict(BoostTunedMax_model, newdata = test_data, n.trees = n_trees, type = "response")
  roc_test <- roc(test_data$Class, test_probabilities, levels = c(0, 1))
  return(auc(roc_test))
}

# Parte 2: Encontrar melhores hiperparametros
# ---------------------------------------
# Definir candidatos
learning_rate_values <- c(0.01, 0.025, 0.05, 0.075, 0.1)  # Taxa de aprendizado
n_trees_values <- c(150, 200, 250, 300, 350)            # Número de árvores
interaction_depth_values <- c(3, 4, 5, 6, 7)       # Profundidade de interação

# Armazenar resultados num quadro de dados
train_results <- data.frame(
  learning_rate = numeric(),
  n_trees = numeric(),
  interaction_depth = numeric(),
  auc_value = numeric()
)
test_results <- data.frame(
  learning_rate = numeric(),
  n_trees = numeric(),
  interaction_depth = numeric(),
  auc_value = numeric()
)

# Encontrar hiperparâmetros ótimos através de Grid Search
# Train Set
best_train_BoostTunedMax_auc <- 0
best_train_BoostTunedMax_params <- c()

for (learning_rate in learning_rate_values) {
  for (n_trees in n_trees_values) {
    for (interaction_depth in interaction_depth_values) {
      auc_value <- train_BoostTunedMax_model(learning_rate, n_trees, interaction_depth)
      
      if (auc_value > best_train_BoostTunedMax_auc) {
        best_train_BoostTunedMax_auc <- auc_value
        best_train_BoostTunedMax_params <- c(learning_rate = learning_rate, n_trees = n_trees, interaction_depth = interaction_depth)
      }
      
      # Armazenar os resultados
      train_results <- rbind(train_results, c(learning_rate, n_trees, interaction_depth, auc_value))
    }
  }
}

paste0("Melhor AUC (Treino):", best_train_BoostTunedMax_auc, "\n")
paste0("Melhores Parâmetros (Treino):", best_train_BoostTunedMax_params, "\n")

# Nomear as colunas do quadro de dados
colnames(train_results) <- c('learning_rate', 'n_trees', 'interaction_depth', 'auc_value')

print(train_results)

# Test Set
# Encontrar hiperparâmetros ótimos através de Grid Search
best_test_BoostTunedMax_auc <- 0
best_test_BoostTunedMax_params <- c()

for (learning_rate in learning_rate_values) {
  for (n_trees in n_trees_values) {
    for (interaction_depth in interaction_depth_values) {
      auc_value <- test_BoostTunedMax_model(learning_rate, n_trees, interaction_depth)
      
      if (auc_value > best_test_BoostTunedMax_auc) {
        best_test_BoostTunedMax_auc <- auc_value
        best_test_BoostTunedMax_params <- c(learning_rate = learning_rate, n_trees = n_trees, interaction_depth = interaction_depth)
      }
      
      # Armazenar os resultados
      test_results <- rbind(test_results, c(learning_rate, n_trees, interaction_depth, auc_value))
    }
  }
}

paste0("Melhor AUC (Teste):", best_test_BoostTunedMax_auc, "\n")
paste0("Melhores Parâmetros (Teste):", best_test_BoostTunedMax_params, "\n")

# Nomear as colunas do quadro de dados
colnames(test_results) <- c('learning_rate', 'n_trees', 'interaction_depth', 'auc_value')

print(test_results)


# Parte 3: Treinar modelo final com hiperparâmetros ótimos
# --------------------------------------------------------
final_train_BoostTunedMax_model <- gbm(Class ~ ., data = train_data, distribution = i_dist,
                              n.trees = best_train_BoostTunedMax_params[["n_trees"]],
                              interaction.depth = best_train_BoostTunedMax_params[["interaction_depth"]],
                              shrinkage = best_train_BoostTunedMax_params[["learning_rate"]])
final_test_BoostTunedMax_model <- gbm(Class ~ ., data = test_data, distribution = i_dist,
                               n.trees = best_test_BoostTunedMax_params[["n_trees"]],
                               interaction.depth = best_test_BoostTunedMax_params[["interaction_depth"]],
                               shrinkage = best_test_BoostTunedMax_params[["learning_rate"]])

# Parte 4: Avaliação do BoostTunedMaxing via Matrizes de Contingência
# ----------------------------------------------------------
# Previsões para o conjunto de treino
train_predictionsBoostTunedMax <- predict(final_train_BoostTunedMax_model, newdata = train_data, n.trees = best_train_BoostTunedMax_params[["n_trees"]], type = "response")

# Criar matriz de contingência para o conjunto de treino
train_conf_matrixBoostTunedMax <- table(ifelse(train_predictionsBoostTunedMax > 0.5, 'Kecimen', 'Besni'), train_data$Class)
print(paste0("Matriz de Contingência - Train Set (BoostingTunedMax - ", i_dist, "):"))
print(train_conf_matrixBoostTunedMax)

arrayTrainConfMats[[i_dist]] <- train_conf_matrixBoostTunedMax

# Calcular métricas de desempenho para o conjunto de treino
train_accuracyBoostTunedMax <- sum(diag(train_conf_matrixBoostTunedMax)) / sum(train_conf_matrixBoostTunedMax)
train_precisionBoostTunedMax <- train_conf_matrixBoostTunedMax[2, 2] / sum(train_conf_matrixBoostTunedMax[, 2])
train_recallBoostTunedMax <- train_conf_matrixBoostTunedMax[2, 2] / sum(train_conf_matrixBoostTunedMax[2, ])
train_specificityBoostTunedMax <- train_conf_matrixBoostTunedMax[1, 1] / sum(train_conf_matrixBoostTunedMax[1, ])

paste0("Acurácia - Train Set (BoostingTunedMax - ", i_dist, "):", round(train_accuracyBoostTunedMax, 2), "\n")
paste0("Precisão - Train Set (BoostingTunedMax - ", i_dist, "):", round(train_precisionBoostTunedMax, 2), "\n")
paste0("Sensibilidade - Train Set (BoostingTunedMax - ", i_dist, "):", round(train_recallBoostTunedMax, 2), "\n")
paste0("Especificidade - Train Set (BoostingTunedMax - ", i_dist, "):", round(train_specificityBoostTunedMax, 2), "\n")

# ---------------

# Previsões para o conjunto de teste
test_predictionsBoostTunedMax <- predict(final_test_BoostTunedMax_model, newdata = test_data, n.trees = best_test_BoostTunedMax_params[["n_trees"]], type = "response")

# Criar matriz de contingência para o conjunto de teste
test_conf_matrixBoostTunedMax <- table(ifelse(test_predictionsBoostTunedMax > 0.5, 'Kecimen', 'Besni'), test_data$Class)
print(paste0("Matriz de Contingência - Test Set (BoostingTunedMax - ", i_dist, "):"))
print(test_conf_matrixBoostTunedMax)

arrayTestConfMats[[i_dist]] <- test_conf_matrixBoostTunedMax

# Calcular métricas de desempenho para o conjunto de teste
test_accuracyBoostTunedMax <- sum(diag(test_conf_matrixBoostTunedMax)) / sum(test_conf_matrixBoostTunedMax)
test_precisionBoostTunedMax <- test_conf_matrixBoostTunedMax[2, 2] / sum(test_conf_matrixBoostTunedMax[, 2])
test_recallBoostTunedMax <- test_conf_matrixBoostTunedMax[2, 2] / sum(test_conf_matrixBoostTunedMax[2, ])
test_specificityBoostTunedMax <- test_conf_matrixBoostTunedMax[1, 1] / sum(test_conf_matrixBoostTunedMax[1, ])

paste0("Acurácia - Test Set (BoostingTunedMax - ", i_dist, "):", round(test_accuracyBoostTunedMax, 2), "\n")
paste0("Precisão - Test Set (BoostingTunedMax - ", i_dist, "):", round(test_precisionBoostTunedMax, 2), "\n")
paste0("Sensibilidade - Test Set (BoostingTunedMax - ", i_dist, "):", round(test_recallBoostTunedMax, 2), "\n")
paste0("Especificidade - Test Set (BoostingTunedMax - ", i_dist, "):", round(test_specificityBoostTunedMax, 2), "\n")

# Parte 5: Avaliação do BoostTunedMaxing via ROC/AUC
# ------------------------------------------
# Setar os nomes dos ficheiros para guardar os ficheiros
BoostingTunedMax_ROC_train <- file.path(dir_path, paste0("ROC_Train_BoostingTunedMax_", i_dist, ".png"))
BoostingTunedMax_ROC_test <- file.path(dir_path, paste0("ROC_Test_BoostingTunedMax_", i_dist, ".png"))

# Previsão de probabilidades no conjunto de treino
train_probabilitiesBoostTunedMax <- predict(final_train_BoostTunedMax_model, newdata = train_data, n.trees = best_train_BoostTunedMax_params[["n_trees"]], type = "response")

# Criar a Curva ROC
roc_trainBoostTunedMax <- roc(train_data$Class, train_probabilitiesBoostTunedMax, levels = c(0, 1))

# Plot da Curva ROC e devido armazenamento
png(file = BoostingTunedMax_ROC_train)
plot(roc_trainBoostTunedMax, main = paste0("ROC Curve - Train Set (BoostingTunedMax - ", i_dist, ")"), col = "blue")
legend("bottomright", legend = paste("AUC = ", round(auc(roc_trainBoostTunedMax), 5)), col = "blue", lty = 1, cex = 0.8)
dev.off()

# Imprimir o valor de AUC
paste0("AUC - Train Set (BoostingTunedMax - ", i_dist, "):", auc(roc_trainBoostTunedMax), "\n")

# -----------

# Conjunto de Teste
# Previsão de probabilidades no conjunto de teste
test_probabilitiesBoostTunedMax <- predict(final_test_BoostTunedMax_model, newdata = test_data, n.trees = best_test_BoostTunedMax_params[["n_trees"]], type = "response")

# Criar a Curva ROC
roc_testBoostTunedMax <- roc(test_data$Class, test_probabilitiesBoostTunedMax, levels = c(0, 1))

# Plot da Curva ROC e devido armazenamento
png(file = BoostingTunedMax_ROC_test)
plot(roc_testBoostTunedMax, main = paste0("ROC Curve - Test Set (BoostingTunedMax - ", i_dist, ")"), col = "red")
legend("bottomright", legend = paste("AUC = ", round(auc(roc_testBoostTunedMax), 5)), col = "red", lty = 1, cex = 0.8)
dev.off()

# Imprimir o valor de AUC
paste0("AUC - Test Set (BoostingTunedMax - ", i_dist, "):", auc(roc_testBoostTunedMax), "\n")

#Guardar resultados do uso do método para futura consulta
results_BoostingTunedMax <- rbind(results_BoostingTunedMax,
                                  c(i_dist, best_train_BoostTunedMax_params[["n_trees"]], best_train_BoostTunedMax_params[["interaction_depth"]],
                                    best_train_BoostTunedMax_params[["learning_rate"]], train_accuracyBoostTunedMax, train_precisionBoostTunedMax, 
                                    train_recallBoostTunedMax, train_specificityBoostTunedMax, auc(roc_trainBoostTunedMax),
                                    best_test_BoostTunedMax_params[["n_trees"]], best_test_BoostTunedMax_params[["interaction_depth"]],
                                    best_test_BoostTunedMax_params[["learning_rate"]], test_accuracyBoostTunedMax, test_precisionBoostTunedMax,
                                    test_recallBoostTunedMax, test_specificityBoostTunedMax, auc(roc_testBoostTunedMax)))
}

#Printar dados da matriz 3D
print(arrayTrainConfMats)
print(arrayTestConfMats)

# Output dos resultados todos
print(results_BoostingTunedMax)

# Exportar results_BoostTunedMaxing para Excel
write_xlsx(results_BoostingTunedMax, path = paste0(dir_path,"/BoostingTunedMax_results.xlsx"))

