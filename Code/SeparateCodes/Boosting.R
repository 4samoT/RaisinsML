# ------------------------------
# BOOSTING METHOD - S/ TUNING
# ------------------------------
library(gbm)
library(pROC)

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
dir_path <- "Images/Boosting"

if (!file.exists(dir_path)) {
  dir.create(dir_path, showWarnings = FALSE)
}

# Varias Distribuicoes do modelo
gbm_distribution <- c("bernoulli", "gaussian", "laplace", "huberized", "adaboost")

# DataFrame para guardar os resultados futuros
results_Boosting <- data.frame(Distribution = character(),
                               Train_Accuracy = numeric(),
                               Train_Precision = numeric(),
                               Train_Recall = numeric(),
                               Train_Specificity = numeric(),
                               Train_AUC = numeric(),
                               Test_Accuracy = numeric(),
                               Test_Precision = numeric(),
                               Test_Recall = numeric(),
                               Test_Specificity = numeric(),
                               Test_AUC = numeric(),
                               stringsAsFactors = FALSE)

varsNames <- c("Distribution", "Train_Accuracy", "Train_Precision", "Train_Recall",
               "Train_Specificity", "Train_AUC", "Test_Accuracy", "Test_Precision",
               "Test_Recall", "Test_Specificity", "Test_AUC")

results_Boosting <- rbind(results_Boosting,varsNames)

# Armazena todas as matrizes de contingência geradas para todas as distribuições
arrayTrainConfMats <- list()
arrayTestConfMats <- list()

for (i_dist in gbm_distribution) {

# Função para treinar modelo e retornar o melhor AUC
# Train Set
train_boost_model <- function(learning_rate, n_trees, interaction_depth) {
  boost_model <- gbm(Class ~ ., data = train_data, distribution = i_dist,
                     n.trees = n_trees, interaction.depth = interaction_depth,
                     shrinkage = learning_rate)
  train_probabilities <- predict(boost_model, newdata = train_data, n.trees = n_trees, type = "response")
  roc_train <- roc(train_data$Class, train_probabilities, levels = c(0, 1))
  return(auc(roc_train))
}
# Test Set
test_boost_model <- function(learning_rate, n_trees, interaction_depth) {
  boost_model <- gbm(Class ~ ., data = test_data, distribution = i_dist,
                     n.trees = n_trees, interaction.depth = interaction_depth,
                     shrinkage = learning_rate)
  test_probabilities <- predict(boost_model, newdata = test_data, n.trees = n_trees, type = "response")
  roc_test <- roc(test_data$Class, test_probabilities, levels = c(0, 1))
  return(auc(roc_test))
}

# Parte 2: Treinar modelo final
# --------------------------------------------------------
final_train_boost_model <- gbm(Class ~ ., data = train_data, distribution = i_dist)
final_test_boost_model <- gbm(Class ~ ., data = test_data, distribution = i_dist)
  
# Parte 3: Avaliação do Boosting via Matrizes de Contingência
# ----------------------------------------------------------
# Previsões para o conjunto de treino
train_predictionsBoost <- predict(final_train_boost_model, newdata = train_data, type = "response")

# Criar matriz de contingência para o conjunto de treino
cat("Matriz de Contingência - Train Set (Boosting - ", i_dist, "):\n")
train_conf_matrixBoost <- table(ifelse(train_predictionsBoost > 0.5, 'Kecimen', 'Besni'), train_data$Class)
print(train_conf_matrixBoost)

arrayTrainConfMats[[i_dist]] <- train_conf_matrixBoost

# Calcular métricas de desempenho para o conjunto de treino
train_accuracyBoost <- sum(diag(train_conf_matrixBoost)) / sum(train_conf_matrixBoost)
train_precisionBoost <- train_conf_matrixBoost[2, 2] / sum(train_conf_matrixBoost[, 2])
train_recallBoost <- train_conf_matrixBoost[2, 2] / sum(train_conf_matrixBoost[2, ])
train_specificityBoost <- train_conf_matrixBoost[1, 1] / sum(train_conf_matrixBoost[1, ])

cat("Acurácia - Train Set (Boosting - ", i_dist, "):", round(train_accuracyBoost, 2), "\n")
cat("Precisão - Train Set (Boosting - ", i_dist, "):", round(train_precisionBoost, 2), "\n")
cat("Sensibilidade - Train Set (Boosting - ", i_dist, "):", round(train_recallBoost, 2), "\n")
cat("Especificidade - Train Set (Boosting - ", i_dist, "):", round(train_specificityBoost, 2), "\n")

# ---------------

# Previsões para o conjunto de teste
test_predictionsBoost <- predict(final_test_boost_model, newdata = test_data, type = "response")

# Criar matriz de contingência para o conjunto de teste
cat("Matriz de Contingência - Test Set (Boosting - ", i_dist, "):\n")
test_conf_matrixBoost <- table(ifelse(test_predictionsBoost > 0.5, 'Kecimen', 'Besni'), test_data$Class)
print(test_conf_matrixBoost)

arrayTestConfMats[[i_dist]] <- test_conf_matrixBoost

# Calcular métricas de desempenho para o conjunto de teste
test_accuracyBoost <- sum(diag(test_conf_matrixBoost)) / sum(test_conf_matrixBoost)
test_precisionBoost <- test_conf_matrixBoost[2, 2] / sum(test_conf_matrixBoost[, 2])
test_recallBoost <- test_conf_matrixBoost[2, 2] / sum(test_conf_matrixBoost[2, ])
test_specificityBoost <- test_conf_matrixBoost[1, 1] / sum(test_conf_matrixBoost[1, ])

cat("Acurácia - Test Set (Boosting - ", i_dist, "):", round(test_accuracyBoost, 2), "\n")
cat("Precisão - Test Set (Boosting - ", i_dist, "):", round(test_precisionBoost, 2), "\n")
cat("Sensibilidade - Test Set (Boosting - ", i_dist, "):", round(test_recallBoost, 2), "\n")
cat("Especificidade - Test Set (Boosting - ", i_dist, "):", round(test_specificityBoost, 2), "\n")

# Parte 4: Avaliação do Boosting via ROC/AUC
# ------------------------------------------
# Setar os nomes dos ficheiros para guardar os ficheiros
boosting_ROC_train <- file.path(dir_path, paste0("ROC_Train_Boosting_", i_dist, ".png"))
boosting_ROC_test <- file.path(dir_path, paste0("ROC_Test_Boosting_", i_dist, ".png"))

# Previsão de probabilidades no conjunto de treino
train_probabilitiesBoost <- predict(final_train_boost_model, newdata = train_data, type = "response")

# Criar a Curva ROC
roc_trainBoost <- roc(train_data$Class, train_probabilitiesBoost, levels = c(0, 1))

# Plot da Curva ROC
png(file = boosting_ROC_train)
plot(roc_trainBoost, main = cat("ROC Curve - Training Set (Boosting - ", i_dist, ")"), col = "blue")
legend("bottomright", legend = paste("AUC = ", round(auc(roc_trainBoost), 5)), col = "blue", lty = 1, cex = 0.8)
dev.off()

# Imprimir o valor de AUC
cat("AUC - Training Set (Boosting - ", i_dist, " ):", auc(roc_trainBoost), "\n")

# -----------

# Conjunto de Teste
# Previsão de probabilidades no conjunto de teste
test_probabilitiesBoost <- predict(final_test_boost_model, newdata = test_data, type = "response")

# Criar a Curva ROC
roc_testBoost <- roc(test_data$Class, test_probabilitiesBoost, levels = c(0, 1))

# Plot da Curva ROC
png(file = boosting_ROC_test)
plot(roc_testBoost, main = cat("ROC Curve - Test Set (Boosting - ", i_dist, ")"), col = "red")
legend("bottomright", legend = paste("AUC = ", round(auc(roc_testBoost), 5)), col = "red", lty = 1, cex = 0.8)
dev.off()

# Imprimir o valor de AUC
cat("AUC - Test Set (Boosting - ", i_dist, " ):", auc(roc_testBoost), "\n")

#Guardar resultados do uso do método para futura consulta
results_Boosting <- rbind(results_Boosting,
                          c(i_dist, train_accuracyBoost, train_precisionBoost, train_recallBoost, 
                          train_specificityBoost, auc(roc_trainBoost), test_accuracyBoost, test_precisionBoost,
                          test_recallBoost, test_specificityBoost, auc(roc_testBoost)))
}

#Printar dados da matriz 3D
print(arrayTrainConfMats)
print(arrayTestConfMats)

# Output dos resultados todos
print(results_Boosting)

library(writexl)
library(openxlsx)

# Exportar results_Boosting para Excel
write_xlsx(results_Boosting, path = paste0(dir_path,"/boosting_results.xlsx"))
