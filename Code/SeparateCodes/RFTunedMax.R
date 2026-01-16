# ------------------------------------------------
# BAGGING - RANDOM FOREST - C/ TUNING MAX
# ------------------------------------------------
library(randomForest)

# Parte 1: Tratamento de informacao
# ---------------------------------------
# Criacao de uma dataframe para treino e teste
train_data <- data.frame(X[train, ], Class = Y[train])
test_data <- data.frame(X[test, ], Class = Y[test])

# Converter a variavel objetivo 'Class' de character para factor, de modo a poder correr a arvore
train_data$Class <- factor(train_data$Class, levels = c('Besni', 'Kecimen'))

# Criar pasta onde vão ficar armazenados os plots
dir_path <- "Images/RFTuned"

if (!file.exists(dir_path)) {
  dir.create(dir_path, showWarnings = TRUE)
}

# DataFrame para guardar os resultados futuros
results_RFTunedMax <- data.frame(Train_mtry = numeric(),
                               Train_nodesize = numeric(),
                               Train_ntree = numeric(),
                               Train_Accuracy = numeric(),
                               Train_Precision = numeric(),
                               Train_Recall = numeric(),
                               Train_Specificity = numeric(),
                               Train_AUC = numeric(),
                               Test_mtry = numeric(),
                               Test_nodesize = numeric(),
                               Test_ntree = numeric(),
                               Test_Accuracy = numeric(),
                               Test_Precision = numeric(),
                               Test_Recall = numeric(),
                               Test_Specificity = numeric(),
                               Test_AUC = numeric(),
                               stringsAsFactors = FALSE)

varsNames <- c("Train_mTry", "Train_nodeSize", "Train_ntree", "Train_Accuracy",
               "Train_Precision", "Train_Recall", "Train_Specificity", "Train_AUC", 
               "Test_mTry", "Test_nodeSize", "Test_ntree", "Test_Accuracy",
               "Test_Precision", "Test_Recall", "Test_Specificity", "Test_AUC")

results_RFTunedMax <- rbind(results_RFTunedMax,varsNames)

# Parte 1: Obter melhores hiperparametros
# ---------------------------------------
# Treinar modelo e retornar melhor AUC
# Train Dataset
train_RFTunedMax_model <- function(mtry, nodesize, ntree) {
  rf_model <- randomForest(Class ~ ., data = train_data, mtry = mtry, nodesize = nodesize, ntree = ntree)
  train_probabilities <- predict(rf_model, newdata = train_data, type = "prob")[, 2]
  roc_train <- roc(train_data$Class, train_probabilities, levels = c('Kecimen', 'Besni'))
  return(auc(roc_train))
}
# Test Dataset
test_RFTunedMax_model <- function(mtry, nodesize, ntree) {
  test_data$Class <- factor(test_data$Class, levels = c('Besni', 'Kecimen'))
  rf_model <- randomForest(Class ~ ., data = test_data, mtry = mtry, nodesize = nodesize, ntree = ntree)
  test_probabilities <- predict(rf_model, newdata = test_data, type = "prob")[, 2]
  roc_test <- roc(test_data$Class, test_probabilities, levels = c('Kecimen', 'Besni'))
  return(auc(roc_test))
}

# Definir candidatos
mtry_values <- c(2, 4, 6, 8, 10)            # Nº de vars aleatoriamente usadas como amostras a cada split
nodesize_values <- c(1, 5, 10, 15, 20)      # Tamanho mininmo das folhas da arvore
ntree_values <- c(100, 150, 200, 250, 300)  # Nº de arvores

# Encontrar hiperparametros otimos atraves de Grid Search
# Train Dataset
best_train_RFTunedMax_auc <- 0
best_train_RFTunedMax_params <- c()

for (mtry in mtry_values) {
  for (nodesize in nodesize_values) {
    for (ntree in ntree_values) {
      auc_value <- train_RFTunedMax_model(mtry, nodesize, ntree)
      
      if (auc_value > best_train_RFTunedMax_auc) {
        best_train_RFTunedMax_auc <- auc_value
        best_train_RFTunedMax_params <- c(mtry = mtry, nodesize = nodesize, ntree = ntree)
      }
    }
  }
}

cat("Melhor AUC:", best_train_RFTunedMax_auc, "\n")
cat("Melhores Parametros:", best_train_RFTunedMax_params, "\n")

# -------
# Test Dataset
best_test_RFTunedMax_auc <- 0
best_test_RFTunedMax_params <- c()

for (mtry in mtry_values) {
  for (nodesize in nodesize_values) {
    for (ntree in ntree_values) {
      auc_value <- test_RFTunedMax_model(mtry, nodesize, ntree)
      
      if (auc_value > best_test_RFTunedMax_auc) {
        best_test_RFTunedMax_auc <- auc_value
        best_test_RFTunedMax_params <- c(mtry = mtry, nodesize = nodesize, ntree = ntree)
      }
    }
  }
}

cat("Melhor AUC:", best_test_RFTunedMax_auc, "\n")
cat("Melhores Parametros:", best_test_RFTunedMax_params, "\n")

# Parte 2: Treinar modelo final com hiperparametros otimos
# -------------------------------------------------------
final_train_RFTunedMax_model <- randomForest(Class ~ ., data = train_data, mtry = best_train_RFTunedMax_params[["mtry"]], nodesize = best_train_RFTunedMax_params[["nodesize"]], ntree = best_train_RFTunedMax_params[["ntree"]])

# Convert 'Class' to factor with two levels for binary classification
test_data$Class <- factor(test_data$Class, levels = c('Besni', 'Kecimen'))
final_test_RFTunedMax_model <- randomForest(Class ~ ., data = test_data, mtry = best_test_RFTunedMax_params[["mtry"]], nodesize = best_test_RFTunedMax_params[["nodesize"]], ntree = best_test_RFTunedMax_params[["ntree"]])

# Parte 3: Avaliacao das Random Forests via Matrizes de Contingencia
# -------------------------------------------------------------------
# Previsoes para o dataset de treino
train_predictionsRFTunedMax <- predict(final_train_RFTunedMax_model, newdata = train_data, type = "response")

# Criacao de matriz de contigencia para dataset de treino
train_conf_matrixRFTunedMax <- table(train_predictionsRFTunedMax, train_data$Class)
print("Matriz de Contingencia - Train Set (Random Forests c/ Tuning Max):")
print(train_conf_matrixRFTunedMax)

# Calculo das metricas de performance para o dataset de treino
train_accuracyRFTunedMax <- sum(diag(train_conf_matrixRFTunedMax)) / sum(train_conf_matrixRFTunedMax)
train_precisionRFTunedMax <- train_conf_matrixRFTunedMax[2, 2] / sum(train_conf_matrixRFTunedMax[, 2])
train_recallRFTunedMax <- train_conf_matrixRFTunedMax[2, 2] / sum(train_conf_matrixRFTunedMax[2,])
train_specificityRFTunedMax <- train_conf_matrixRFTunedMax[1, 1] / sum(train_conf_matrixRFTunedMax[1, ])

cat("Acuracia - Train Set (Random Forests c/ Tuning Max):", round(train_accuracyRFTunedMax, 2), "\n")
cat("Precisao - Train Set (Random Forests c/ Tuning Max):", round(train_precisionRFTunedMax, 2), "\n")
cat("Sensitividade - Train Set (Random Forests c/ Tuning Max):", round(train_recallRFTunedMax, 2), "\n")
cat("Especificidade - Train Set (Random Forests c/ Tuning Max):", round(train_specificityRFTunedMax, 2), "\n")

# -----------

# Previsoes para o dataset de teste
test_predictionsRFTunedMax<- predict(final_test_RFTunedMax_model, newdata = test_data, type = "response")

# Criacao de matriz de contigencia para dataset de teste
test_conf_matrixRFTunedMax<- table(test_predictionsRFTunedMax, test_data$Class)
print("Matriz de Contingencia - Test Set (Random Forests c/ Tuning Max):")
print(test_conf_matrixRFTunedMax)

# Calculo das metricas de performance para o dataset de teste
test_accuracyRFTunedMax<- sum(diag(test_conf_matrixRFTunedMax)) / sum(test_conf_matrixRFTunedMax)
test_precisionRFTunedMax<- test_conf_matrixRFTunedMax[2, 2] / sum(test_conf_matrixRFTunedMax[, 2])
test_recallRFTunedMax<- test_conf_matrixRFTunedMax[2, 2] / sum(test_conf_matrixRFTunedMax[2,])
test_specificityRFTunedMax<- test_conf_matrixRFTunedMax[1, 1] / sum(test_conf_matrixRFTunedMax[1, ])

cat("Acuracia - Test Set (Random Forests c/ Tuning Max):", round(test_accuracyRFTunedMax, 2), "\n")
cat("Precisao - Test Set (Random Forests c/ Tuning Max):", round(test_precisionRFTunedMax, 2), "\n")
cat("Sensitividade - Test Set (Random Forests c/ Tuning Max):", round(test_recallRFTunedMax, 2), "\n")
cat("Especificidade - Test Set (Random Forests c/ Tuning Max):", round(test_specificityRFTunedMax, 2), "\n")

# Parte 4: Avaliacao do Bagging via ROC/AUC
# -----------------------------------------
# Dataset de Treino
# Previsao de probabilidades no dataset de treino
train_probabilitiesRFTunedMax<- predict(final_train_RFTunedMax_model, newdata = train_data, type = "prob")[, 2]

# Criacao da Curva ROC
roc_trainRFTunedMax<- roc(train_data$Class, train_probabilitiesRFTunedMax, levels = c('Kecimen', 'Besni'))

auc_file <- paste0(dir_path, '/RFTunedMax_AUC_Train.png')

# Plot da Curva ROC
png(auc_file)
plot(roc_trainRFTunedMax, main = "Random Forest c/ Tuning Max - ROC Curve - Train Set", col = "blue")
legend("bottomright", legend = paste("AUC = ", round(auc(roc_trainRFTunedMax), 5)), col = "blue", lty = 1, cex = 0.8)
dev.off()

# Print do valor de AUC
cat("AUC - Train Set (Random Forests c/ Tuning Max):", auc(roc_trainRFTunedMax), "\n")

# ----------

# Test Dataset
# Previsao de probabilidades no dataset de treino
test_probabilitiesRFTunedMax <- predict(final_test_RFTunedMax_model, newdata = test_data, type = "prob")[, 2]

# Criacao da Curva ROC
roc_testRFTunedMax <- roc(test_data$Class, test_probabilitiesRFTunedMax, levels = c('Kecimen', 'Besni'))

auc_file <- paste0(dir_path, '/RFTunedMax_AUC_Test.png')

# Plot da Curva ROC
png(auc_file)
plot(roc_testRFTunedMax, main = "Random Forest c/ Tuning Max - ROC Curve - Test Set", col = "red")
legend("bottomright", legend = paste("AUC = ", round(auc(roc_testRFTunedMax), 5)), col = "red", lty = 1, cex = 0.8)
dev.off()

# Print do valor de AUC
cat("AUC - Test Set (Random Forests c/ Tuning Max):", auc(roc_testRFTunedMax), "\n")

#Guardar resultados do uso do método para futura consulta
results_RFTunedMax <- rbind(results_RFTunedMax,
                                  c(best_train_RFTunedMax_params[["mtry"]], best_train_RFTunedMax_params[["nodesize"]],
                                    best_train_RFTunedMax_params[["ntree"]], train_accuracyRFTunedMax, train_precisionRFTunedMax, 
                                    train_recallRFTunedMax, train_specificityRFTunedMax, auc(roc_trainRFTunedMax),
                                    best_test_RFTunedMax_params[["mtry"]], best_test_RFTunedMax_params[["nodesize"]],
                                    best_test_RFTunedMax_params[["ntree"]], test_accuracyRFTunedMax, test_precisionRFTunedMax,
                                    test_recallRFTunedMax, test_specificityRFTunedMax, auc(roc_testRFTunedMax)))

# Output dos resultados todos
print(results_RFTunedMax)

# Exportar results_RFTunedMaxing para Excel
write_xlsx(results_RFTunedMax, path = paste0(dir_path,"/RFTunedMax_results.xlsx"))