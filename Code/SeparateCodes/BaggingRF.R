# --------------------------------
# BAGGING - RANDOM FOREST
# --------------------------------
library(randomForest)

# Parte 1: Tratamento dos dados
# ---------------------------------------
# Criacao de uma dataframe para treino e teste
train_data <- data.frame(X[train, ], Class = Y[train])
test_data <- data.frame(X[test, ], Class = Y[test])

# Converter a variavel objetivo 'Class' de character para factor, de modo a poder correr a arvore
train_data$Class <- factor(train_data$Class, levels = c('Besni', 'Kecimen'))

# Criar pasta onde vão ficar armazenados os plots
dir_path <- "Images/BaggingRF"

if (!file.exists(dir_path)) {
  dir.create(dir_path, showWarnings = FALSE)
}

# DataFrame para guardar os resultados futuros
results_RF <- data.frame(Train_Accuracy = numeric(),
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

varsNames <- c("Train_Accuracy", "Train_Precision", "Train_Recall",
               "Train_Specificity", "Train_AUC", "Test_Accuracy",
               "Test_Precision", "Test_Recall", "Test_Specificity", "Test_AUC")

results_RF <- rbind(results_RF,varsNames)

# Parte 2: Criacao do modelo
# ---------------------------------------
# Treinar modelo e retornar melhor AUC
# Train Dataset
train_rf_model <- function(mtry, nodesize, ntree) {
  rf_model <- randomForest(Class ~ ., data = train_data)
  train_probabilities <- predict(rf_model, newdata = train_data, type = "prob")[, 2]
  roc_train <- roc(train_data$Class, train_probabilities, levels = c('Kecimen', 'Besni'))
  return(auc(roc_train))
}
# Test Dataset
test_rf_model <- function(mtry, nodesize, ntree) {
  test_data$Class <- factor(test_data$Class, levels = c('Besni', 'Kecimen'))
  rf_model <- randomForest(Class ~ ., data = test_data)
  test_probabilities <- predict(rf_model, newdata = test_data, type = "prob")[, 2]
  roc_test <- roc(test_data$Class, test_probabilities, levels = c('Kecimen', 'Besni'))
  return(auc(roc_test))
}

# Treinar modelo final de treino
final_train_rf_model <- randomForest(Class ~ ., data = train_data)

# Converter 'Class' para factor com dois níveis (as duas alternativas de classificacao)
# de modo a se poder efetuar a classificacao binaria
test_data$Class <- factor(test_data$Class, levels = c('Besni', 'Kecimen'))

# Treinar modelo final de teste
final_test_rf_model <- randomForest(Class ~ ., data = test_data)

# Parte 3: Avaliacao do Bagging via Matrizes de Contingencia
# ----------------------------------------------------------
# Previsoes para o dataset de treino
train_predictionsRF <- predict(final_train_rf_model, newdata = train_data, type = "response")

# Criacao de matriz de contigencia para dataset de treino
train_conf_matrixRF <- table(train_predictionsRF, train_data$Class)
print("Matriz de Contingencia - Train Set (Bagging):")
print(train_conf_matrixRF)

# Calculo das metricas de performance para o dataset de treino
train_accuracyRF <- sum(diag(train_conf_matrixRF)) / sum(train_conf_matrixRF)
train_precisionRF <- train_conf_matrixRF[2, 2] / sum(train_conf_matrixRF[, 2])
train_recallRF <- train_conf_matrixRF[2, 2] / sum(train_conf_matrixRF[2,])
train_specificityRF <- train_conf_matrixRF[1, 1] / sum(train_conf_matrixRF[1, ])

cat("Acuracia - Train Set (Bagging):", round(train_accuracyRF, 2), "\n")
cat("Precisao - Train Set (Bagging):", round(train_precisionRF, 2), "\n")
cat("Sensitividade - Train Set (Bagging):", round(train_recallRF, 2), "\n")
cat("Especificidade - Train Set (Bagging):", round(train_specificityRF, 2), "\n")

# -----------

# Previsoes para o dataset de teste
test_predictionsRF <- predict(final_test_rf_model, newdata = test_data, type = "response")

# Criacao de matriz de contigencia para dataset de teste
test_conf_matrixRF <- table(test_predictionsRF, test_data$Class)
print("Matriz de Contingencia - Test Set (Bagging):")
print(test_conf_matrixRF)

# Calculo das metricas de performance para o dataset de teste
test_accuracyRF <- sum(diag(test_conf_matrixRF)) / sum(test_conf_matrixRF)
test_precisionRF <- test_conf_matrixRF[2, 2] / sum(test_conf_matrixRF[, 2])
test_recallRF <- test_conf_matrixRF[2, 2] / sum(test_conf_matrixRF[2,])
test_specificityRF <- test_conf_matrixRF[1, 1] / sum(test_conf_matrixRF[1, ])

cat("Acuracia - Test Set (Bagging):", round(test_accuracyRF, 2), "\n")
cat("Precisao - Test Set (Bagging):", round(test_precisionRF, 2), "\n")
cat("Sensitividade - Test Set (Bagging):", round(test_recallRF, 2), "\n")
cat("Especificidade - Test Set (Bagging):", round(test_specificityRF, 2), "\n")

# Parte 4: Avaliacao do Bagging via ROC/AUC
# -----------------------------------------
# Dataset de Treino
# Previsao de probabilidades no dataset de treino
train_probabilitiesRF <- predict(final_train_rf_model, newdata = train_data, type = "prob")[, 2]

# Criacao da Curva ROC
roc_trainRF <- roc(train_data$Class, train_probabilitiesRF, levels = c('Kecimen', 'Besni'))

auc_file <- paste0(dir_path, '/RF_AUC_Train.png')

# Plot da Curva ROC
png(auc_file)
plot(roc_trainRF, main = "Random Forest - ROC Curve - Test Set", col = "blue")
legend("bottomright", legend = paste("AUC = ", round(auc(roc_trainRF), 5)), col = "blue", lty = 1, cex = 0.8)
dev.off()

# Print do valor de AUC
cat("AUC - Train Set (Bagging):", auc(roc_trainRF), "\n")

# ----------

# Test Dataset
# Previsao de probabilidades no dataset de treino
test_probabilitiesRF <- predict(final_test_rf_model, newdata = test_data, type = "prob")[, 2]

# Criacao da Curva ROC
roc_testRF <- roc(test_data$Class, test_probabilitiesRF, levels = c('Kecimen', 'Besni'))

auc_file <- paste0(dir_path, '/RF_AUC_Test.png')

# Plot da Curva ROC
png(auc_file)
plot(roc_testRF, main = "Random Forest - ROC Curve - Test Set", col = "red")
legend("bottomright", legend = paste("AUC = ", round(auc(roc_testRF), 5)), col = "red", lty = 1, cex = 0.8)
dev.off()

# Print do valor de AUC
cat("AUC - Test Set (Bagging):", auc(roc_testRF), "\n")

#Guardar resultados do uso do método para futura consulta
results_RF <- rbind(results_RF, c(train_accuracyRF, train_precisionRF, train_recallRF, 
                                  train_specificityRF, auc(roc_trainRF), test_accuracyRF, 
                                  test_precisionRF, test_recallRF, test_specificityRF, auc(roc_testRF)))

# Output dos resultados todos
print(results_RF)

# Exportar results_Boosting para Excel
write_xlsx(results_RF, path = paste0(dir_path, "/RF_results.xlsx"))