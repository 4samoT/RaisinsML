# --------------------------------
# BAGGING METHOD
# --------------------------------
library(ipred)

# Parte 1: Tratamento dos dados
# ---------------------------------------
# Criacao de uma dataframe para treino e teste
train_data <- data.frame(X[train, ], Class = Y[train])
test_data <- data.frame(X[test, ], Class = Y[test])

# Converter a variavel objetivo 'Class' de character para factor
train_data$Class <- factor(train_data$Class, levels = c('Besni', 'Kecimen'))
test_data$Class <- factor(test_data$Class, levels = c('Besni', 'Kecimen'))

# Criar pasta onde vão ficar armazenados os plots
dir_path <- "Images/Bagging"
if (!file.exists(dir_path)) {
  dir.create(dir_path, showWarnings = FALSE)
}

# DataFrame para guardar os resultados futuros
results_Bagging <- data.frame(Train_Accuracy = numeric(),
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

varsNames_Bagging <- c("Train_Accuracy", "Train_Precision", "Train_Recall",
                       "Train_Specificity", "Train_AUC", "Test_Accuracy",
                       "Test_Precision", "Test_Recall", "Test_Specificity", "Test_AUC")

results_Bagging <- rbind(results_Bagging, varsNames_Bagging)

# Parte 2: Criacao do modelo de Bagging
# ---------------------------------------
bagging_model_train <- bagging(Class ~ ., data = train_data)
bagging_model_test <- bagging(Class ~ ., data = test_data)

# Parte 3: Avaliacao do Bagging via Matrizes de Contingencia
# ----------------------------------------------------------
# Previsoes para o dataset de treino
train_predictions_Bagging <- predict(bagging_model_train, newdata = train_data)

# Criacao de matriz de contigencia para dataset de treino
train_conf_matrix_Bagging <- table(train_predictions_Bagging, train_data$Class)
print("Matriz de Contingencia - Train Set (Bagging):")
print(train_conf_matrix_Bagging)

# Calculo das metricas de performance para o dataset de treino
train_accuracy_Bagging <- sum(diag(train_conf_matrix_Bagging)) / sum(train_conf_matrix_Bagging)
train_precision_Bagging <- train_conf_matrix_Bagging[2, 2] / sum(train_conf_matrix_Bagging[, 2])
train_recall_Bagging <- train_conf_matrix_Bagging[2, 2] / sum(train_conf_matrix_Bagging[2, ])
train_specificity_Bagging <- train_conf_matrix_Bagging[1, 1] / sum(train_conf_matrix_Bagging[1, ])

cat("Acuracia - Train Set (Bagging):", round(train_accuracy_Bagging, 2), "\n")
cat("Precisao - Train Set (Bagging):", round(train_precision_Bagging, 2), "\n")
cat("Sensitividade - Train Set (Bagging):", round(train_recall_Bagging, 2), "\n")
cat("Especificidade - Train Set (Bagging):", round(train_specificity_Bagging, 2), "\n")

# -----------

# Previsoes para o dataset de teste
test_predictions_Bagging <- predict(bagging_model_test, newdata = test_data)

# Criacao de matriz de contigencia para dataset de teste
test_conf_matrix_Bagging <- table(test_predictions_Bagging, test_data$Class)
print("Matriz de Contingencia - Test Set (Bagging):")
print(test_conf_matrix_Bagging)

# Calculo das metricas de performance para o dataset de teste
test_accuracy_Bagging <- sum(diag(test_conf_matrix_Bagging)) / sum(test_conf_matrix_Bagging)
test_precision_Bagging <- test_conf_matrix_Bagging[2, 2] / sum(test_conf_matrix_Bagging[, 2])
test_recall_Bagging <- test_conf_matrix_Bagging[2, 2] / sum(test_conf_matrix_Bagging[2, ])
test_specificity_Bagging <- test_conf_matrix_Bagging[1, 1] / sum(test_conf_matrix_Bagging[1, ])

cat("Acuracia - Test Set (Bagging):", round(test_accuracy_Bagging, 2), "\n")
cat("Precisao - Test Set (Bagging):", round(test_precision_Bagging, 2), "\n")
cat("Sensitividade - Test Set (Bagging):", round(test_recall_Bagging, 2), "\n")
cat("Especificidade - Test Set (Bagging):", round(test_specificity_Bagging, 2), "\n")

# Parte 4: Avaliacao do Bagging via ROC/AUC
# -----------------------------------------
# Dataset de Treino
# Previsao de probabilidades no dataset de treino
train_probabilities_Bagging <- predict(bagging_model_train, newdata = train_data, type = "prob")[, 2]

# Criacao da Curva ROC
roc_train_Bagging <- roc(train_data$Class, train_probabilities_Bagging, levels = c('Kecimen', 'Besni'))

auc_file_Bagging_train <- paste0(dir_path, '/Bagging_AUC_Train.png')

# Plot da Curva ROC
png(auc_file_Bagging_train)
plot(roc_train_Bagging, main = "Bagging - ROC Curve - Train Set", col = "blue")
legend("bottomright", legend = paste("AUC = ", round(auc(roc_train_Bagging), 5)), col = "blue", lty = 1, cex = 0.8)
dev.off()

# Print do valor de AUC
cat("AUC - Train Set (Bagging):", auc(roc_train_Bagging), "\n")

# ----------

# Test Dataset
# Previsao de probabilidades no dataset de teste
test_probabilities_Bagging <- predict(bagging_model_test, newdata = test_data, type = "prob")[, 2]

# Criacao da Curva ROC
roc_test_Bagging <- roc(test_data$Class, test_probabilities_Bagging, levels = c('Kecimen', 'Besni'))

auc_file_Bagging_test <- paste0(dir_path, '/Bagging_AUC_Test.png')

# Plot da Curva ROC
png(auc_file_Bagging_test)
plot(roc_test_Bagging, main = "Bagging - ROC Curve - Test Set", col = "red")
legend("bottomright", legend = paste("AUC = ", round(auc(roc_test_Bagging), 5)), col = "red", lty = 1, cex = 0.8)
dev.off()

# Print do valor de AUC
cat("AUC - Test Set (Bagging):", auc(roc_test_Bagging), "\n")

# Guardar resultados do uso do método para futura consulta
results_Bagging <- rbind(results_Bagging, c(train_accuracy_Bagging, train_precision_Bagging, train_recall_Bagging,
                                            train_specificity_Bagging, auc(roc_train_Bagging), test_accuracy_Bagging,
                                            test_precision_Bagging, test_recall_Bagging, test_specificity_Bagging, auc(roc_test_Bagging)))

# Output dos resultados todos
print(results_Bagging)

# Exportar results_Bagging para Excel
write_xlsx(results_Bagging, path = paste0(dir_path, "/Bagging_Results.xlsx"))
