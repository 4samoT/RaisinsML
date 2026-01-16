# ------------------------
# DECISION TREE
# ------------------------
library(tree)
library(rpart)
library(rpart.plot)

# Parte 1: Inicialização dos dados
# --------------------------------
# Criacao de uma dataframe para treino e teste
train_data <- data.frame(X[train, ], Class = Y[train])
test_data <- data.frame(X[test, ], Class = Y[test])

# Converter a variavel objetivo 'Class' de character para factor, de modo a poder correr a arvore
train_data$Class <- factor(train_data$Class, levels = c('Besni', 'Kecimen'))

# Criar pasta onde vão ficar armazenados os plots
dir_path <- "Images/DecisionTree"

if (!file.exists(dir_path)) {
  dir.create(dir_path, showWarnings = FALSE)
}

# DataFrame para guardar os resultados futuros
results_DT <- data.frame(Distribution = character(),
                                           Optimal_CP = numeric(),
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

varsNames <- c("Optimal_CP", "Train_Accuracy", "Train_Precision", "Train_Recall",
               "Train_Specificity", "Train_AUC", "Test_Accuracy",
               "Test_Precision", "Test_Recall", "Test_Specificity", "Test_AUC")

results_DT <- rbind(results_DT,varsNames)

# Parte 2: Obtencao do melhor parametro de complexidade
# -----------------------------------------------------
# Criacao de sequencia de candidatos a cp otimo
cp_values <- seq(0.001, 0.1, by = 0.001)

# Inicializacao do vetor para os erros estimados por validacao cruzada
cv_errors <- numeric(length(cp_values))
error_percentages <- numeric(length(cp_values))

# Efetuar validacao cruzada para cada candidato
for (i in seq_along(cp_values)) {
  dt_model <- rpart(Class ~ ., data = train_data, method = "class", cp = cp_values[i])
  cv_errors[i] <- dt_model$cptable[which.min(dt_model$cptable[, "xerror"]), "xerror"]
  error_percentages[i] <- (cv_errors[i] / nrow(train_data)) * 100
}

# Encontrar candidato com o menor erro calculado
optimal_cp <- cp_values[which.min(cv_errors)]
cat("Optimal Complexity Parameter (cp):", optimal_cp, "\n")

# Encontrar erro percentual do candidato com menor erro
optimal_error_percentage <- error_percentages[which.min(cv_errors)]
cat("Error Percentage for Optimal CP:", round(optimal_error_percentage, 3), "%\n")

# Parte 3: Geracao da Arvore de Decisao com cp otimo
# --------------------------------------------------
# Treina o modelo de decisao da arvore
dt_model_train <- rpart(Class ~ ., data = train_data, method = "class", cp = optimal_cp)
dt_model_test <- rpart(Class ~ ., data = test_data, method = "class", cp = optimal_cp)

# Especificar caminho para guardar o plot
plot_file <- paste0(dir_path, '/DecisionTreePlot_Train.png')

# Faz plot da arvore de decisao e salva no diretório especificado
png(plot_file)
prp(dt_model_train, type = 2, extra = 2, main = "Decision Tree for Raisins [Train]", fallen.leaves = TRUE)
dev.off()

# Especificar caminho para guardar o plot
plot_file <- paste0(dir_path, '/DecisionTreePlot_Test.png')

# Faz plot da arvore de decisao e salva no diretório especificado
png(plot_file)
prp(dt_model_test, type = 2, extra = 2, main = "Decision Tree for Raisins [Test]", fallen.leaves = TRUE)
dev.off()

# Parte 4: Pos-analise dos resultados via matrizes de confusao
# ------------------------------------------------------------
# Previsoes sobre o conjunto de treino
train_predictionsDT <- predict(dt_model_train, newdata = train_data, type = "class")

# Matriz de Confusao sobre o conjunto de treino
train_conf_matrixDT <- table(train_predictionsDT, train_data$Class)
print("Confusion Matrix:")
print(train_conf_matrixDT)

# Calcular accuracy/acuracia, precision/precisao, recall/sensitividade e specificity/especificidade
train_accuracyDT <- sum(diag(train_conf_matrixDT)) / sum(train_conf_matrixDT)
train_precisionDT <- train_conf_matrixDT[2, 2] / sum(train_conf_matrixDT[, 2])
train_recallDT <- train_conf_matrixDT[2, 2] / sum(train_conf_matrixDT[2,])
train_specificityDT <- train_conf_matrixDT[1, 1] / sum(train_conf_matrixDT[1, ])

print(paste("Acuracia:", round(train_accuracyDT, 2)))
print(paste("Precisao:", round(train_precisionDT, 2)))
print(paste("Sensitividade:", round(train_recallDT, 2)))
print(paste("Especificidade:", round(train_specificityDT, 2)))

# ---------------

# Previsoes sobre o conjunto de teste
test_predictionsDT <- predict(dt_model_test, newdata = test_data, type = "class")

# Matriz de Confusao sobre o conjunto de teste
test_conf_matrixDT <- table(test_predictionsDT, test_data$Class)
print("Confusion Matrix:")
print(test_conf_matrixDT)

# Calcular accuracy/acuracia, precision/precisao, recall/sensitividade e specificity/especificidade
test_accuracyDT <- sum(diag(test_conf_matrixDT)) / sum(test_conf_matrixDT)
test_precisionDT <- test_conf_matrixDT[2, 2] / sum(test_conf_matrixDT[, 2])
test_recallDT <- test_conf_matrixDT[2, 2] / sum(test_conf_matrixDT[2,])
test_specificityDT <- test_conf_matrixDT[1, 1] / sum(test_conf_matrixDT[1, ])

print(paste("Acuracia:", round(test_accuracyDT, 2)))
print(paste("Precisao:", round(test_precisionDT, 2)))
print(paste("Sensitividade:", round(test_recallDT, 2)))
print(paste("Especificidade:", round(test_specificityDT, 2)))

# Parte 5: Geracao da Curva ROC e AUC
# ------------------------------------
# Conversao da variavel objetivo de character para factor
train_data$Class <- factor(train_data$Class, levels = c('Besni', 'Kecimen'))

# Treino do modelo da arvore de decisao
rpart_model_train <- rpart(Class ~ ., data = train_data, method = "class")

# Train Data
# Previsoes sobre o conjunto de treino
train_probabilitiesDT <- predict(rpart_model_train, newdata = train_data)[, 2]

# Criacao da curva ROC
roc_trainDT <- roc(train_data$Class, train_probabilitiesDT, levels = c('Kecimen', 'Besni'))

# Especificar caminho para guardar a curva
auc_file <- paste0(dir_path, '/DecisionTree_AUC_Train.png')

# Plot da Curva ROC
png(auc_file)
plot(roc_trainDT, main = "Decision Tree - ROC Curve - Train Set", col = "blue")
legend("bottomright", legend = paste("AUC = ", round(auc(roc_trainDT), 5)), col = "blue", lty = 1, cex = 0.8)
dev.off()

# Print do valor da AUC
cat("AUC - Training Set:", auc(roc_trainDT), "\n")

# Test Data
# Treino do modelo da arvore de decisao
rpart_model_test <- rpart(Class ~ ., data = test_data, method = "class")

# Previsoes sobre o conjunto de teste
test_probabilitiesDT <- predict(rpart_model_test, newdata = test_data)[, 2]

# Criacao da curva ROC
roc_testDT <- roc(test_data$Class, test_probabilitiesDT, levels = c('Kecimen', 'Besni'))

# Especificar caminho para guardar a curva
auc_file <- paste0(dir_path, '/DecisionTree_AUC_Test.png')

# Plot da Curva ROC
png(auc_file)
plot(roc_testDT, main = "Decision Tree - ROC Curve - Test Set", col = "red")
legend("bottomright", legend = paste("AUC = ", round(auc(roc_testDT), 5)), col = "red", lty = 1, cex = 0.8)
dev.off()

# Print do valor da AUC
cat("AUC - Testing Set:", auc(roc_testDT), "\n")

#Guardar resultados do uso do método para futura consulta
results_DT <- rbind(results_DT, c(optimal_cp, train_accuracyDT, train_precisionDT, train_recallDT, 
                                  train_specificityDT, auc(roc_trainDT), test_accuracyDT, 
                                  test_precisionDT, test_recallDT, test_specificityDT, auc(roc_testDT)))

# Output dos resultados todos
print(results_DT)

# Exportar results_Boosting para Excel
write_xlsx(results_DT, path = paste0(dir_path, "/DT_results.xlsx"))

