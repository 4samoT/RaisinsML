# ------------------------------------
# BOOSTING METHOD - C/ TUNING [learnRate]
# ------------------------------------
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
dir_path <- "Images/BoostingTuned/learnRate"

if (!file.exists(dir_path)) {
  dir.create(dir_path, showWarnings = FALSE)
}

# Varias Distribuicoes do modelo
gbm_distribution <- c("bernoulli", "gaussian", "laplace", "huberized", "adaboost")

# DataFrame para guardar os resultados futuros
results_BoostingTuned_learnRate <- data.frame(Distribution = character(),
                                           Train_learnRate = numeric(),
                                           Train_Accuracy = numeric(),
                                           Train_Precision = numeric(),
                                           Train_Recall = numeric(),
                                           Train_Specificity = numeric(),
                                           Train_AUC = numeric(),
                                           Test_learnRate = numeric(),
                                           Test_Accuracy = numeric(),
                                           Test_Precision = numeric(),
                                           Test_Recall = numeric(),
                                           Test_Specificity = numeric(),
                                           Test_AUC = numeric(),
                                           stringsAsFactors = FALSE)

varsNames <- c("Distribution", "Train_learnRate", "Train_Accuracy", "Train_Precision", "Train_Recall",
               "Train_Specificity", "Train_AUC", "Test_learnRate", "Test_Accuracy",
               "Test_Precision", "Test_Recall", "Test_Specificity", "Test_AUC")

results_BoostingTuned_learnRate <- rbind(results_BoostingTuned_learnRate,varsNames)

# Armazena todas as matrizes de contingência geradas para todas as distribuições
arrayTrainConfMats <- list()
arrayTestConfMats <- list()

for (i_dist in gbm_distribution) {
  
  # Função para treinar modelo e retornar o melhor AUC
  # Train Set
  train_BoostTuned_learnRate_model <- function(learning_rate) {
    BoostTuned_learnRate_model <- gbm(Class ~ ., data = train_data, distribution = i_dist, shrinkage = learning_rate)
    train_probabilities <- predict(BoostTuned_learnRate_model, newdata = train_data, type = "response")
    roc_train <- roc(train_data$Class, train_probabilities, levels = c(0, 1))
    return(auc(roc_train))
  }
  # Test Set
  test_BoostTuned_learnRate_model <- function(learning_rate) {
    BoostTuned_learnRate_model <- gbm(Class ~ ., data = test_data, distribution = i_dist, shrinkage = learning_rate)
    test_probabilities <- predict(BoostTuned_learnRate_model, newdata = test_data, type = "response")
    roc_test <- roc(test_data$Class, test_probabilities, levels = c(0, 1))
    return(auc(roc_test))
  }
  
  # Parte 2: Encontrar melhores hiperparametros
  # ---------------------------------------
  # Definir candidatos
  learning_rate_values <- c(0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1) # Taxa de aprendizado
  #n_trees_values <- c(100, 150, 200, 250, 300, 350, 400, 450)  # Número de árvores
  #interaction_depth_values <- c(3, 4, 5, 6, 7)                               # Profundidade de interação
  
  # Armazenar resultados num quadro de dados
  train_results <- data.frame(
    learning_rate = numeric(),
    auc_value = numeric()
  )
  test_results <- data.frame(
    learning_rate = numeric(),
    auc_value = numeric()
  )
  
  # Encontrar hiperparâmetros ótimos através de Grid Search
  # Train Set
  best_train_BoostTuned_learnRate_auc <- 0
  best_train_BoostTuned_learnRate_params <- c()
  auc_value_list <- c()
  
  for (learning_rate in learning_rate_values) {
    auc_value <- train_BoostTuned_learnRate_model(learning_rate)
    auc_value_list <- c(auc_value_list, auc_value)
    
    if (auc_value > best_train_BoostTuned_learnRate_auc) {
      best_train_BoostTuned_learnRate_auc <- auc_value
      best_train_BoostTuned_learnRate_params <- c(learning_rate = learning_rate)
    }
    
    # Armazenar os resultados
    train_results <- rbind(train_results, c(learning_rate, auc_value))
  }
  
  png(file = paste0(dir_path,"/Train_learnRate_Evaluation_",i_dist,".png"))
  plot(x=learning_rate_values, y=auc_value_list, xlab="learnRate", ylab="AUC Value", 
       main = paste0("learnRate Evaluation - Train Set (", i_dist, ")"), col = "blue", pch = 16, type="l")
  dev.off()
  
  paste0("Melhor AUC (Treino):", best_train_BoostTuned_learnRate_auc, "\n")
  paste0("Melhores Parâmetros (Treino):", best_train_BoostTuned_learnRate_params, "\n")
  
  # Nomear as colunas do quadro de dados
  colnames(train_results) <- c('learning_rate', 'auc_value')
  print(train_results)
  
  # Test Set
  best_test_BoostTuned_learnRate_auc <- 0
  best_test_BoostTuned_learnRate_params <- c()
  auc_value_list <- c()
  
  for (learning_rate in learning_rate_values) {
    auc_value <- test_BoostTuned_learnRate_model(learning_rate)
    auc_value_list <- c(auc_value_list, auc_value)
    
    if (auc_value > best_test_BoostTuned_learnRate_auc) {
      best_test_BoostTuned_learnRate_auc <- auc_value
      best_test_BoostTuned_learnRate_params <- c(learning_rate = learning_rate)
    }
    
    # Armazenar os resultados
    test_results <- rbind(test_results, c(learning_rate, auc_value))
  }
  
  png(file = paste0(dir_path,"/Test_learnRate_Evaluation_",i_dist,".png"))
  plot(x=learning_rate_values, y=auc_value_list, xlab="learnRate", ylab="AUC Value", 
       main = paste0("learnRate Evaluation - Test Set (", i_dist, ")"), col = "blue", pch = 16, type="l")
  dev.off()
  
  paste0("Melhor AUC (Treino):", best_test_BoostTuned_learnRate_auc, "\n")
  paste0("Melhores Parâmetros (Treino):", best_test_BoostTuned_learnRate_params, "\n")
  
  # Nomear as colunas do quadro de dados
  colnames(test_results) <- c('learning_rate', 'auc_value')
  
  print(test_results)
  
  
  # Parte 3: Treinar modelo final com hiperparâmetros ótimos
  # --------------------------------------------------------
  final_train_BoostTuned_learnRate_model <- gbm(Class ~ ., data = train_data, distribution = i_dist,
                                             shrinkage = best_train_BoostTuned_learnRate_params[["learning_rate"]])
  final_test_BoostTuned_learnRate_model <- gbm(Class ~ ., data = test_data, distribution = i_dist,
                                            shrinkage = best_test_BoostTuned_learnRate_params[["learning_rate"]])
  
  # Parte 4: Avaliação do Boosting via Matrizes de Contingência
  # ----------------------------------------------------------
  # Previsões para o conjunto de treino
  train_predictionsBoostTuned_learnRate <- predict(final_train_BoostTuned_learnRate_model, newdata = train_data, type = "response")
  
  # Criar matriz de contingência para o conjunto de treino
  train_conf_matrixBoostTuned_learnRate <- table(ifelse(train_predictionsBoostTuned_learnRate > 0.5, 'Kecimen', 'Besni'), train_data$Class)
  print(paste0("Matriz de Contingência - Train Set (BoostingTuned_learnRate - ", i_dist, "):"))
  print(train_conf_matrixBoostTuned_learnRate)
  
  arrayTrainConfMats[[i_dist]] <- train_conf_matrixBoostTuned_learnRate
  
  # Calcular métricas de desempenho para o conjunto de treino
  train_accuracyBoostTuned_learnRate <- sum(diag(train_conf_matrixBoostTuned_learnRate)) / sum(train_conf_matrixBoostTuned_learnRate)
  train_precisionBoostTuned_learnRate <- train_conf_matrixBoostTuned_learnRate[2, 2] / sum(train_conf_matrixBoostTuned_learnRate[, 2])
  train_recallBoostTuned_learnRate <- train_conf_matrixBoostTuned_learnRate[2, 2] / sum(train_conf_matrixBoostTuned_learnRate[2, ])
  train_specificityBoostTuned_learnRate <- train_conf_matrixBoostTuned_learnRate[1, 1] / sum(train_conf_matrixBoostTuned_learnRate[1, ])
  
  paste0("Acurácia - Train Set (BoostingTuned_learnRate - ", i_dist, "):", round(train_accuracyBoostTuned_learnRate, 2), "\n")
  paste0("Precisão - Train Set (BoostingTuned_learnRate - ", i_dist, "):", round(train_precisionBoostTuned_learnRate, 2), "\n")
  paste0("Sensibilidade - Train Set (BoostingTuned_learnRate - ", i_dist, "):", round(train_recallBoostTuned_learnRate, 2), "\n")
  paste0("Especificidade - Train Set (BoostingTuned_learnRate - ", i_dist, "):", round(train_specificityBoostTuned_learnRate, 2), "\n")
  
  # ---------------
  
  # Previsões para o conjunto de teste
  test_predictionsBoostTuned_learnRate <- predict(final_test_BoostTuned_learnRate_model, newdata = test_data, type = "response")
  
  # Criar matriz de contingência para o conjunto de teste
  test_conf_matrixBoostTuned_learnRate <- table(ifelse(test_predictionsBoostTuned_learnRate > 0.5, 'Kecimen', 'Besni'), test_data$Class)
  print(paste0("Matriz de Contingência - Test Set (BoostingTuned_learnRate - ", i_dist, "):"))
  print(test_conf_matrixBoostTuned_learnRate)
  
  arrayTestConfMats[[i_dist]] <- test_conf_matrixBoostTuned_learnRate
  
  # Calcular métricas de desempenho para o conjunto de teste
  test_accuracyBoostTuned_learnRate <- sum(diag(test_conf_matrixBoostTuned_learnRate)) / sum(test_conf_matrixBoostTuned_learnRate)
  test_precisionBoostTuned_learnRate <- test_conf_matrixBoostTuned_learnRate[2, 2] / sum(test_conf_matrixBoostTuned_learnRate[, 2])
  test_recallBoostTuned_learnRate <- test_conf_matrixBoostTuned_learnRate[2, 2] / sum(test_conf_matrixBoostTuned_learnRate[2, ])
  test_specificityBoostTuned_learnRate <- test_conf_matrixBoostTuned_learnRate[1, 1] / sum(test_conf_matrixBoostTuned_learnRate[1, ])
  
  paste0("Acurácia - Test Set (BoostingTuned_learnRate - ", i_dist, "):", round(test_accuracyBoostTuned_learnRate, 2), "\n")
  paste0("Precisão - Test Set (BoostingTuned_learnRate - ", i_dist, "):", round(test_precisionBoostTuned_learnRate, 2), "\n")
  paste0("Sensibilidade - Test Set (BoostingTuned_learnRate - ", i_dist, "):", round(test_recallBoostTuned_learnRate, 2), "\n")
  paste0("Especificidade - Test Set (BoostingTuned_learnRate - ", i_dist, "):", round(test_specificityBoostTuned_learnRate, 2), "\n")
  
  # Parte 5: Avaliação do Boosting via ROC/AUC
  # ------------------------------------------
  # Setar os nomes dos ficheiros para guardar os ficheiros
  BoostingTuned_learnRate_ROC_train <- file.path(dir_path, paste0("ROC_Train_BoostingTuned_learnRate_", i_dist, ".png"))
  BoostingTuned_learnRate_ROC_test <- file.path(dir_path, paste0("ROC_Test_BoostingTuned_learnRate_", i_dist, ".png"))
  
  # Previsão de probabilidades no conjunto de treino
  train_probabilitiesBoostTuned_learnRate <- predict(final_train_BoostTuned_learnRate_model, newdata = train_data, type = "response")
  
  # Criar a Curva ROC
  roc_trainBoostTuned_learnRate <- roc(train_data$Class, train_probabilitiesBoostTuned_learnRate, levels = c(0, 1))
  
  # Plot da Curva ROC e devido armazenamento
  png(file = BoostingTuned_learnRate_ROC_train)
  plot(roc_trainBoostTuned_learnRate, main = paste0("ROC Curve - Train Set (BoostingTuned_learnRate - ", i_dist, ")"), col = "blue")
  legend("bottomright", legend = paste("AUC = ", round(auc(roc_trainBoostTuned_learnRate), 5)), col = "blue", lty = 1, cex = 0.8)
  dev.off()
  
  # Imprimir o valor de AUC
  paste0("AUC - Train Set (BoostingTuned_learnRate - ", i_dist, "):", auc(roc_trainBoostTuned_learnRate), "\n")
  
  # -----------
  
  # Conjunto de Teste
  # Previsão de probabilidades no conjunto de teste
  test_probabilitiesBoostTuned_learnRate <- predict(final_test_BoostTuned_learnRate_model, newdata = test_data, type = "response")
  
  # Criar a Curva ROC
  roc_testBoostTuned_learnRate <- roc(test_data$Class, test_probabilitiesBoostTuned_learnRate, levels = c(0, 1))
  
  # Plot da Curva ROC e devido armazenamento
  png(file = BoostingTuned_learnRate_ROC_test)
  plot(roc_testBoostTuned_learnRate, main = paste0("ROC Curve - Test Set (BoostingTuned_learnRate - ", i_dist, ")"), col = "red")
  legend("bottomright", legend = paste("AUC = ", round(auc(roc_testBoostTuned_learnRate), 5)), col = "red", lty = 1, cex = 0.8)
  dev.off()
  
  # Imprimir o valor de AUC
  paste0("AUC - Test Set (BoostingTuned_learnRate - ", i_dist, "):", auc(roc_testBoostTuned_learnRate), "\n")
  
  #Guardar resultados do uso do método para futura consulta
  results_BoostingTuned_learnRate <- rbind(results_BoostingTuned_learnRate,
                                        c(i_dist, best_train_BoostTuned_learnRate_params[["learning_rate"]], train_accuracyBoostTuned_learnRate, 
                                          train_precisionBoostTuned_learnRate, train_recallBoostTuned_learnRate, train_specificityBoostTuned_learnRate,
                                          auc(roc_trainBoostTuned_learnRate), best_test_BoostTuned_learnRate_params[["learning_rate"]], 
                                          test_accuracyBoostTuned_learnRate, test_precisionBoostTuned_learnRate,
                                          test_recallBoostTuned_learnRate, test_specificityBoostTuned_learnRate, auc(roc_testBoostTuned_learnRate)))
}

#Printar dados da matriz 3D
print(arrayTrainConfMats)
print(arrayTestConfMats)

# Output dos resultados todos
print(results_BoostingTuned_learnRate)

# Exportar results_Boosting para Excel
write_xlsx(results_BoostingTuned_learnRate, path = paste0(dir_path,"/BoostingTuned_learnRate_results.xlsx"))

